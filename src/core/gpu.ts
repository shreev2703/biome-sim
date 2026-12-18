// GPU context. No module-level singletons: everything that touches the GPU receives a
// GpuContext, so the simulation can run against a canvas, an offscreen target, or a
// headless device (Dawn / wgpu-native) without changes.

export interface GpuFeatures {
  subgroups: boolean;
  f16: boolean;
  timestamps: boolean;
}

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  features: GpuFeatures;
}

export interface CreateGpuOptions {
  /** navigator.gpu, or a headless implementation's GPU object. */
  gpu?: GPU;
  powerPreference?: GPUPowerPreference;
  onLost?: (info: GPUDeviceLostInfo) => void;
}

const OPTIONAL_FEATURES: [keyof GpuFeatures, GPUFeatureName][] = [
  ['subgroups', 'subgroups' as GPUFeatureName],
  ['f16', 'shader-f16'],
  ['timestamps', 'timestamp-query'],
];

export async function createGpu(options: CreateGpuOptions = {}): Promise<GpuContext> {
  const gpu = options.gpu ?? (typeof navigator !== 'undefined' ? navigator.gpu : undefined);
  if (!gpu) throw new Error('WebGPU is not available in this browser.');
  const adapter = await gpu.requestAdapter({ powerPreference: options.powerPreference ?? 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter found.');

  // Take what the hardware offers instead of the conservative defaults
  // (128 MiB per storage binding), so large grids and agent buffers fit.
  const requiredFeatures = OPTIONAL_FEATURES.filter(([, f]) => adapter.features.has(f)).map(([, f]) => f);
  const requiredLimits: Record<string, number> = {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageTexturesPerShaderStage: adapter.limits.maxStorageTexturesPerShaderStage,
  };
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });

  device.lost.then((info) => {
    if (info.reason !== 'destroyed') options.onLost?.(info);
  });
  device.addEventListener('uncapturederror', (e) => {
    console.error('WebGPU error:', (e as GPUUncapturedErrorEvent).error.message);
  });

  const features = Object.fromEntries(
    OPTIONAL_FEATURES.map(([key, f]) => [key, device.features.has(f)]),
  ) as unknown as GpuFeatures;

  return { adapter, device, features };
}

/** Configures a canvas for presenting; returns its format. */
export function attachCanvas(gpu: GpuContext, canvas: HTMLCanvasElement): { context: GPUCanvasContext; format: GPUTextureFormat } {
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('Could not get a WebGPU canvas context.');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device: gpu.device, format, alphaMode: 'opaque' });
  return { context, format };
}

/** Creates a shader module and logs any compile errors with line numbers and the label. */
export function shaderModule(gpu: GpuContext, label: string, ...sources: string[]): GPUShaderModule {
  const code = sources.join('\n');
  const module = gpu.device.createShaderModule({ label, code });
  module.getCompilationInfo?.().then((info) => {
    for (const m of info.messages) {
      if (m.type === 'info') continue;
      const line = code.split('\n')[m.lineNum - 1] ?? '';
      const log = m.type === 'error' ? console.error : console.warn;
      log(`[${label}] ${m.type} at ${m.lineNum}:${m.linePos}: ${m.message}\n  ${line.trim()}`);
    }
  });
  return module;
}

export function createStorage(gpu: GpuContext, byteSize: number, label?: string, extra: GPUBufferUsageFlags = 0): GPUBuffer {
  return gpu.device.createBuffer({ label, size: Math.max(16, byteSize), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });
}

export function createUniform(gpu: GpuContext, byteSize: number, label?: string): GPUBuffer {
  return gpu.device.createBuffer({ label, size: byteSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
}

export function createGridTexture(
  gpu: GpuContext,
  size: number,
  format: GPUTextureFormat,
  usage: GPUTextureUsageFlags,
  label?: string,
): GPUTexture {
  return gpu.device.createTexture({ label, size: [size, size], format, usage });
}

/** Every grid compute shader uses @workgroup_size(8, 8). */
export const GRID_WORKGROUP = 8;

export function dispatchGrid(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, grid: number) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  const n = Math.ceil(grid / GRID_WORKGROUP);
  pass.dispatchWorkgroups(n, n);
}

/** Bind group for an 'auto'-layout pipeline from a binding -> resource map. */
export function bindGroup(gpu: GpuContext, pipeline: GPUPipelineBase, entries: Record<number, GPUBindingResource>, label?: string) {
  return gpu.device.createBindGroup({
    label,
    layout: pipeline.getBindGroupLayout(0),
    entries: Object.entries(entries).map(([binding, resource]) => ({ binding: Number(binding), resource })),
  });
}

/**
 * Non-blocking GPU -> CPU copies. request() records a copy into the caller's encoder;
 * after submit, resolve() maps the staging buffer and hands the bytes over. While a
 * readback is in flight new requests are skipped, so results are a frame or two old and
 * the GPU never stalls waiting for the CPU.
 */
export class Readback {
  private readonly staging: GPUBuffer;
  private state: 'idle' | 'recorded' | 'mapping' = 'idle';

  constructor(gpu: GpuContext, readonly byteSize: number, label = "readback") {
    this.staging = gpu.device.createBuffer({ label, size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  get busy() {
    return this.state !== 'idle';
  }

  /** Records copies into the staging buffer. Returns false if a readback is in flight. */
  request(encoder: GPUCommandEncoder, copy: (encoder: GPUCommandEncoder, staging: GPUBuffer) => void): boolean {
    if (this.state !== 'idle') return false;
    copy(encoder, this.staging);
    this.state = 'recorded';
    return true;
  }

  /** Call after the encoder carrying request() was submitted. */
  resolve(done: (data: ArrayBuffer) => void) {
    if (this.state !== 'recorded') return;
    this.state = 'mapping';
    this.staging.mapAsync(GPUMapMode.READ).then(
      () => {
        done(this.staging.getMappedRange().slice(0));
        this.staging.unmap();
        this.state = 'idle';
      },
      () => (this.state = 'idle'),
    );
  }

  destroy() {
    this.staging.destroy();
  }
}
