import { mat4, vec3, type Mat4, type Vec3 } from 'wgpu-matrix';

/** WGSL for the camera uniform every renderer binds. */
export const CAMERA_WGSL = /* wgsl */ `
struct Camera {
  viewProj: mat4x4f,
  pos: vec3f,
  pixelScale: f32, // pixels per world unit at distance 1: height / (2 tan(fov / 2))
  cullViewProj: mat4x4f, // frozen when culling is frozen
  invViewProj: mat4x4f,
}
`;
export const CAMERA_BYTES = 208;

export interface ViewCamera {
  readonly position: Vec3;
  viewProjection(aspect: number): Mat4;
  readonly fovY: number;
  /** Called once a frame with real elapsed seconds. */
  update?(dt: number): void;
}

/** Orbit camera: drag to rotate, shift/right-drag to pan, wheel to zoom. */
export class OrbitCamera implements ViewCamera {
  yaw = 0.7;
  pitch = 0.62;
  distance = 115;
  target: Vec3 = vec3.create(0, 2, 0);
  fovY = (50 * Math.PI) / 180;
  active = true;

  constructor(private readonly worldSize: number) {}

  get position(): Vec3 {
    const cp = Math.cos(this.pitch);
    return vec3.add(this.target, [
      this.distance * cp * Math.sin(this.yaw),
      this.distance * Math.sin(this.pitch),
      this.distance * cp * Math.cos(this.yaw),
    ]);
  }

  viewProjection(aspect: number): Mat4 {
    const proj = mat4.perspective(this.fovY, aspect, 0.1, this.worldSize * 6);
    const view = mat4.lookAt(this.position, this.target, [0, 1, 0]);
    return mat4.multiply(proj, view);
  }

  attach(element: HTMLElement) {
    let last: { x: number; y: number } | null = null;
    let panning = false;
    element.addEventListener('contextmenu', (e) => e.preventDefault());
    element.addEventListener('pointerdown', (e) => {
      if (!this.active) return;
      last = { x: e.clientX, y: e.clientY };
      panning = e.button === 2 || e.shiftKey;
      element.setPointerCapture(e.pointerId);
    });
    element.addEventListener('pointerup', (e) => {
      last = null;
      if (element.hasPointerCapture(e.pointerId)) element.releasePointerCapture(e.pointerId);
    });
    element.addEventListener('pointermove', (e) => {
      if (!last || !this.active) return;
      const dx = e.clientX - last.x;
      const dy = e.clientY - last.y;
      last = { x: e.clientX, y: e.clientY };
      if (panning) {
        const s = this.distance * 0.0015;
        const right = [Math.cos(this.yaw), 0, -Math.sin(this.yaw)];
        const fwd = [Math.sin(this.yaw), 0, Math.cos(this.yaw)];
        vec3.addScaled(this.target, right, -dx * s, this.target);
        vec3.addScaled(this.target, fwd, -dy * s, this.target);
      } else {
        this.yaw -= dx * 0.005;
        this.pitch = Math.min(1.5, Math.max(0.03, this.pitch + dy * 0.005));
      }
    });
    element.addEventListener(
      'wheel',
      (e) => {
        if (!this.active) return;
        e.preventDefault();
        this.distance = Math.min(this.worldSize * 3, Math.max(3, this.distance * Math.exp(e.deltaY * 0.001)));
      },
      { passive: false },
    );
  }
}

/**
 * First-person walk: WASD to move, drag to look, shift to run. Follows the ground using
 * a CPU copy of the height field (refreshed by the app a few times a second).
 */
export class WalkCamera implements ViewCamera {
  x = 0;
  z = 20;
  yaw = Math.PI;
  pitch = -0.1;
  eye = 3.5;
  fovY = (60 * Math.PI) / 180;
  active = false;
  private keys = new Set<string>();
  private y = 10;

  constructor(private readonly worldSize: number, private readonly heightAt: (x: number, z: number) => number) {}

  get position(): Vec3 {
    return vec3.create(this.x, this.y, this.z);
  }

  viewProjection(aspect: number): Mat4 {
    const proj = mat4.perspective(this.fovY, aspect, 0.05, this.worldSize * 6);
    const dir = [Math.cos(this.pitch) * Math.sin(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch) * Math.cos(this.yaw)];
    const view = mat4.lookAt(this.position, vec3.add(this.position, dir), [0, 1, 0]);
    return mat4.multiply(proj, view);
  }

  update(dt: number) {
    if (!this.active) return;
    const speed = (this.keys.has('shift') ? 14 : 5) * dt;
    const f = [Math.sin(this.yaw), Math.cos(this.yaw)];
    const r = [-f[1], f[0]];
    let mx = 0;
    let mz = 0;
    if (this.keys.has('w')) { mx += f[0]; mz += f[1]; }
    if (this.keys.has('s')) { mx -= f[0]; mz -= f[1]; }
    if (this.keys.has('a')) { mx -= r[0]; mz -= r[1]; }
    if (this.keys.has('d')) { mx += r[0]; mz += r[1]; }
    const len = Math.hypot(mx, mz) || 1;
    const half = this.worldSize / 2 - 1;
    this.x = Math.max(-half, Math.min(half, this.x + (mx / len) * speed));
    this.z = Math.max(-half, Math.min(half, this.z + (mz / len) * speed));
    const ground = this.heightAt(this.x, this.z) + this.eye;
    this.y += (ground - this.y) * Math.min(1, dt * 10);
  }

  attach(element: HTMLElement) {
    let last: { x: number; y: number } | null = null;
    window.addEventListener('keydown', (e) => {
      if (!this.active || (e.target as HTMLElement)?.tagName === 'INPUT') return;
      this.keys.add(e.key.toLowerCase());
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener('blur', () => this.keys.clear());
    element.addEventListener('pointerdown', (e) => { if (this.active) last = { x: e.clientX, y: e.clientY }; });
    element.addEventListener('pointerup', () => (last = null));
    element.addEventListener('pointermove', (e) => {
      if (!last || !this.active) return;
      this.yaw -= (e.clientX - last.x) * 0.004;
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch - (e.clientY - last.y) * 0.004));
      last = { x: e.clientX, y: e.clientY };
    });
  }

  /** Starts walking from where an orbit camera is looking. */
  placeAt(x: number, z: number, yaw: number) {
    this.x = x;
    this.z = z;
    this.yaw = yaw;
    this.y = this.heightAt(x, z) + this.eye;
  }
}

/** Packs the camera uniform. `cull` is the matrix culling uses (frozen or live). */
export function packCamera(target: Float32Array, viewProj: Mat4, pos: Vec3, fovY: number, height: number, cull: Mat4) {
  target.set(viewProj, 0);
  target.set(pos, 16);
  target[19] = height / (2 * Math.tan(fovY / 2));
  target.set(cull, 20);
  target.set(mat4.inverse(viewProj), 36);
}
