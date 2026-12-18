// Uniform structs defined once, in TypeScript.
//
// A struct's field list generates both its WGSL declaration and the packing code, so the
// shader and the upload can never disagree about field order, alignment or size.
// Supported fields: f32, u32, i32 (4-byte aligned), vec2f (8), vec4f (16). Offsets follow
// WGSL's uniform layout rules; the total is rounded up to 16 bytes.

export type FieldType = 'f32' | 'u32' | 'i32' | 'vec2f' | 'vec4f';
export type FieldSpec = Readonly<Record<string, FieldType>>;
type ValueOf<T extends FieldType> = T extends 'vec2f' | 'vec4f' ? readonly number[] : number;
export type Values<F extends FieldSpec> = { [K in keyof F]: ValueOf<F[K]> };

const SIZE: Record<FieldType, number> = { f32: 4, u32: 4, i32: 4, vec2f: 8, vec4f: 16 };
const ALIGN = SIZE;

export interface ParamStruct<F extends FieldSpec> {
  readonly name: string;
  readonly fields: F;
  /** Byte offset of each field. */
  readonly offsets: Readonly<Record<keyof F, number>>;
  /** Size in bytes, a multiple of 16. */
  readonly byteSize: number;
  /** `struct Name { a: f32, ... }` ready to prepend to a shader. */
  readonly wgsl: string;
  /** Packs values. Throws on a missing, non-finite or wrong-length field. */
  pack(values: Values<F>, target?: ArrayBuffer): ArrayBuffer;
}

export function defineParams<F extends FieldSpec>(name: string, fields: F): ParamStruct<F> {
  if (!/^[A-Z][A-Za-z0-9_]*$/.test(name)) throw new Error(`params: bad struct name ${name}`);
  const keys = Object.keys(fields);
  if (keys.length === 0) throw new Error(`params: ${name} has no fields`);

  const offsets = {} as Record<string, number>;
  let offset = 0;
  for (const k of keys) {
    if (!/^[a-zA-Z_][A-Za-z0-9_]*$/.test(k)) throw new Error(`params: bad field name ${name}.${k}`);
    const type = fields[k];
    if (!(type in SIZE)) throw new Error(`params: ${name}.${k} has unsupported type ${type}`);
    offset = Math.ceil(offset / ALIGN[type]) * ALIGN[type];
    offsets[k] = offset;
    offset += SIZE[type];
  }
  const byteSize = Math.ceil(offset / 16) * 16;
  const wgsl = `struct ${name} {\n${keys.map((k) => `  ${k}: ${fields[k]},`).join('\n')}\n}\n`;

  return {
    name,
    fields,
    offsets: offsets as Record<keyof F, number>,
    byteSize,
    wgsl,
    pack(values, target = new ArrayBuffer(byteSize)) {
      if (target.byteLength < byteSize) throw new Error(`params: ${name} needs ${byteSize} bytes`);
      const view = new DataView(target);
      for (const k of keys) {
        const type = fields[k];
        const v = (values as Record<string, unknown>)[k];
        const at = offsets[k];
        if (type === 'vec2f' || type === 'vec4f') {
          const n = SIZE[type] / 4;
          if (!Array.isArray(v) && !ArrayBuffer.isView(v)) throw new Error(`params: ${name}.${k} = ${v}`);
          const arr = v as ArrayLike<number>;
          if (arr.length !== n) throw new Error(`params: ${name}.${k} needs ${n} components, got ${arr.length}`);
          for (let i = 0; i < n; i++) {
            if (!Number.isFinite(arr[i])) throw new Error(`params: ${name}.${k}[${i}] = ${arr[i]}`);
            view.setFloat32(at + i * 4, arr[i], true);
          }
          continue;
        }
        if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`params: ${name}.${k} = ${v}`);
        if (type === 'f32') view.setFloat32(at, v, true);
        else if (type === 'u32') view.setUint32(at, v >>> 0, true);
        else view.setInt32(at, v | 0, true);
      }
      return target;
    },
  };
}
