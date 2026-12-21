/**
 * Minimal read/patch helper for TFLite FlatBuffers (`TFL3`).
 *
 * Google's `glr_head_small/model.tflite` begins with `Op 0: CAST(UINT8 -> FLOAT32)`
 * (no CastOptions). On several mobile WebGPU / ML Drift implementations, uploading
 * 3-channel `UINT8` storage buffers produces corrupted activations. Patching just
 * input tensor 0's dtype byte from `UINT8 (3)` to `FLOAT32 (0)` turns Op 0 into a
 * no-op `CAST(FLOAT32 -> FLOAT32)` while keeping SignatureDef and all 577 ops intact.
 */

const TENSOR_TYPE_FLOAT32 = 0;
const TENSOR_TYPE_UINT8 = 3;
const BUILTIN_OP_CAST = 53;

function readU16(view: DataView, off: number): number {
  return view.getUint16(off, true);
}

function readI32(view: DataView, off: number): number {
  return view.getInt32(off, true);
}

function readU32(view: DataView, off: number): number {
  return view.getUint32(off, true);
}

function fieldOffset(view: DataView, table: number, fieldIdx: number): number {
  const vtable = table - readI32(view, table);
  const vlen = readU16(view, vtable);
  const foff = 4 + fieldIdx * 2;
  if (foff >= vlen) return 0;
  const rel = readU16(view, vtable + foff);
  return rel ? table + rel : 0;
}

function readTableVector(view: DataView, table: number, fieldIdx: number): number[] {
  const p = fieldOffset(view, table, fieldIdx);
  if (!p) return [];
  const vec = p + readU32(view, p);
  const n = readU32(view, vec);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const elem = vec + 4 + i * 4;
    out.push(elem + readU32(view, elem));
  }
  return out;
}

/**
 * Returns a copy of `tfliteBytes` with subgraph 0's input tensor patched from
 * `UINT8` to `FLOAT32` if Op 0 is an option-less `CAST(UINT8 -> FLOAT32)`.
 * Returns `null` if the graph does not match that pattern.
 */
export function patchTfliteUint8InputToFloat32(tfliteBytes: Uint8Array): Uint8Array | null {
  if (tfliteBytes.byteLength < 64) return null;
  if (
    tfliteBytes[4] !== 0x54 || // 'T'
    tfliteBytes[5] !== 0x46 || // 'F'
    tfliteBytes[6] !== 0x4c || // 'L'
    tfliteBytes[7] !== 0x33    // '3'
  ) {
    return null;
  }

  const copy = new Uint8Array(tfliteBytes);
  const view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);

  const root = readU32(view, 0);
  const opCodes = readTableVector(view, root, 1);
  const subgraphs = readTableVector(view, root, 2);
  if (subgraphs.length === 0) return null;

  const sg0 = subgraphs[0];
  const tensors = readTableVector(view, sg0, 0);
  const ops = readTableVector(view, sg0, 3);
  if (tensors.length === 0 || ops.length === 0) return null;

  const pInputs = fieldOffset(view, sg0, 1);
  if (!pInputs) return null;
  const inVec = pInputs + readU32(view, pInputs);
  if (readU32(view, inVec) < 1) return null;
  const inputTensorIdx = readI32(view, inVec + 4);
  if (inputTensorIdx < 0 || inputTensorIdx >= tensors.length) return null;

  // Verify Op 0 is CAST with no CastOptions
  const op0 = ops[0];
  const pOpCodeIdx = fieldOffset(view, op0, 0);
  const opCodeIdx = pOpCodeIdx ? readU32(view, pOpCodeIdx) : 0;
  const ocTbl = opCodes[opCodeIdx];
  if (!ocTbl) return null;
  const pBcode = fieldOffset(view, ocTbl, 3);
  const pDepBcode = fieldOffset(view, ocTbl, 0);
  const builtinCode = pBcode ? readI32(view, pBcode) : pDepBcode ? copy[pDepBcode] : 0;
  if (builtinCode !== BUILTIN_OP_CAST) return null;

  // Verify Op 0 has no CastOptions (field 4)
  if (fieldOffset(view, op0, 4) !== 0) return null;

  // Verify input tensor is UINT8 (3) and patch to FLOAT32 (0)
  const inTensor = tensors[inputTensorIdx];
  const pType = fieldOffset(view, inTensor, 1);
  if (!pType || copy[pType] !== TENSOR_TYPE_UINT8) return null;

  copy[pType] = TENSOR_TYPE_FLOAT32;
  return copy;
}
