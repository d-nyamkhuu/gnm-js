import { OPENXR_EXPRESSION_NAMES } from './openxrPostprocess';
import { float16ToFloat32 } from './math3d';

interface SectionSpec {
  byteOffset: number;
  byteLength: number;
  dtype: 'float32' | 'float16';
  shape: number[];
}

export interface GnmLandmarkBundleJson {
  version: string;
  numLandmarks: number;
  numJoints: number;
  jointNames: string[];
  jointParents: number[];
  fullIdentityDim: number;
  fullExpressionDim: number;
  identityIndices: number[];
  expressionIndices: number[];
  expressionRegionRanges: Record<string, [number, number]>;
  openxrNames: string[];
  roiInfo: {
    roi_size: { width: number; height: number };
    expansion_factor: number;
    padding_mode: string;
  };
  connectivity: number[];
  landmarkGroups: {
    leftEye: number[];
    rightEye: number[];
    leftEyeSocket: number[];
    rightEyeSocket: number[];
    tongue: number[];
    rigidAnchors: number[];
  };
  sections: Record<string, SectionSpec>;
}

export interface ExpressionRegionBlock {
  name: string;
  /** Start index into the active expression basis `[0 .. kExp)`. */
  start: number;
  /** Count of active PCA dims in this region. */
  count: number;
  /** Landmarks whose max displacement across this region exceeds epsilon. */
  activeLandmarks: Int32Array;
}

export interface GnmLandmarkModel {
  meta: GnmLandmarkBundleJson;
  numLandmarks: number;
  numJoints: number;
  kIdentity: number;
  kExpression: number;
  /** `[729 * 3]` neutral template landmark positions (meters, Y-up +Z forward). */
  templateVertices: Float32Array;
  /** `[4 * 3]` neutral template joint positions (neck, head, left_eye, right_eye). */
  templateJoints: Float32Array;
  /** `[4 * 729]` linear blend skinning weights. */
  skinningWeights: Float32Array;
  /** `[kIdentity * 4 * 3]` joint identity basis. */
  jointIdentityBasis: Float32Array;
  /** `[kIdentity * 729 * 3]` landmark identity basis (decoded to float32). */
  identityBasis: Float32Array;
  /** `[kExpression * 729 * 3]` landmark PCA expression basis (decoded to float32). */
  expressionBasis: Float32Array;
  /** Precomputed sparse region blocks for ultra-fast block-diagonal fitting. */
  regionBlocks: ExpressionRegionBlock[];
  /** Non-eye, non-tongue face landmarks for identity calibration. */
  faceLandmarks: Int32Array;
  /** Landmark edge pairs `[2 * 637]` for 2D wireframe visualization. */
  connectivity: Uint16Array;
}

function decodeSection(buf: ArrayBuffer, spec: SectionSpec): Float32Array {
  if (spec.dtype === 'float32') {
    return new Float32Array(buf, spec.byteOffset, spec.byteLength / 4).slice();
  }
  const u16 = new Uint16Array(buf, spec.byteOffset, spec.byteLength / 2);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    out[i] = float16ToFloat32(u16[i]);
  }
  return out;
}

/**
 * Loads the compact 729-landmark GNM v4.0 bundle (`~880 KiB`) from `public/data/`.
 */
export async function loadGnmLandmarkModel(
  basePath = './data'
): Promise<GnmLandmarkModel> {
  const [metaResp, binResp] = await Promise.all([
    fetch(`${basePath}/gnm_v4_landmarks.json`),
    fetch(`${basePath}/gnm_v4_landmarks.bin`),
  ]);

  if (!metaResp.ok) {
    throw new Error(`Failed to load GNM landmark metadata (${metaResp.status})`);
  }
  if (!binResp.ok) {
    throw new Error(`Failed to load GNM landmark binary (${binResp.status})`);
  }

  const meta = (await metaResp.json()) as GnmLandmarkBundleJson;
  // The mapper produces positional weights. Refuse an incompatible landmark
  // bundle before it silently routes them to the wrong expressions.
  if (
    meta.openxrNames?.length !== OPENXR_EXPRESSION_NAMES.length ||
    OPENXR_EXPRESSION_NAMES.some(
      (name, i) => name.toLowerCase() !== meta.openxrNames[i]?.replaceAll('_', '').toLowerCase()
    )
  ) {
    throw new Error('GNM landmark bundle has an incompatible OpenXR expression order');
  }
  const binBuf = await binResp.arrayBuffer();

  const templateVertices = decodeSection(binBuf, meta.sections.templateVertices);
  const templateJoints = decodeSection(binBuf, meta.sections.templateJoints);
  const skinningWeights = decodeSection(binBuf, meta.sections.skinningWeights);
  const jointIdentityBasis = decodeSection(binBuf, meta.sections.jointIdentityBasis);
  const identityBasis = decodeSection(binBuf, meta.sections.identityBasis);
  const expressionBasis = decodeSection(binBuf, meta.sections.expressionBasis);

  const numLandmarks = meta.numLandmarks;
  const kIdentity = meta.identityIndices.length;
  const kExpression = meta.expressionIndices.length;
  const lmStride = numLandmarks * 3;

  // Precompute sparse active landmarks per regional expression block
  const regionBlocks: ExpressionRegionBlock[] = [];
  for (const [name, [start, end]] of Object.entries(meta.expressionRegionRanges)) {
    const count = end - start;
    const active: number[] = [];
    for (let li = 0; li < numLandmarks; li++) {
      let energy = 0;
      const vOff = li * 3;
      for (let c = start; c < end; c++) {
        const off = c * lmStride + vOff;
        const dx = expressionBasis[off];
        const dy = expressionBasis[off + 1];
        const dz = expressionBasis[off + 2];
        energy += dx * dx + dy * dy + dz * dz;
      }
      if (energy > 1e-8) {
        active.push(li);
      }
    }
    regionBlocks.push({
      name,
      start,
      count,
      activeLandmarks: Int32Array.from(active),
    });
  }

  const excludedForIdentity = new Set<number>([
    ...meta.landmarkGroups.leftEye,
    ...meta.landmarkGroups.rightEye,
    ...meta.landmarkGroups.tongue,
  ]);
  const faceList: number[] = [];
  for (let li = 0; li < numLandmarks; li++) {
    if (!excludedForIdentity.has(li) && skinningWeights[1 * numLandmarks + li] > 0.5) {
      faceList.push(li);
    }
  }

  return {
    meta,
    numLandmarks,
    numJoints: meta.numJoints,
    kIdentity,
    kExpression,
    templateVertices,
    templateJoints,
    skinningWeights,
    jointIdentityBasis,
    identityBasis,
    expressionBasis,
    regionBlocks,
    faceLandmarks: Int32Array.from(faceList),
    connectivity: Uint16Array.from(meta.connectivity),
  };
}
