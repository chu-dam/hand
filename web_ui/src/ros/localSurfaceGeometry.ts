import type { Point3, RotationMatrix3 } from "./types.ts";
import type { LocalSurfaceModel } from "./localSurfaceFit.ts";

export const SURFACE_HEIGHT_SEGMENTS = 12;
export const SURFACE_RING_SEGMENTS = 48;
export const SURFACE_VERTEX_COUNT = (SURFACE_HEIGHT_SEGMENTS+1)*(SURFACE_RING_SEGMENTS+1);

export const LOCAL_SURFACE_INDICES: number[] = [];
for (let i = 0; i < SURFACE_HEIGHT_SEGMENTS; i++) {
  for (let j = 0; j < SURFACE_RING_SEGMENTS; j++) {
    const a = i*(SURFACE_RING_SEGMENTS+1)+j, b = a+SURFACE_RING_SEGMENTS+1;
    LOCAL_SURFACE_INDICES.push(a, b, a+1, a+1, b, b+1);
  }
}

export function localSurfacePositions(model: LocalSurfaceModel): Float32Array | null {
  if (!Object.values(model).every(Number.isFinite) || model.maxX <= model.minX) return null;
  const positions = new Float32Array(SURFACE_VERTEX_COUNT*3);
  for (let i = 0; i <= SURFACE_HEIGHT_SEGMENTS; i++) {
    const x = model.minX+(model.maxX-model.minX)*i/SURFACE_HEIGHT_SEGMENTS;
    const squared = model.radiusSquared+model.radiusSquaredSlope*(x-model.referenceX);
    if (squared <= 0 || !Number.isFinite(squared)) return null;
    const radius = Math.sqrt(squared);
    for (let j = 0; j <= SURFACE_RING_SEGMENTS; j++) {
      const angle = 2*Math.PI*j/SURFACE_RING_SEGMENTS;
      const index = (i*(SURFACE_RING_SEGMENTS+1)+j)*3;
      positions[index] = x;
      positions[index+1] = model.centerY+radius*Math.cos(angle);
      positions[index+2] = model.centerZ+radius*Math.sin(angle);
    }
  }
  return positions;
}

export function localSurfaceGrid(positions: Float32Array): Float32Array {
  const values: number[] = [];
  const segment = (a: number, b: number) => {
    for (const index of [a, b]) values.push(positions[index*3], positions[index*3+1], positions[index*3+2]);
  };
  for (const i of [0, SURFACE_HEIGHT_SEGMENTS/2, SURFACE_HEIGHT_SEGMENTS]) {
    for (let j = 0; j < SURFACE_RING_SEGMENTS; j++) segment(i*(SURFACE_RING_SEGMENTS+1)+j, i*(SURFACE_RING_SEGMENTS+1)+j+1);
  }
  for (let j = 0; j < SURFACE_RING_SEGMENTS; j += 8) {
    for (let i = 0; i < SURFACE_HEIGHT_SEGMENTS; i++) segment(i*(SURFACE_RING_SEGMENTS+1)+j, (i+1)*(SURFACE_RING_SEGMENTS+1)+j);
  }
  return new Float32Array(values);
}

export function surfacePositionsInWorld(positions: Float32Array, origin: Point3, handToWorld: RotationMatrix3) {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]-origin.x, y = positions[i+1]-origin.y, z = positions[i+2]-origin.z;
    result[i] = handToWorld[0]*x+handToWorld[1]*y+handToWorld[2]*z;
    result[i+1] = handToWorld[3]*x+handToWorld[4]*y+handToWorld[5]*z;
    result[i+2] = handToWorld[6]*x+handToWorld[7]*y+handToWorld[8]*z;
  }
  return result;
}
