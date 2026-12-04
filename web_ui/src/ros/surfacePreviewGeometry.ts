import type { LocalSurfaceModel } from "./localSurfaceFit.ts";
import type { SurfaceFrame } from "./fixedSurfaceFrame.ts";
import { localSurfacePositions } from "./localSurfaceGeometry.ts";

export function previewTaper(model: LocalSurfaceModel, gain: number) {
  const middle = (model.minX+model.maxX)/2;
  const radius = (x: number) => Math.sqrt(model.radiusSquared+model.radiusSquaredSlope*(x-model.referenceX));
  const referenceRadius = radius(middle), lowRadius = radius(model.minX), highRadius = radius(model.maxX);
  const decrease = referenceRadius-Math.min(lowRadius, highRadius);
  // Exaggeration must not turn the smaller end inside out.
  const appliedGain = decrease > 0 ? Math.min(gain, .95*referenceRadius/decrease) : gain;
  return { referenceRadius, lowRadius, highRadius, appliedGain };
}

// Center the isolated view and exaggerate only the PCA-plane normal, never the fit.
export function surfacePreviewPositions(model: LocalSurfaceModel, frame: SurfaceFrame, heightScale: number, taperGain = 1): Float32Array | null {
  if (!Number.isFinite(heightScale) || heightScale <= 0 || !Number.isFinite(taperGain) || taperGain < 1) return null;
  const positions = localSurfacePositions(model);
  if (!positions) return null;
  const middle = (model.minX+model.maxX)/2;
  const taper = previewTaper(model, taperGain);
  for (let i = 0; i < positions.length; i += 3) {
    const height = positions[i];
    const radius = Math.sqrt(model.radiusSquared+model.radiusSquaredSlope*(height-model.referenceX));
    const gain = (taper.referenceRadius+taper.appliedGain*(radius-taper.referenceRadius))/radius;
    positions[i] = (positions[i+1]-model.centerY)*frame.scaleU*gain;
    positions[i+1] = (height-middle)*heightScale;
    positions[i+2] = -(positions[i+2]-model.centerZ)*frame.scaleV*gain;
  }
  return positions;
}
