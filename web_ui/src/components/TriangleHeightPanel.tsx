import type { GraspDebugMessage } from "../ros/types";

export default function TriangleHeightPanel({ debug, live, canCapture }: {
  debug: GraspDebugMessage | null; live: boolean; canCapture: boolean;
}) {
  if (!live || !canCapture || !debug?.surface_feedback_final_valid) return null;
  const slope = debug.surface_feedback_slope;
  const offset = debug.surface_feedback_offset_m;
  if (slope === undefined || offset === undefined || !Number.isFinite(slope) || !Number.isFinite(offset)) return null;
  const direction = slope < .13 ? "out" : "in";
  const mm = (value: number) => `${value >= 0 ? "+" : ""}${(value*1000).toFixed(3)}`;
  return <div className={`surface-direction-badge ${direction}`} role="status">
    <strong>{direction}</strong>
    <small>Final radius slope (mm/mm): {slope.toFixed(3)}</small>
    <small>IK target ΔX (mm): {mm(offset)}</small>
  </div>;
}
