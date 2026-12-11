export interface YzHoldDiagnostics {
  sourceTime: number;
  receivedAtMs: number;
  active: boolean;
  velocityValid: boolean;
  jointStateAge: number;
  requestedTorques: number[];
  appliedTorques: number[];
  commandedEfforts: number[];
  jointVelocities: number[];
  targetOffset?: [number, number];
  targetOffsetLimit?: number;
  targetVelocity?: [number, number];
  targetOffsetLimited?: boolean;
  ringJ1?: { graspTorque: number; dyDq: number; dzDq: number; deltaQ: number };
}

export function decodeYzDiagnostics(data: unknown, receivedAtMs: number): YzHoldDiagnostics | null {
  if (!Array.isArray(data) || ![84, 90, 94].includes(data.length) || !data.every(Number.isFinite)
      || ![0, 1].includes(data[1]) || ![0, 1].includes(data[2])
      || (data.length >= 90 && (data[86] <= 0 || ![0, 1].includes(data[89])))) return null;
  return {
    sourceTime: data[0], receivedAtMs, active: data[1] === 1,
    velocityValid: data[2] === 1, jointStateAge: data[3],
    requestedTorques: data.slice(4, 24), appliedTorques: data.slice(24, 44),
    commandedEfforts: data.slice(44, 64), jointVelocities: data.slice(64, 84),
    ...(data.length >= 90 ? {
      targetOffset: [data[84], data[85]] as [number, number], targetOffsetLimit: data[86],
      targetVelocity: [data[87], data[88]] as [number, number], targetOffsetLimited: data[89] === 1,
    } : {}),
    ...(data.length === 94 ? { ringJ1: {
      graspTorque: data[90], dyDq: data[91], dzDq: data[92], deltaQ: data[93],
    } } : {}),
  };
}

export function jointLabel(index: number): string {
  return `joint_${Math.floor(index / 4) + 1}_${index % 4 + 1}`;
}

export function peakJoint(values: number[]): { value: number; index: number } {
  const index = values.reduce((best, value, i) => Math.abs(value) > Math.abs(values[best]) ? i : best, 0);
  return { value: values[index], index };
}

export function torqueRelationship(grasp: number, increment: number): string {
  if (Math.abs(increment) < 1e-6) return "No YZ increment";
  if (Math.abs(grasp) < 1e-6) return "No grasp component";
  return grasp * increment > 0 ? "Adds to grasp component" : "Opposes grasp component";
}
