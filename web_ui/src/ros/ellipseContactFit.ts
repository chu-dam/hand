type Point2 = [number, number];

// Signed Euclidean distance in ellipse coordinates, including interior trial points.
function surfaceDistance(x: number, y: number, a: number, b: number): number {
  x = Math.abs(x);
  y = Math.abs(y);
  const squared = (t: number) => (a * Math.cos(t) - x) ** 2 + (b * Math.sin(t) - y) ** 2;
  let best = 0;
  for (let i = 1; i <= 16; i += 1) {
    if (squared(i * Math.PI / 32) < squared(best * Math.PI / 32)) best = i;
  }
  let low = Math.max(0, best - 1) * Math.PI / 32;
  let high = Math.min(16, best + 1) * Math.PI / 32;
  const ratio = (Math.sqrt(5) - 1) / 2;
  let left = high - ratio * (high - low), right = low + ratio * (high - low);
  for (let i = 0; i < 32; i += 1) {
    if (squared(left) < squared(right)) {
      high = right; right = left; left = high - ratio * (high - low);
    } else {
      low = left; left = right; right = low + ratio * (high - low);
    }
  }
  const distance = Math.sqrt(Math.min(squared(0), squared(Math.PI / 2), squared((low + high) / 2)));
  return (x / a) ** 2 + (y / b) ** 2 >= 1 ? distance : -distance;
}

function solve(matrix: number[][], values: number[]): number[] | null {
  const rows = matrix.map((row, i) => [...row, values[i]]);
  for (let k = 0; k < values.length; k += 1) {
    let pivot = k;
    for (let i = k + 1; i < values.length; i += 1) {
      if (Math.abs(rows[i][k]) > Math.abs(rows[pivot][k])) pivot = i;
    }
    if (Math.abs(rows[pivot][k]) < 1e-14) return null;
    [rows[k], rows[pivot]] = [rows[pivot], rows[k]];
    const divisor = rows[k][k];
    for (let j = k; j <= values.length; j += 1) rows[k][j] /= divisor;
    for (let i = 0; i < values.length; i += 1) {
      if (i === k) continue;
      const factor = rows[i][k];
      for (let j = k; j <= values.length; j += 1) rows[i][j] -= factor * rows[k][j];
    }
  }
  return rows.map((row) => row[values.length]);
}

export function fitEllipseContacts(points: Point2[], initialA: number, initialB: number, tipRadius: number) {
  if (points.length !== 5 || !points.flat().every(Number.isFinite)
    || ![initialA, initialB].every((v) => Number.isFinite(v) && v > 0)
    || !Number.isFinite(tipRadius) || tipRadius < 0) return null;
  const scale = Math.max(initialA, initialB);
  const samples = points.map(([x, y]) => [x / scale, y / scale]);
  const radius = tipRadius / scale;
  if (Math.min(initialA, initialB) <= tipRadius + 1e-6) return null;
  // PCA sets only the initial guess; fitted center, semiaxes and angle remain free.
  let parameters = [0, 0, Math.log((initialA - tipRadius) / scale), Math.log((initialB - tipRadius) / scale), 0];
  const residuals = (p: number[]) => {
    const c = Math.cos(p[4]), s = Math.sin(p[4]);
    return samples.map(([x, y]) => {
      x -= p[0]; y -= p[1];
      return surfaceDistance(c * x + s * y, -s * x + c * y, Math.exp(p[2]), Math.exp(p[3])) - radius;
    });
  };
  const cost = (r: number[]) => r.reduce((sum, value) => sum + value * value, 0);
  let residual = residuals(parameters), damping = 1e-3;
  for (let iteration = 0; iteration < 60; iteration += 1) {
    if (Math.sqrt(cost(residual) / 5) * scale < 1e-7) break;
    const derivatives = parameters.map((_, j) => {
      const shifted = [...parameters];
      shifted[j] += 1e-5;
      return residuals(shifted).map((value, i) => (value - residual[i]) / 1e-5);
    });
    const matrix = parameters.map((_, j) => parameters.map((__, k) =>
      derivatives[j].reduce((sum, value, i) => sum + value * derivatives[k][i], 0) + (j === k ? damping : 0),
    ));
    const rhs = derivatives.map((column) => -column.reduce((sum, value, i) => sum + value * residual[i], 0));
    const step = solve(matrix, rhs);
    if (!step || !step.every(Number.isFinite)) return null;
    const trial = parameters.map((value, j) => value + step[j]);
    // shortcut: bound fits to the grasp scale; one-sided contacts need additional observations.
    const bounded = Math.hypot(trial[0], trial[1]) <= 2
      && trial.slice(2, 4).every((v) => v > Math.log(1e-4 / scale) && v < Math.log(3));
    const next = bounded ? residuals(trial) : null;
    if (next && cost(next) < cost(residual)) {
      parameters = trial; residual = next;
      damping = Math.max(1e-9, damping / 3);
    } else {
      damping *= 10;
      if (damping > 1e9) break;
    }
  }
  const rms = Math.sqrt(cost(residual) / 5) * scale;
  if (!Number.isFinite(rms) || rms > 0.001 || (tipRadius > 0 && residual.some((r) => r + radius <= 0))) return null;
  return {
    center: [parameters[0] * scale, parameters[1] * scale] as Point2,
    a: Math.exp(parameters[2]) * scale,
    b: Math.exp(parameters[3]) * scale,
    angle: parameters[4],
    rms,
  };
}
