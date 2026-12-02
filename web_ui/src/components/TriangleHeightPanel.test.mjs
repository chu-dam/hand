import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { default: Badge } = await server.ssrLoadModule("/src/components/TriangleHeightPanel.tsx");
  const debug = { surface_feedback_final_valid: true, surface_feedback_slope: .365,
    surface_feedback_offset_m: .003525, surface_feedback_applied_m: [0, .0029, 0, 0, 0],
    surface_feedback_applied_valid: [false, true, false, false, false], active_finger_ids: [1, 3, 5] };
  const render = (data, live = true, canCapture = true) => renderToStaticMarkup(createElement(Badge, { debug: data, live, canCapture }));
  const html = render(debug);
  for (const text of ["in", "0.365", "+3.525"]) assert(html.includes(text));
  assert(!html.includes("IK applied X"));
  assert(render({ ...debug, surface_feedback_slope: -.065, surface_feedback_offset_m: -.003315 }).includes("-3.315"));
  assert.equal(render({ ...debug, surface_feedback_final_valid: false }), "");
  assert.equal(render({ ...debug, surface_feedback_slope: NaN }), "");
  assert.equal(render(debug, false), "");
  assert.equal(render(debug, true, false), "");
  console.log("Final feedback badge checks passed: finalized-only data, signed mm and partial grasp display");
} finally { await server.close(); }
