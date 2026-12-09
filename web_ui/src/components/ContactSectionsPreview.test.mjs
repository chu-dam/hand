import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { default: Preview } = await server.ssrLoadModule("/src/components/ContactSectionsPreview.tsx");
  const h = [-.012, .007, -.003, .013, -.007], angles = [0,1.1,2.4,3.8,5.1];
  const contacts = h.map((x,i) => ({ x: .1+x, y: .02+(.04+.25*x)*Math.cos(angles[i]), z: .09+(.04+.25*x)*Math.sin(angles[i]) }));
  const render = (points, section = null, debug = null) => renderToStaticMarkup(createElement(Preview, {
    section, contacts: points, debug, handToWorldRotation: [1,0,0,0,1,0,0,0,1],
  }));
  const html = render(contacts);
  assert(html.includes("Radius slope:"));
  for (const old of ["Final local surface", "Height:", "scale 1×", "RMS:", "Observed X span", "Regrasp X", "Shape exaggeration", 'type="range"']) assert(!html.includes(old));
  const fakePca = { center: { x: .1, y: .02, z: .09 }, major: .05, minor: .03,
    axisU: { x: 0, y: 1, z: 0 }, axisV: { x: 0, y: 0, z: 1 } };
  assert.equal(render(contacts, fakePca), html, "Reference ellipse must not change the circular model readout");
  for (const removed of ["PCA ellipse", "PCA N", "Height span", "comparison only", "surface-axis-comparison"]) assert(!html.includes(removed));
  assert(!render(null).includes("Waiting for"));
  for (const [slope, offset, label] of [[.1,.001,"in · +1.000 mm"],[-.1,-.002,"out · -2.000 mm"],[0,0,"in · +0.000 mm"]]) {
    assert(render(contacts, null, { surface_feedback_final_valid: true, surface_feedback_slope: slope, surface_feedback_offset_m: offset }).includes(label));
  }
  console.log("Direct preview checks passed: single circular preview, final feedback labels and removed comparison UI");
} finally { await server.close(); }
