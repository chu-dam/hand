import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { default: Preview } = await server.ssrLoadModule("/src/components/ContactSectionsPreview.tsx");
  const h = [-.012, .007, -.003, .013, -.007], angles = [0,1.1,2.4,3.8,5.1];
  const contacts = h.map((x,i) => ({ x: .1+x, y: .02+(.04+.25*x)*Math.cos(angles[i]), z: .09+(.04+.25*x)*Math.sin(angles[i]) }));
  const render = (points, section = null) => renderToStaticMarkup(createElement(Preview, {
    section, contacts: points, handToWorldRotation: [1,0,0,0,1,0,0,0,1],
  }));
  const html = render(contacts);
  for (const label of ["Local surface fit", "hand X", "scale 1×", "Radius slope", "RMS", "Observed X span"]) assert(html.includes(label));
  for (const old of ["Shape exaggeration", "height 10×", 'type="range"']) assert(!html.includes(old));
  const fakePca = { center: { x: 10, y: 10, z: 10 }, major: 5, minor: 2 };
  assert.equal(render(contacts, fakePca), html, "Reference PCA must not affect fitted model metrics");
  assert(render(contacts.map(p => ({ ...p, x: .1 }))).includes("span is below 2 mm"));
  console.log("Direct preview checks passed: unexaggerated local-X fit, fit metrics, independent PCA reference and insufficient-height message");
} finally { await server.close(); }
