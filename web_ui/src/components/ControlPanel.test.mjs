import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { ControlPanel } = await server.ssrLoadModule("/src/components/ControlPanel.tsx");
  const noop = () => true;
  for (const pose_type of [5, 6]) for (const controller_state of ["PRE_GRASP_POSE", "GROPED_GRASP"]) {
    const html = renderToStaticMarkup(createElement(ControlPanel, {
      handSide: "right", connected: true, ready: true,
      debug: { header: { frame_id: "link_base" }, active_finger_ids: [], finger_ids: [], pose_type, controller_state, controller_phase: "idle", grasp_type: 5, teaching_mode: false },
      handToWorldRotation: [1,0,0,0,1,0,0,0,1], onGrasp: noop, onPose: noop,
      onAlpha: noop, onTeaching: noop, onRotationMatrix: noop,
      onRelativeTranslation: noop, onRelativeRotation: noop, onContinuousRotation: noop, onBlindDirectionToggle: noop, onNotice: noop,
    }));
    const button = html.match(/<button[^>]*>Continuous rotation<\/button>/);
    assert(button, `Missing continuous button for pose ${pose_type}`);
    assert(!button[0].includes("disabled"), `Disabled continuous button for ${pose_type}/${controller_state}`);
    assert(!html.includes("Blind regrasp sequence"));
    assert(html.includes("Toggle rotation direction"));
  }
  console.log("Control panel checks passed: one continuous button for both initial poses and active 5F; direction toggle retained without a separate blind entry");
} finally { await server.close(); }
