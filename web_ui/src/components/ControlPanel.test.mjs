import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { ControlPanel, nextRotationMomentPeak } = await server.ssrLoadModule("/src/components/ControlPanel.tsx");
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
  const points = [{x:.1,y:.01,z:.01},{x:.1,y:.05,z:.05},{x:.1,y:-.05,z:.05},{x:.1,y:-.05,z:-.05},{x:.1,y:.05,z:-.05}];
  const { pcaSectionFromDebug } = await server.ssrLoadModule("/src/ros/pcaGeometry.ts");
  const base = { header: {frame_id:"link_base"}, controller_state:"GROPED_GRASP", controller_phase:"idle", grasp_type:5,
    active_finger_ids:[1,2,3,4,5],finger_ids:[1,2,3,4,5],fingertip_positions:points,teaching_mode:false };
  assert.equal(pcaSectionFromDebug(base), null, "Regression fixture must fail the old ellipse prerequisite");
  for (const pose_type of [5,6]) {
    const html=renderToStaticMarkup(createElement(ControlPanel, {
      handSide:"right",connected:true,ready:true,debug:{...base,pose_type},handToWorldRotation:[1,0,0,0,1,0,0,0,1],
      onGrasp:noop,onPose:noop,onAlpha:noop,onTeaching:noop,onRotationMatrix:noop,onRelativeTranslation:noop,
      onRelativeRotation:noop,onContinuousRotation:noop,onBlindDirectionToggle:noop,onNotice:noop,
    }));
    const rotate=html.match(/<button[^>]*>Rotate<\/button>/);
    assert(rotate);
    assert.equal(rotate[0].includes("disabled"), pose_type===5, "Pose 6 uses the grasp centroid and must not require an ellipse fit");
  }
  const diagnostics = renderToStaticMarkup(createElement(ControlPanel, {
    handSide:"right",connected:true,ready:true,
    debug:{...base,pose_type:6,relative_rotation_phase:"rotating",relative_rotation_current_rad:.1,
      rotation_pointcloud_valid:true,rotation_pair_angle_valid:true,rotation_pair_angle_rad:.12,
      rotation_fit_rms_m:.003,rotation_fit_drive_scale:.6667,relative_rotation_angular_velocity:.2,
      grasp_position_reference_valid:true,grasp_position_hold_active:true,grasp_position_reference:{x:.1,y:.02,z:.09},
      grasp_position_error:{x:.002,y:-.001,z:0},grasp_position_force:{x:-.16,y:.08,z:0},
      grasp_position_rotation_scale:.4,grasp_position_status:"ACTIVE"},
    handToWorldRotation:[1,0,0,0,1,0,0,0,1],onGrasp:noop,onPose:noop,onAlpha:noop,onTeaching:noop,
    onRotationMatrix:noop,onRelativeTranslation:noop,onRelativeRotation:noop,onContinuousRotation:noop,
    onBlindDirectionToggle:noop,onNotice:noop,
  }));
  for (const label of ["5F FK estimate","Pair angle","Fit RMS","3.00 mm","Drive scale","67%","FK angular speed","5F planar FK fit","Grasp centroid hold","YZ position PD · X via regrasp","Ref XYZ:","ΔX","ΔY","ΔZ","Hold command","Hold command XYZ:","-0.160 / +0.080 / +0.000","hand local","Rotation budget","40%","Hold active"]) assert(diagnostics.includes(label));
  const brakeHtml=renderToStaticMarkup(createElement(ControlPanel, {
    handSide:"right",connected:true,ready:true,debug:{...base,pose_type:6,relative_rotation_phase:"rotation_braking"},
    handToWorldRotation:[1,0,0,0,1,0,0,0,1],onGrasp:noop,onPose:noop,onAlpha:noop,onTeaching:noop,
    onRotationMatrix:noop,onRelativeTranslation:noop,onRelativeRotation:noop,onContinuousRotation:noop,
    onBlindDirectionToggle:noop,onNotice:noop,
  }));
  assert(brakeHtml.includes("BRAKING"));
  assert(brakeHtml.match(/<button[^>]*>Rotate<\/button>/)[0].includes("disabled"));
  let peak={side:"right",phase:"idle",peak:0};
  peak=nextRotationMomentPeak(peak,"right","rotating",-.12);
  peak=nextRotationMomentPeak(peak,"right","rotating",-.05);
  peak=nextRotationMomentPeak(peak,"right","rotation_timeout",0);
  assert.equal(peak.peak,.12,"Keep observed peak after force stops");
  peak=nextRotationMomentPeak(peak,"right","rotating",.01);
  assert.equal(peak.peak,.01,"Reset on a new command");
  peak=nextRotationMomentPeak(peak,"left","idle",0);
  assert.equal(peak.peak,0,"Reset on hand change or idle");
  assert.equal(nextRotationMomentPeak(peak,"left","rotating",NaN).peak,0);
  console.log("Control panel checks passed: one continuous button for both initial poses and active 5F; direction toggle retained without a separate blind entry");
} finally { await server.close(); }
