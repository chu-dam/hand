import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true, hmr: false } });
try {
  const { decodeYzDiagnostics, jointLabel, torqueRelationship } = await server.ssrLoadModule("/src/ros/yzDiagnostics.ts");
  const { YzTorqueDiagnostics } = await server.ssrLoadModule("/src/components/YzTorqueDiagnostics.tsx");
  const packet = [123., 1, 1, .004, ...Array(80).fill(0)];
  packet[4 + 3] = -.08;
  packet[24 + 3] = -.03;
  packet[44 + 19] = 1.2;
  packet[64 + 3] = .1;
  const data = decodeYzDiagnostics(packet, 1000);
  assert(data);
  assert.equal(data.requestedTorques[3], -.08);
  assert.equal(data.appliedTorques[3], -.03);
  assert.equal(data.commandedEfforts[19], 1.2);
  assert.equal(data.jointVelocities[3], .1);
  assert.equal(jointLabel(3), "joint_1_4");
  assert.equal(jointLabel(19), "joint_5_4");
  for (const invalid of [null, packet.slice(1), [...packet, 0], packet.map((v, i) => i === 10 ? NaN : v),
    packet.map((v, i) => i === 1 ? 2 : v), packet.map((v, i) => i === 2 ? "1" : v)]) {
    assert.equal(decodeYzDiagnostics(invalid, 1000), null);
  }
  const render = (snapshot, nowMs = 1250) => renderToStaticMarkup(createElement(YzTorqueDiagnostics, { data: snapshot, nowMs }));
  const html = render(data);
  const extended = decodeYzDiagnostics([...packet, -.0032, -.0024, .004, 0, 0, 1], 1000);
  assert(extended);
  assert.deepEqual(extended.targetOffset, [-.0032, -.0024]);
  assert.equal(extended.targetOffsetLimit, .004);
  assert.equal(extended.targetOffsetLimited, true);
  const targetHtml = render(extended);
  assert(!targetHtml.includes("Target speed"));
  const ringPacket = [...packet, -.0032, -.0024, .004, 0, 0, 1, .1, .04, -.02, -.01];
  ringPacket[24+12] = -.08;
  ringPacket[44+12] = .05;
  ringPacket[64+12] = .002;
  const ringData = decodeYzDiagnostics(ringPacket, 1000);
  assert(ringData);
  assert.deepEqual(ringData.ringJ1, { graspTorque: .1, dyDq: .04, dzDq: -.02, deltaQ: -.01 });
  const ringHtml = render(ringData);
  for (const text of ["Ring · joint_4_1", "Opposes grasp component", "Final command without YZ", "+0.1300",
    "Final command with YZ", "+0.0500", "IK Δq:", "-0.573", "IK tip contribution Y/Z:", "-0.400 / +0.200", "Encoder speed: +0.11"]) assert(ringHtml.includes(text), text);
  assert(render(extended).includes("Ring J1 decomposition unavailable"));
  assert.equal(decodeYzDiagnostics([...ringPacket.slice(0,93), NaN], 1000), null);
  assert.equal(torqueRelationship(.1, .02), "Adds to grasp component");
  assert.equal(torqueRelationship(-.1, -.02), "Adds to grasp component");
  assert.equal(torqueRelationship(.1, -.02), "Opposes grasp component");
  assert.equal(torqueRelationship(-.1, .02), "Opposes grasp component");
  assert.equal(torqueRelationship(.1, 0), "No YZ increment");
  assert.equal(torqueRelationship(0, .1), "No grasp component");
  for (const text of ["PD correction:","4.000 / 4.000 mm","CLAMPED","-3.200 / -2.400"]) assert(targetHtml.includes(text), text);
  assert(render(data).includes("PD correction diagnostics unavailable"));
  assert.equal(decodeYzDiagnostics([...packet, 0, 0, 0, 0, 0, 1], 1000), null);
  assert.equal(decodeYzDiagnostics([...packet, 0, 0, .004, 0, 0, 2], 1000), null);
  for (const label of ["YZ allocated", "YZ Δτ after limits", "Final command", "Encoder", "0.0800", "0.0300", "1.2000",
    "5.73", "joint_1_4", "joint_5_4", "20 joint values", "not measured torque"]) assert(html.includes(label), label);
  assert.equal((html.match(/<tbody>.*<\/tbody>/s)[0].match(/<tr>/g) || []).length, 20);
  assert(render(null).includes("WAIT DATA"));
  assert(render(data, 2001).includes("STALE"));
  assert(!render(data, 2001).includes("0.0800"));
  assert(render({ ...data, velocityValid: false }).includes("Unavailable"));
  assert(!render({ ...data, velocityValid: false }).includes("5.73"));
  assert(render({ ...data, jointStateAge: .2 }).includes("Unavailable"));
  assert(render({ ...data, active: false }).includes("NO YZ CORRECTION"));
  console.log("YZ diagnostics: packet alignment, signed per-joint commands, clipping, speed validity and stale display passed");
} finally {
  await server.close();
}
