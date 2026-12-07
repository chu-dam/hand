import assert from "node:assert/strict";
import { contactSectionEllipse } from "./contactSectionEllipses.ts";
const section = { center: { x: .1, y: -.02, z: .08 }, major: .04, minor: .025,
  axisU: { x: 1/Math.sqrt(3), y: 1/Math.sqrt(3), z: 1/Math.sqrt(3) },
  axisV: { x: -1/Math.sqrt(2), y: 1/Math.sqrt(2), z: 0 } };
const normal = { x: -1/Math.sqrt(6), y: -1/Math.sqrt(6), z: 2/Math.sqrt(6) };
const keys = ["x", "y", "z"];
const saved = JSON.stringify(section);
const near = (a, b) => assert(Math.abs(a-b) < 1e-12, `${a} != ${b}`);
for (const [i, scale] of [.8, 1, 1.1, .9, 1.25].entries()) {
  const height = [-.012, -.003, 0, .006, .015][i], phase = [.1, 1.4, 2.6, 3.9, 5.2][i];
  const contact = Object.fromEntries(keys.map(k => [k, section.center[k]+height*normal[k]
    +scale*section.major*Math.cos(phase)*section.axisU[k]+scale*section.minor*Math.sin(phase)*section.axisV[k]]));
  const ellipse = contactSectionEllipse(section, contact);
  assert(ellipse);
  const planarRadius = scale*Math.hypot(section.major*Math.cos(phase), section.minor*Math.sin(phase));
  const distance = Math.hypot(planarRadius, height);
  near(ellipse.height, height); near(ellipse.scale, scale*distance/planarRadius);
  const firstVertex = {};

  near(ellipse.major/ellipse.minor, section.major/section.minor);
  for (const k of keys) {
    near(ellipse.center[k], section.center[k]+height*normal[k]);
    firstVertex[k] = ellipse.center[k]+ellipse.major*Math.cos(ellipse.phase)*section.axisU[k]
      +ellipse.minor*Math.sin(ellipse.phase)*section.axisV[k];
    near(firstVertex[k]-ellipse.center[k], (contact[k]-ellipse.center[k])*distance/planarRadius);
  }
  near(Math.hypot(...keys.map(k => firstVertex[k]-ellipse.center[k])), distance);
  // Normal displacement now contributes to the scale via full 3D distance.
  const raised = Object.fromEntries(keys.map(k => [k, contact[k]+.03*normal[k]]));
  near(contactSectionEllipse(section, raised).scale, scale*Math.hypot(planarRadius, height+.03)/planarRadius);
}
assert.equal(JSON.stringify(section), saved);
assert.equal(contactSectionEllipse(section, { ...section.center }), null);
assert.equal(contactSectionEllipse(section, { x: NaN, y: 0, z: 0 }), null);
assert.equal(contactSectionEllipse({ ...section, minor: 0 }, section.center), null);
assert.equal(contactSectionEllipse({ ...section, axisV: section.axisU }, section.center), null);
console.log("Contact section checks passed: five independent scales/heights, parallel planes, fixed aspect ratio, full 3D center-distance radii including normal height");

const { contactSectionPreviewRings, CONTACT_SECTION_SEGMENTS } = await import("./contactSectionEllipses.ts");
const contacts = [.1, 1.4, 2.6, 3.9, 5.2].map((phase, i) => {
  const height = (i-2)*.003;
  return Object.fromEntries(keys.map(k => [k, section.center[k]+height*normal[k]
    +section.major*Math.cos(phase)*section.axisU[k]+section.minor*Math.sin(phase)*section.axisV[k]]));
});
const rings = contactSectionPreviewRings(section, contacts);

assert.equal(rings.length, 6);
assert(Math.abs(rings[0][0]-section.major) < 1e-8);
near(rings[0][1], 0);
assert.equal(rings[0].length, CONTACT_SECTION_SEGMENTS*3);
for (let i = 0; i < 5; i++) {
  const ellipse = contactSectionEllipse(section, contacts[i]);
  assert(Math.abs(rings[i+1][0]-section.major/ellipse.scale) < 1e-8);
  // This fixture's UxV points toward hand -X; preview +height faces hand +X.
  assert(Math.abs(rings[i+1][1]+ellipse.height*10) < 1e-8);
}
const unexaggerated = contactSectionPreviewRings(section, contacts, 1);
for (let i = 0; i < 6; i++) for (let j = 0; j < rings[i].length; j += 3) {
  assert.equal(rings[i][j], unexaggerated[i][j]);
  assert.equal(rings[i][j+2], unexaggerated[i][j+2]);
  assert(Math.abs(rings[i][j+1]-10*unexaggerated[i][j+1]) < 1e-8);
}
assert.equal(contactSectionPreviewRings(section, contacts.slice(1)), null);
assert.equal(contactSectionPreviewRings(section, contacts, NaN), null);
console.log("Isolated section preview checks passed: reference at zero, five scaled sections, positive-normal orientation and height-only display scaling");

const { contactSectionWall } = await import("./contactSectionEllipses.ts");
const ringsBefore = rings.map(ring => [...ring]);
const wall = contactSectionWall([...rings].reverse());
assert(wall);
assert.deepEqual(rings.map(ring => [...ring]), ringsBefore);
assert(wall.positions.every(Number.isFinite));
assert(wall.indices.every(i => i >= 0 && i < wall.positions.length/3));
assert.equal(wall.indices.length%3, 0);
const rowSize = CONTACT_SECTION_SEGMENTS*3;
const levels = Array.from({ length: wall.positions.length/rowSize }, (_, i) => wall.positions[i*rowSize+1]);
for (let i = 1; i < levels.length; i++) assert(levels[i] > levels[i-1]);
for (const ring of rings) {
  const row = levels.findIndex(h => Math.abs(h-ring[1]) < 1e-7);
  assert(row >= 0, "Every section height must be retained");
  assert(wall.positions[row*rowSize] >= ring[0]-1e-7);
}
const radii = levels.map((_, i) => wall.positions[i*rowSize]);
assert(Math.max(...radii) <= Math.max(...rings.map(r => r[0]))+1e-7);
assert(Math.min(...radii) >= Math.min(...rings.map(r => r[0]))-1e-7);
assert.equal(contactSectionWall([rings[0], rings[0]]), null);
const outer = new Float32Array(rings[0]);
for (let i = 0; i < outer.length; i += 3) { outer[i] *= 1.2; outer[i+2] *= 1.2; }
const merged = contactSectionWall([rings[0], outer, rings[1]]);
assert(merged);
const mergedRows = Array.from({ length: merged.positions.length/rowSize }, (_, i) => i*rowSize);
const zeroRow = mergedRows.find(row => Math.abs(merged.positions[row+1]) < 1e-7);
assert(Math.abs(merged.positions[zeroRow]-outer[0]) < 1e-7);
assert.equal(contactSectionWall([new Float32Array([NaN])]), null);
console.log("Section wall checks passed: sorted heights, section boundaries, bounded smooth interpolation, closed circumference and duplicate-height handling");

const exaggerated = contactSectionPreviewRings(section, contacts, 10, 15);
assert.deepEqual(exaggerated[0], rings[0]);
for (let i = 0; i < contacts.length; i++) {
  const actual = contactSectionEllipse(section, contacts[i]);
  const expected = Math.max(.05, 1+15*(1/actual.scale-1));
  assert(Math.abs(exaggerated[i+1][0]-section.major*expected) < 1e-8);
  for (let j = 0; j < CONTACT_SECTION_SEGMENTS; j++) {
    assert.equal(exaggerated[i+1][j*3+1], rings[i+1][j*3+1]);
  }
}
assert.equal(contactSectionPreviewRings(section, contacts, 10, NaN), null);
assert.equal(contactSectionPreviewRings(section, contacts, 10, 0), null);

const measuredScales = [1.2, .8, 1, .9, 1.1];
const inverseContacts = measuredScales.map((scale, i) => {
  const angle = [.1, 1.4, 2.6, 3.9, 5.2][i];
  return Object.fromEntries(keys.map(k => [k, section.center[k]
    +scale*section.major*Math.cos(angle)*section.axisU[k]+scale*section.minor*Math.sin(angle)*section.axisV[k]]));
});
for (const gain of [1, 5, 15, 30]) {
  const display = contactSectionPreviewRings(section, inverseContacts, 10, gain);
  assert.deepEqual(display[0], rings[0]);
  for (let i = 0; i < measuredScales.length; i++) {
    const expected = Math.max(.05, 1+gain*(1/measuredScales[i]-1));
    assert(Math.abs(display[i+1][0]/section.major-expected) < 1e-6);
    if (measuredScales[i] > 1) assert(display[i+1][0] < display[0][0]);
    if (measuredScales[i] < 1) assert(display[i+1][0] > display[0][0]);
  }
}
console.log("Inverse display checks passed: larger actual radius draws smaller, smaller draws larger, reference fixed and exaggeration remains positive");

const { contactSectionPreviewToWorld } = await import("./contactSectionEllipses.ts");
const { IDENTITY_ROTATION_MATRIX, DOWNWARD_ROTATION_MATRIX, rotateVectorToWorld } = await import("./frames.ts");
const savedRings = rings.map(ring => [...ring]);
for (const rotation of [IDENTITY_ROTATION_MATRIX, DOWNWARD_ROTATION_MATRIX]) {
  for (let i = 0; i < rings.length; i++) {
    const world = contactSectionPreviewToWorld(section, rings[i], rotation);
    const height = i === 0 ? 0 : contactSectionEllipse(section, contacts[i-1]).height*10;
    const expectedCenter = rotateVectorToWorld(Object.fromEntries(keys.map(k => [k, height*normal[k]])), rotation);
    const centroid = keys.map((_, axis) => Array.from({ length: CONTACT_SECTION_SEGMENTS }, (_, j) => world[j*3+axis]).reduce((a,b) => a+b,0)/CONTACT_SECTION_SEGMENTS);
    keys.forEach((key, axis) => assert(Math.abs(centroid[axis]-expectedCenter[key]) < 1e-8));
    const expectedFirst = rotateVectorToWorld(Object.fromEntries(keys.map(k => [k,
      rings[i][0]*section.axisU[k]+height*normal[k]])), rotation);
    keys.forEach((key, axis) => assert(Math.abs(world[axis]-expectedFirst[key]) < 1e-8));
  }
}
assert.deepEqual(rings.map(ring => [...ring]), savedRings);
// Changing hand-to-world rotation changes real world vertical order, without relocating a finger.
const identityCenter = contactSectionPreviewToWorld(section, new Float32Array([0,.1,0]), IDENTITY_ROTATION_MATRIX);
const downwardCenter = contactSectionPreviewToWorld(section, new Float32Array([0,.1,0]), DOWNWARD_ROTATION_MATRIX);
assert.notEqual(identityCenter[2], downwardCenter[2]);
console.log("World orientation checks passed: PCA basis restored, actual hand-to-world rotation applied, section center heights preserved and no forced pinky relocation");
