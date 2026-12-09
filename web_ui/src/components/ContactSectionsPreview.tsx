import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { PcaSection } from "../ros/pcaGeometry";
import type { Point3, RotationMatrix3, GraspDebugMessage } from "../ros/types";
import { fitLocalSurface } from "../ros/localSurfaceFit";
import { rotateVectorToWorld } from "../ros/frames";
import { localSurfacePositions, localSurfaceGrid, LOCAL_SURFACE_INDICES, surfacePositionsInWorld } from "../ros/localSurfaceGeometry";

const COLORS = [0xc84b42, 0x0b8f8f, 0x5965bd, 0xd3920b, 0x7d54a5];

export default function ContactSectionsPreview({ section, contacts, handToWorldRotation, debug }: {
  section: PcaSection | null; contacts: Point3[] | null; handToWorldRotation: RotationMatrix3; debug?: GraspDebugMessage | null;
}) {
  const mount = useRef<HTMLDivElement>(null);
  const fit = useMemo(() => fitLocalSurface(contacts), [contacts]);
  const view = useRef<{
    mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhongMaterial>;
    grid: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
    reference: THREE.LineLoop<THREE.BufferGeometry, THREE.LineDashedMaterial>;
    points: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
    axis: THREE.ArrowHelper; camera: THREE.PerspectiveCamera; controls: OrbitControls;
    fitPending: boolean; render: () => void;
  } | null>(null);
  useEffect(() => {
    const host = mount.current;
    if (!host) return;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); }
    catch (error) { console.error("3D surface preview is unavailable.", error); return; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, .001, 10);
    camera.up.set(0, 0, 1); camera.position.set(.16, .12, .18);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshPhongMaterial({
      color: 0x38bdf8, transparent: true, opacity: .3, side: THREE.DoubleSide, depthWrite: false, shininess: 45,
    }));
    const grid = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x0284c7, transparent: true, opacity: .5, depthWrite: false }));
    const reference = new THREE.LineLoop(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0xb91c1c, dashSize: .003, gapSize: .002 }));
    const points = COLORS.map(color => new THREE.Mesh(new THREE.SphereGeometry(.0015, 12, 8), new THREE.MeshBasicMaterial({ color })));
    const axis = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), .03, 0xf28c28, .005, .003);
    mesh.visible = grid.visible = reference.visible = axis.visible = false;
    points.forEach(point => { point.visible = false; scene.add(point); });
    scene.add(mesh, grid, reference, axis, new THREE.HemisphereLight(0xffffff, 0x94a3b8, 2));
    const light = new THREE.DirectionalLight(0xffffff, 1.5);
    light.position.set(.2, .3, .4); scene.add(light);
    const render = () => renderer.render(scene, camera);
    view.current = { mesh, grid, reference, points, axis, camera, controls, fitPending: true, render };
    controls.addEventListener("change", render);
    const resize = () => {
      if (!host.clientWidth || !host.clientHeight) return;
      renderer.setSize(host.clientWidth, host.clientHeight);
      camera.aspect = host.clientWidth/host.clientHeight; camera.updateProjectionMatrix(); render();
    };
    const observer = new ResizeObserver(resize); observer.observe(host); resize();
    return () => {
      view.current = null; observer.disconnect(); controls.dispose();
      for (const object of [mesh, grid, reference, ...points]) { object.geometry.dispose(); object.material.dispose(); }
      for (const object of [axis.line, axis.cone]) {
        object.geometry.dispose();
        (Array.isArray(object.material) ? object.material : [object.material]).forEach(material => material.dispose());
      }
      renderer.dispose(); renderer.domElement.remove();
    };
  }, []);
  useEffect(() => {
    const current = view.current;
    if (!current) return;
    const model = fit.model;
    const origin = model ? { x: model.referenceX, y: model.centerY, z: model.centerZ }
      : section?.center ?? { x: 0, y: 0, z: 0 };
    const bounds = new THREE.Box3();
    current.points.forEach((point, i) => {
      point.visible = Boolean(contacts?.[i]);
      if (!contacts?.[i]) return;
      const p = rotateVectorToWorld({ x: contacts[i].x-origin.x, y: contacts[i].y-origin.y, z: contacts[i].z-origin.z }, handToWorldRotation);
      point.position.set(p.x, p.y, p.z); bounds.expandByPoint(point.position);
    });
    const source = model ? localSurfacePositions(model) : null;
    current.mesh.visible = current.grid.visible = current.axis.visible = source !== null;
    if (source && model) {
      const positions = surfacePositionsInWorld(source, origin, handToWorldRotation);
      current.mesh.geometry.dispose(); current.mesh.geometry = new THREE.BufferGeometry();
      current.mesh.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      current.mesh.geometry.setIndex(LOCAL_SURFACE_INDICES); current.mesh.geometry.computeVertexNormals();
      current.mesh.geometry.computeBoundingBox(); bounds.union(current.mesh.geometry.boundingBox!);
      current.grid.geometry.dispose(); current.grid.geometry = new THREE.BufferGeometry();
      current.grid.geometry.setAttribute("position", new THREE.BufferAttribute(localSurfaceGrid(positions), 3));
      const handStart = { x: model.minX-.006, y: model.centerY, z: model.centerZ };
      const start = rotateVectorToWorld({ x: handStart.x-origin.x, y: handStart.y-origin.y, z: handStart.z-origin.z }, handToWorldRotation);
      const axis = rotateVectorToWorld({ x: 1, y: 0, z: 0 }, handToWorldRotation);
      current.axis.position.set(start.x, start.y, start.z); current.axis.setDirection(new THREE.Vector3(axis.x, axis.y, axis.z).normalize());
      current.axis.setLength(model.maxX-model.minX+.012, .005, .003);
    }
    current.reference.visible = section !== null;
    if (section) {
      const source = new Float32Array(96*3);
      for (let i = 0; i < 96; i++) {
        const a = section.major*Math.cos(i*2*Math.PI/96), b = section.minor*Math.sin(i*2*Math.PI/96);
        source[i*3] = section.center.x+section.axisU.x*a+section.axisV.x*b;
        source[i*3+1] = section.center.y+section.axisU.y*a+section.axisV.y*b;
        source[i*3+2] = section.center.z+section.axisU.z*a+section.axisV.z*b;
      }
      current.reference.geometry.dispose(); current.reference.geometry = new THREE.BufferGeometry();
      current.reference.geometry.setAttribute("position", new THREE.BufferAttribute(surfacePositionsInWorld(source, origin, handToWorldRotation), 3));
      current.reference.computeLineDistances(); current.reference.geometry.computeBoundingBox(); bounds.union(current.reference.geometry.boundingBox!);
    }
    if (bounds.isEmpty()) current.fitPending = true;
    if (!bounds.isEmpty() && current.fitPending) {
      const sphere = bounds.getBoundingSphere(new THREE.Sphere());
      const distance = Math.max(.01, sphere.radius)/Math.sin(THREE.MathUtils.degToRad(20))*1.2;
      const direction = current.camera.position.clone().sub(current.controls.target).normalize();
      current.camera.far = Math.max(10, distance*3); current.camera.updateProjectionMatrix();
      current.controls.target.copy(sphere.center); current.camera.position.copy(sphere.center).add(direction.multiplyScalar(distance));
      current.controls.update(); current.fitPending = false;
    }
    current.render();
  }, [fit, contacts, section, handToWorldRotation]);
  return <div className="surface-comparison direct-surface-preview">
    <strong>Local X · Circle</strong>
    <div className="surface-preview-controls">
      {debug?.surface_feedback_final_valid && Number.isFinite(debug.surface_feedback_slope) && Number.isFinite(debug.surface_feedback_offset_m) && <strong>
        {debug.surface_feedback_slope! < 0 ? "out" : "in"} · {debug.surface_feedback_offset_m! >= 0 ? "+" : ""}{(debug.surface_feedback_offset_m!*1000).toFixed(3)} mm
      </strong>}
      {fit.radiusSlope !== undefined && <small>Radius slope: {fit.radiusSlope.toFixed(3)} mm/mm</small>}
    </div>
    <div className="surface-preview-content">
      <div ref={mount} className="surface-preview-canvas contact-sections-canvas"
        aria-label="Direct local-X surface fit with five virtual contact points and a dark-red dashed PCA reference" />
    </div>
  </div>;
}
