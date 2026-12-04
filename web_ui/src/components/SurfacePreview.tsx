import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { LocalSurfaceModel } from "../ros/localSurfaceFit";
import type { SurfaceFrame } from "../ros/fixedSurfaceFrame";
import { LOCAL_SURFACE_INDICES, SURFACE_HEIGHT_SEGMENTS, SURFACE_RING_SEGMENTS, localSurfaceGrid } from "../ros/localSurfaceGeometry";
import { surfacePreviewPositions } from "../ros/surfacePreviewGeometry";

export default function SurfacePreview({ model, frame, reason }: {
  model: LocalSurfaceModel | null; frame: SurfaceFrame | null; reason: string;
}) {
  const mount = useRef<HTMLDivElement>(null);
  const view = useRef<{
    mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
    grid: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
    ends: THREE.Mesh<THREE.TubeGeometry, THREE.MeshBasicMaterial>[];
    axis: THREE.ArrowHelper; render: () => void;
  } | null>(null);
  const [taperGain, setTaperGain] = useState(5);
  const heightScale = 10;
  const [rendererError, setRendererError] = useState(false);
  useEffect(() => {
    if (!mount.current) return;
    const host = mount.current;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); }
    catch { setRendererError(true); return; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, .001, 10);
    camera.position.set(.16, .12, .18);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: .4, side: THREE.DoubleSide, depthWrite: false,
    }));
    const grid = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x0284c7 }));
    const axis = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), .03, 0xf28c28, .005, .003);
    mesh.visible = grid.visible = axis.visible = false;
    const ends = [0, 1].map(() => {
      const ring = new THREE.Mesh(new THREE.TubeGeometry(), new THREE.MeshBasicMaterial());
      ring.visible = false;
      scene.add(ring);
      return ring;
    });
    scene.add(mesh, grid, axis);
    const render = () => renderer.render(scene, camera);
    view.current = { mesh, grid, ends, axis, render };
    controls.addEventListener("change", render);
    const resize = () => {
      const width = host.clientWidth, height = host.clientHeight;
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width/height;
      camera.updateProjectionMatrix();
      render();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();
    return () => {
      view.current = null;
      observer.disconnect(); controls.dispose();
      mesh.geometry.dispose(); mesh.material.dispose();
      grid.geometry.dispose(); grid.material.dispose();
      ends.forEach(ring => { ring.geometry.dispose(); ring.material.dispose(); });
      for (const object of [axis.line, axis.cone]) {
        object.geometry.dispose();
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        materials.forEach(material => material.dispose());
      }
      renderer.dispose(); renderer.domElement.remove();
    };
  }, []);
  useEffect(() => {
    const current = view.current;
    if (!current) return;
    const positions = model && frame ? surfacePreviewPositions(model, frame, heightScale, taperGain) : null;
    current.mesh.visible = current.grid.visible = current.axis.visible = positions !== null;
    current.ends.forEach(ring => { ring.visible = positions !== null; });
    if (positions && model) {
      current.ends.forEach((ring, end) => {
        const row = end*SURFACE_HEIGHT_SEGMENTS;
        const points = Array.from({ length: SURFACE_RING_SEGMENTS }, (_, j) => {
          const i = (row*(SURFACE_RING_SEGMENTS+1)+j)*3;
          return new THREE.Vector3(positions[i], positions[i+1], positions[i+2]);
        });
        ring.geometry.dispose();
        ring.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, true), SURFACE_RING_SEGMENTS, .00065, 6, true);
        const larger = end === 0 ? model.radiusSquaredSlope < 0 : model.radiusSquaredSlope > 0;
        ring.material.color.setHex(model.radiusSquaredSlope === 0 ? 0x64748b : larger ? 0xef4444 : 0x2563eb);
      });
      current.mesh.geometry.dispose();
      current.mesh.geometry = new THREE.BufferGeometry();
      current.mesh.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      current.mesh.geometry.setIndex(LOCAL_SURFACE_INDICES);
      current.grid.geometry.dispose();
      current.grid.geometry = new THREE.BufferGeometry();
      current.grid.geometry.setAttribute("position", new THREE.BufferAttribute(localSurfaceGrid(positions), 3));
      const height = (model.maxX-model.minX)*heightScale;
      current.axis.position.set(0, -height/2-.008, 0);
      current.axis.setLength(height+.016, .005, .003);
    }
    current.render();
  }, [model, frame, heightScale, taperGain]);
  return <div className="surface-comparison">
    <strong>PCA-plane surface · live 5F</strong>
    <div className="surface-preview-controls">
    <small>Height exaggeration · 10.0× (fixed)</small>
    <label className="surface-height-control">Taper exaggeration · {taperGain.toFixed(1)}×
      <input type="range" min="1" max="20" step="0.1" value={taperGain}
        onChange={event => setTaperGain(Number(event.target.value))} />
    </label>
    </div>
    <div className="surface-preview-content">
    <div ref={mount} className="surface-preview-canvas" aria-label="Isolated estimated surface; orange arrow is the PCA plane normal" />
    {rendererError ? <small>3D preview is unavailable in this browser.</small> : !model && <small>{reason}</small>}
    </div>
  </div>;
}
