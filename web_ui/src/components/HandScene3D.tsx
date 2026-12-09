import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { ColladaLoader } from "three/examples/jsm/loaders/ColladaLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import URDFLoader, { type URDFRobot } from "urdf-loader";

import {
  vectorMagnitude,
  type GraspDebugMessage,
  type HandSide,
  type JointStateMessage,
  type Point3,
  type RotationMatrix3,
} from "../ros/types";
import { DEMO_ROTATION_MATRIX, DOWNWARD_ROTATION_MATRIX, IDENTITY_ROTATION_MATRIX } from "../ros/frames";
import { pcaSectionFromDebug, type PcaSection } from "../ros/pcaGeometry";
import TriangleHeightPanel from "./TriangleHeightPanel";
import SurfacePreview from "./SurfacePreview";
import ContactSectionsPreview from "./ContactSectionsPreview";
import { surfaceSnapshotFromDebug } from "../ros/surfaceSnapshot";
import { virtualContactsFromDebug } from "../ros/virtualContacts";
import { surfaceFrameFromSection, fitInSurfaceFrame, surfacePositionsToHand, type SurfaceFrame } from "../ros/fixedSurfaceFrame";
import { surfaceFitFromDebug } from "../ros/localSurfaceFit";
import { LOCAL_SURFACE_INDICES, SURFACE_VERTEX_COUNT, localSurfacePositions, localSurfaceGrid as buildSurfaceGrid } from "../ros/localSurfaceGeometry";

const EXPECTED_JOINTS = new Set(
  Array.from({ length: 5 }, (_, fingerIndex) =>
    Array.from({ length: 4 }, (_, jointIndex) =>
      `joint_${fingerIndex + 1}_${jointIndex + 1}`,
    ),
  ).flat(),
);

const FINGER_COLORS = [0xc84b42, 0x0b8f8f, 0x5965bd, 0xd3920b, 0x7d54a5];
const FORCE_COLOR = 0x0b8f8f;
const UPWARD_ROTATION_MATRIX: RotationMatrix3 = [
  0, 0, -1,
  0, 1, 0,
  1, 0, 0,
];
const MODEL_PACKAGE = "dg5f_s_description";
const MODEL_ROOT = "robot/dg5f_s_description";
type ViewerStatus = "loading" | "ready" | "error";

interface ViewerState {
  status: ViewerStatus;
  detail: string;
}

interface HandScene3DProps {
  handSide: HandSide;
  jointState: JointStateMessage | null;
  debug: GraspDebugMessage | null;
  handToWorldRotation: RotationMatrix3;
  orientationFromTopic: boolean;
  rotationControlsEnabled: boolean;
  compensationControlsEnabled: boolean;
  controlsReady: boolean;
  onRotationMatrix: (value: number[]) => boolean;
  onCompensationMode: (value: number) => boolean;
  onPose: (value: number) => boolean;
  onGrasp: (value: number) => boolean;
  onContinuousRotation: (enable: boolean) => boolean;
  onBlindDirectionToggle: () => boolean;
}

interface DebugOverlay {
  forces: THREE.ArrowHelper[];
  geometricCentroid: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  virtualCentroid: THREE.Mesh<THREE.OctahedronGeometry, THREE.MeshBasicMaterial>;
  estimatedSection: THREE.LineLoop;
  estimatedCenter: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  virtualContacts: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
  localSurface: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  localSurfaceGrid: THREE.LineSegments;
}

function assetUrl(path: string): string {
  const base = import.meta.env.BASE_URL.endsWith("/")
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`;
  return `${base}${path.replace(/^\//, "")}`;
}

function isFinitePoint(point: Point3 | undefined): point is Point3 {
  return Boolean(
    point
      && Number.isFinite(point.x)
      && Number.isFinite(point.y)
      && Number.isFinite(point.z),
  );
}

function applyJointState(robot: URDFRobot, state: JointStateMessage | null): number {
  if (!state) return 0;

  const values: Record<string, number> = {};
  const count = Math.min(state.name.length, state.position.length);

  for (let index = 0; index < count; index += 1) {
    const name = state.name[index];
    const position = state.position[index];
    if (name in robot.joints && Number.isFinite(position)) {
      values[name] = position;
    }
  }

  robot.setJointValues(values);
  robot.updateMatrixWorld(true);
  return Object.keys(values).length;
}

function createDebugOverlay(): DebugOverlay {
  const group = new THREE.Group();
  group.name = "grasp-debug-overlay";

  const forces = FINGER_COLORS.map((_, index) => {
    const arrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(),
      0.01,
      FORCE_COLOR,
      0.004,
      0.0025,
    );
    arrow.name = `debug-total-force-${index + 1}`;
    arrow.visible = false;
    group.add(arrow);
    return arrow;
  });

  const geometricCentroid = new THREE.Mesh(
    new THREE.SphereGeometry(0.005, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xf1b632 }),
  );
  geometricCentroid.name = "debug-geometric-centroid";
  geometricCentroid.visible = false;
  group.add(geometricCentroid);

  const virtualCentroid = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.006),
    new THREE.MeshBasicMaterial({ color: 0xef4444 }),
  );
  virtualCentroid.name = "debug-virtual-centroid";
  virtualCentroid.visible = false;
  group.add(virtualCentroid);

  const estimatedSection = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(Array.from({ length: 96 }, () => new THREE.Vector3())),
    new THREE.LineBasicMaterial({ color: 0x7c3aed, depthTest: true }),
  );
  estimatedSection.name = "debug-pca-uv-section";
  estimatedSection.visible = false;
  estimatedSection.renderOrder = 4;
  group.add(estimatedSection);
  const estimatedCenter = new THREE.Mesh(
    new THREE.SphereGeometry(0.004, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0x7c3aed, depthTest: false }),
  );
  estimatedCenter.name = "debug-estimated-center";
  estimatedCenter.visible = false;
  estimatedCenter.renderOrder = 10;
  group.add(estimatedCenter);

  const virtualContacts = FINGER_COLORS.map(color => {
    const marker = new THREE.Mesh(new THREE.SphereGeometry(.002, 12, 8),
      new THREE.MeshBasicMaterial({ color, depthTest: true }));
    marker.visible = false;
    group.add(marker);
    return marker;
  });
  const surfaceGeometry = new THREE.BufferGeometry();
  surfaceGeometry.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(SURFACE_VERTEX_COUNT*3), 3));
  surfaceGeometry.setIndex(LOCAL_SURFACE_INDICES);
  const localSurface = new THREE.Mesh(surfaceGeometry, new THREE.MeshBasicMaterial({
    color: 0x38bdf8, transparent: true, opacity: .22, side: THREE.DoubleSide, depthTest: true, depthWrite: false,
  }));
  localSurface.name = "debug-live-local-surface-fit";
  localSurface.visible = false;
  const localSurfaceGrid = new THREE.LineSegments(
    new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(buildSurfaceGrid(new Float32Array(SURFACE_VERTEX_COUNT*3)), 3)),
    new THREE.LineBasicMaterial({ color: 0x0284c7, transparent: true, opacity: .65, depthTest: true, depthWrite: false }),
  );
  localSurfaceGrid.visible = false;
  group.add(localSurface, localSurfaceGrid);
  return {
    forces,
    geometricCentroid,
    virtualCentroid,
    estimatedSection,
    estimatedCenter,
    virtualContacts,
    localSurface,
    localSurfaceGrid,
  };
}

function applyHandToWorldRotation(
  frame: THREE.Group,
  handToWorldRotation: RotationMatrix3 | null,
) {
  frame.quaternion.identity();
  if (handToWorldRotation !== null) {
    const rotation = new THREE.Matrix4().set(
      handToWorldRotation[0], handToWorldRotation[1], handToWorldRotation[2], 0,
      handToWorldRotation[3], handToWorldRotation[4], handToWorldRotation[5], 0,
      handToWorldRotation[6], handToWorldRotation[7], handToWorldRotation[8], 0,
      0, 0, 0, 1,
    );
    frame.setRotationFromMatrix(rotation);
  }
  frame.updateMatrixWorld(true);
}

function createAxisLabel(label: string, color: number): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 96;
  const context = canvas.getContext("2d");
  if (context) {
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.font = "900 58px system-ui, sans-serif";
    context.lineJoin = "round";
    context.lineWidth = 12;
    context.strokeStyle = "rgba(255, 255, 255, 0.96)";
    context.strokeText(label, 48, 50);
    context.fillStyle = `#${color.toString(16).padStart(6, "0")}`;
    context.fillText(label, 48, 50);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.name = `world-axis-${label.toLowerCase()}-label`;
  sprite.scale.setScalar(0.018);
  sprite.renderOrder = 8;
  return sprite;
}

function createWorldAxes(): THREE.Group {
  const length = 0.085;
  const labelOffset = length + 0.012;
  const group = new THREE.Group();
  group.name = "world-axes";

  const axes = new THREE.AxesHelper(length);
  axes.name = "world-axes-lines";
  axes.renderOrder = 7;
  group.add(axes);

  const xLabel = createAxisLabel("X", 0xef4444);
  xLabel.position.set(labelOffset, 0, 0);
  const yLabel = createAxisLabel("Y", 0x22a06b);
  yLabel.position.set(0, labelOffset, 0);
  const zLabel = createAxisLabel("Z", 0x3b82f6);
  zLabel.position.set(0, 0, labelOffset);
  group.add(xLabel, yLabel, zLabel);
  return group;
}

function addOverlayToFrame(frame: THREE.Group, overlay: DebugOverlay) {
  overlay.forces.forEach((arrow) => frame.add(arrow));
  overlay.virtualContacts.forEach(marker => frame.add(marker));
  frame.add(
    overlay.geometricCentroid,
    overlay.virtualCentroid,
    overlay.estimatedSection,
    overlay.estimatedCenter,
    overlay.localSurface,
    overlay.localSurfaceGrid,
  );
}

function updateDebugOverlay(
  overlay: DebugOverlay,
  debug: GraspDebugMessage | null,
  forceScaleMillimeters: number,
  worldOrientationAvailable: boolean,
  presentationMode = false,
  contactDebug: GraspDebugMessage | null = null,
  showSurface = true,
  surfaceFrame: SurfaceFrame | null = null,
  contactSection: PcaSection | null = null,
): void {
  const frameMatches = debug?.header.frame_id === "link_base";
  const showWorldOverlay = frameMatches && worldOrientationAvailable;
  const directSurface = debug?.pose_type === 6;
  const fit = !directSurface && surfaceFrame ? fitInSurfaceFrame(contactDebug, surfaceFrame) : surfaceFitFromDebug(contactDebug);
  const model = showWorldOverlay && showSurface ? fit.model : undefined;
  const modelPositions = model ? localSurfacePositions(model) : null;
  const surface = modelPositions && surfaceFrame && !directSurface ? surfacePositionsToHand(modelPositions, surfaceFrame) : modelPositions;
  overlay.localSurface.visible = surface !== null;
  overlay.localSurfaceGrid.visible = surface !== null;
  if (surface) {
    const positions = overlay.localSurface.geometry.getAttribute("position");
    (positions.array as Float32Array).set(surface);
    positions.needsUpdate = true;
    overlay.localSurface.geometry.computeBoundingSphere();
    const lines = overlay.localSurfaceGrid.geometry.getAttribute("position");
    (lines.array as Float32Array).set(buildSurfaceGrid(surface));
    lines.needsUpdate = true;
    overlay.localSurfaceGrid.geometry.computeBoundingSphere();
  }

  overlay.virtualContacts.forEach((marker, index) => {
    const point = contactDebug?.fingertip_positions[index];
    marker.visible = showWorldOverlay && isFinitePoint(point);
    if (point && marker.visible) marker.position.set(point.x, point.y, point.z);
  });

  overlay.forces.forEach((arrow, index) => {
    const point = debug?.fingertip_positions[index];
    const force = debug?.total_forces[index];
    const magnitude = vectorMagnitude(force);
    const visible = !presentationMode
      && showWorldOverlay
      && isFinitePoint(point)
      && isFinitePoint(force)
      && magnitude > 1e-6;

    arrow.visible = visible;
    if (!visible || !point || !force) return;

    const direction = new THREE.Vector3(force.x, force.y, force.z).normalize();
    const length = Math.min((magnitude * forceScaleMillimeters) / 1_000, 0.12);
    arrow.position.set(point.x, point.y, point.z);
    arrow.setDirection(direction);
    arrow.setLength(
      length,
      Math.min(length * 0.34, 0.012),
      Math.min(length * 0.2, 0.006),
    );
  });

  const showCentroids = !presentationMode
    && showWorldOverlay
    && debug?.controller_state === "GROPED_GRASP";
  const geometricPoint = debug?.geometric_centroid;
  const virtualPoint = debug?.virtual_centroid;

  overlay.geometricCentroid.visible = showCentroids && isFinitePoint(geometricPoint);
  if (overlay.geometricCentroid.visible && geometricPoint) {
    overlay.geometricCentroid.position.set(
      geometricPoint.x,
      geometricPoint.y,
      geometricPoint.z,
    );
  }

  overlay.virtualCentroid.visible = showCentroids && isFinitePoint(virtualPoint);
  if (overlay.virtualCentroid.visible && virtualPoint) {
    overlay.virtualCentroid.position.set(virtualPoint.x, virtualPoint.y, virtualPoint.z);
  }

  const section = debug?.pose_type === 6 ? contactSection : pcaSectionFromDebug(debug);
  overlay.estimatedSection.visible = showWorldOverlay && section !== null;
  (overlay.estimatedSection.material as THREE.LineBasicMaterial).color.setHex(directSurface ? 0xb91c1c : 0x7c3aed);
  overlay.estimatedCenter.visible = overlay.estimatedSection.visible && !presentationMode;
  if (!section) return;
  const positions = overlay.estimatedSection.geometry.getAttribute("position");
  for (let i = 0; i < positions.count; i += 1) {
    const t = 2 * Math.PI * i / positions.count;
    const u = section.major * Math.cos(t), v = section.minor * Math.sin(t);
    positions.setXYZ(
      i,
      section.center.x + section.axisU.x * u + section.axisV.x * v,
      section.center.y + section.axisU.y * u + section.axisV.y * v,
      section.center.z + section.axisU.z * u + section.axisV.z * v,
    );
  }
  positions.needsUpdate = true;
  overlay.estimatedSection.geometry.computeBoundingSphere();
  overlay.estimatedCenter.position.set(section.center.x, section.center.y, section.center.z);
}

function disposeObject(root: THREE.Object3D) {
  root.traverse((object) => {
    if (object instanceof THREE.Sprite) {
      object.material.map?.dispose();
      object.material.dispose();
      return;
    }
    if (!(object instanceof THREE.Mesh) && !(object instanceof THREE.Line)) return;

    object.geometry?.dispose();
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    materials.forEach((material) => material?.dispose());
  });
}

function errorText(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === "string" && error) return error;
  return "Unable to load the 3D model.";
}

export function HandScene3D({
  handSide,
  jointState,
  debug,
  handToWorldRotation,
  orientationFromTopic,
  rotationControlsEnabled,
  compensationControlsEnabled,
  controlsReady,
  onRotationMatrix,
  onCompensationMode,
  onPose,
  onGrasp,
  onContinuousRotation,
  onBlindDirectionToggle,
}: HandScene3DProps) {
  const panelRef = useRef<HTMLElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const robotRef = useRef<URDFRobot | null>(null);
  const handFrameRef = useRef<THREE.Group | null>(null);
  const overlayRef = useRef<DebugOverlay | null>(null);
  const latestJointState = useRef(jointState);
  const latestDebug = useRef(debug);
  const latestHandToWorldRotation = useRef(handToWorldRotation);
  const snapshot = useMemo(() => surfaceSnapshotFromDebug(debug),
    [handSide, debug?.pose_type, debug?.surface_feedback_snapshot_id, debug?.surface_feedback_final_valid, debug?.surface_feedback_valid]);
  const contacts = useMemo(() => debug?.pose_type === 6 ? snapshot
    : virtualContactsFromDebug(debug), [debug, jointState, handSide, snapshot]);
  const latestContacts = useRef(contacts);
  const latestShowSurface = useRef(true);
  const referenceFrame = useMemo(() => {
    const section = debug?.pose_type === 6 ? null : contacts?.section;
    return section ? surfaceFrameFromSection(section) : null;
  }, [debug, contacts]);
  const latestSurfaceFrame = useRef<SurfaceFrame | null>(null);
  const uvnFit = useMemo(() => referenceFrame ? fitInSurfaceFrame(contacts?.debug ?? null, referenceFrame) : null, [contacts, referenceFrame]);
  const latestForceScale = useRef(16);
  const presentationModeRef = useRef(false);
  const renderRef = useRef<() => void>(() => undefined);
  const resetViewRef = useRef<() => void>(() => undefined);
  const [forceScale, setForceScale] = useState(16);
  const [presentationMode, setPresentationMode] = useState(false);
  const [showSurface, setShowSurface] = useState(true);
  const [lastFullscreenCommand, setLastFullscreenCommand] = useState<
    "pre-grasp" | "5f" | "rotation" | null
  >(null);
  const [viewer, setViewer] = useState<ViewerState>({
    status: "loading",
    detail: "Preparing the DG5F-S CAD model",
  });

  const mappedJointCount = useMemo(() => {
    if (!jointState) return 0;
    const observed = new Set<string>();
    jointState.name.forEach((name, index) => {
      const position = jointState.position[index];
      if (EXPECTED_JOINTS.has(name) && Number.isFinite(position)) observed.add(name);
    });
    return observed.size;
  }, [jointState]);

  useEffect(() => {
    const onFullscreenChange = () => {
      setPresentationMode(document.fullscreenElement === panelRef.current);
    };
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => document.removeEventListener("fullscreenchange", onFullscreenChange);
  }, []);

  useEffect(() => {
    presentationModeRef.current = presentationMode;
    const scene = sceneRef.current;
    const axes = scene?.getObjectByName("world-axes");
    if (axes) axes.visible = !presentationMode;
    const overlay = overlayRef.current;
    if (overlay) {
      updateDebugOverlay(
        overlay,
        latestDebug.current,
        latestForceScale.current,
        true,
        presentationMode,
        latestContacts.current?.debug ?? null,
        latestShowSurface.current,
        latestSurfaceFrame.current,
        latestContacts.current?.section ?? null,
      );
    }
    renderRef.current();
  }, [presentationMode]);

  useEffect(() => {
    latestJointState.current = jointState;
    const robot = robotRef.current;
    if (!robot) return;
    applyJointState(robot, jointState);
    renderRef.current();
  }, [jointState]);

  useEffect(() => {
    latestHandToWorldRotation.current = handToWorldRotation;
    const handFrame = handFrameRef.current;
    if (handFrame) applyHandToWorldRotation(handFrame, handToWorldRotation);
    const overlay = overlayRef.current;
    if (overlay) {
      updateDebugOverlay(
        overlay,
        latestDebug.current,
        latestForceScale.current,
        true,
        presentationModeRef.current,
        latestContacts.current?.debug ?? null,
        latestShowSurface.current,
        latestSurfaceFrame.current,
        latestContacts.current?.section ?? null,
      );
    }
    renderRef.current();
  }, [handToWorldRotation]);

  useEffect(() => {
    latestDebug.current = debug;
    latestContacts.current = contacts;
    latestForceScale.current = forceScale;
    latestShowSurface.current = showSurface && (debug?.pose_type === 6 || referenceFrame !== null);
    latestSurfaceFrame.current = referenceFrame;
    const overlay = overlayRef.current;
    if (!overlay) return;
    updateDebugOverlay(
      overlay,
      debug,
      forceScale,
      true,
      presentationModeRef.current,
      latestContacts.current?.debug ?? null,
      latestShowSurface.current,
      latestSurfaceFrame.current,
      latestContacts.current?.section ?? null,
    );
    renderRef.current();
  }, [debug, forceScale, contacts, showSurface, referenceFrame]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    let disposed = false;
    let robotForCleanup: URDFRobot | null = null;
    const failedAssets: string[] = [];

    setViewer({ status: "loading", detail: "Preparing the DG5F-S CAD model" });

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (error) {
      setViewer({ status: "error", detail: errorText(error) });
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xf4f8f9, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.domElement.className = "hand-canvas";
    renderer.domElement.setAttribute("aria-label", "Interactive DG5F-S 3D hand viewer");
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    sceneRef.current = scene;
    const camera = new THREE.PerspectiveCamera(38, 1, 0.001, 10);
    camera.position.set(0.38, 0.2, 0.3);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.screenSpacePanning = true;
    controls.target.set(0, 0.09, 0);
    controls.minDistance = 0.08;
    controls.maxDistance = 1.4;

    scene.add(new THREE.HemisphereLight(0xeefbff, 0x57636a, 2.2));
    const keyLight = new THREE.DirectionalLight(0xffffff, 3.1);
    keyLight.position.set(0.6, 0.8, 0.5);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x8bd5d2, 1.1);
    fillLight.position.set(-0.4, 0.3, -0.5);
    scene.add(fillLight);

    // ROS uses Z-up while Three.js uses Y-up. The outer group performs only
    // that display conversion. World axes stay fixed in this group; the hand
    // and all link_base debug geometry rotate below it by R_hand_to_world.
    const worldFrame = new THREE.Group();
    worldFrame.name = "ros-world-frame";
    worldFrame.rotation.x = -Math.PI / 2;
    scene.add(worldFrame);
    const worldAxes = createWorldAxes();
    worldAxes.visible = !presentationModeRef.current;
    worldFrame.add(worldAxes);

    const handFrame = new THREE.Group();
    handFrame.name = "hand-in-world-frame";
    handFrameRef.current = handFrame;
    applyHandToWorldRotation(handFrame, latestHandToWorldRotation.current);
    worldFrame.add(handFrame);

    const overlay = createDebugOverlay();
    overlayRef.current = overlay;
    addOverlayToFrame(handFrame, overlay);
    updateDebugOverlay(
      overlay,
      latestDebug.current,
      latestForceScale.current,
      true,
      presentationModeRef.current,
      latestContacts.current?.debug ?? null,
      latestShowSurface.current,
      latestSurfaceFrame.current,
      latestContacts.current?.section ?? null,
    );

    const render = () => renderer.render(scene, camera);
    renderRef.current = render;

    const fitView = () => {
      const robot = robotRef.current;
      if (!robot) return;

      handFrame.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(robot);
      if (box.isEmpty()) return;

      const sphere = box.getBoundingSphere(new THREE.Sphere());
      const radius = Math.max(sphere.radius, 0.08);
      const verticalFov = THREE.MathUtils.degToRad(camera.fov);
      const distance = (radius / Math.sin(verticalFov / 2)) * 1.18;
      const viewDirection = new THREE.Vector3(1.25, 0.58, 0.92).normalize();

      camera.near = Math.max(radius / 100, 0.001);
      camera.far = Math.max(radius * 30, 5);
      camera.position.copy(sphere.center).addScaledVector(viewDirection, distance);
      camera.updateProjectionMatrix();

      controls.target.copy(sphere.center);
      controls.minDistance = Math.max(radius * 0.7, 0.06);
      controls.maxDistance = Math.max(radius * 8, 0.8);
      controls.update();
      controls.saveState();
      render();
    };

    resetViewRef.current = () => {
      controls.reset();
      render();
    };

    const resize = () => {
      const width = Math.max(mount.clientWidth, 1);
      const height = Math.max(mount.clientHeight, 1);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      render();
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(mount);
    resize();

    const onContextLost = (event: Event) => {
      event.preventDefault();
      if (!disposed) {
        setViewer({ status: "error", detail: "WebGL context lost. Refresh the page to reconnect." });
      }
    };
    renderer.domElement.addEventListener("webglcontextlost", onContextLost);

    renderer.setAnimationLoop(() => {
      controls.update();
      render();
    });

    const manager = new THREE.LoadingManager();
    manager.onProgress = (_url, loaded, total) => {
      if (!disposed) {
        setViewer({ status: "loading", detail: `Loading CAD meshes · ${loaded}/${total}` });
      }
    };
    manager.onError = (url) => failedAssets.push(url);
    manager.onLoad = () => {
      if (disposed) return;
      window.requestAnimationFrame(() => {
        if (disposed) return;
        fitView();
        if (failedAssets.length > 0) {
          setViewer({
            status: "error",
            detail: `Failed to load ${failedAssets.length} CAD mesh${failedAssets.length === 1 ? "" : "es"}.`,
          });
        } else {
          setViewer({ status: "ready", detail: "Synchronized with live JointState" });
        }
      });
    };

    const loader = new URDFLoader(manager);
    loader.packages = { [MODEL_PACKAGE]: assetUrl(MODEL_ROOT) };
    loader.parseVisual = true;
    loader.parseCollision = false;
    loader.loadMeshCb = (path, loadingManager, material, done) => {
      if (/\.stl(?:$|\?)/i.test(path)) {
        new STLLoader(loadingManager).load(
          path,
          (geometry) => done(new THREE.Mesh(geometry, material)),
          undefined,
          (error) => done(
            new THREE.Group(),
            new Error(errorText(error)),
          ),
        );
        return;
      }

      const fileLoader = new THREE.FileLoader(loadingManager);
      fileLoader.setResponseType("text");
      fileLoader.load(
        path,
        (data) => {
          try {
            const source = typeof data === "string"
              ? data
              : new TextDecoder().decode(data);

            // The vendor meshes use ROS Z-up coordinates. Telling ColladaLoader
            // that the source is already Y-up prevents its automatic root
            // rotation (and repeated warning); worldFrame converts the ROS
            // world coordinates for display afterward.
            const rosFrameSource = source.replace(
              /<up_axis>\s*Z_UP\s*<\/up_axis>/i,
              "<up_axis>Y_UP</up_axis>",
            );
            const colladaLoader = new ColladaLoader(loadingManager);
            const result = colladaLoader.parse(
              rosFrameSource,
              THREE.LoaderUtils.extractUrlBase(path),
            );

            if (!result) {
              done(
                new THREE.Group(),
                new Error(`Empty Collada model: ${path}`),
              );
              return;
            }

            done(result.scene);
          } catch (error) {
            done(
              new THREE.Group(),
              new Error(errorText(error)),
            );
          }
        },
        undefined,
        (error) => done(
          new THREE.Group(),
          new Error(errorText(error)),
        ),
      );
    };

    loader.load(
      assetUrl(`${MODEL_ROOT}/urdf/dg5fs_${handSide}.urdf`),
      (robot) => {
        if (disposed) {
          disposeObject(robot);
          return;
        }
        robotForCleanup = robot;
        robotRef.current = robot;
        EXPECTED_JOINTS.forEach((jointName) => {
          const joint = robot.joints[jointName];
          if (joint) joint.ignoreLimits = true;
        });
        for (let finger = 1; finger <= 5; finger += 1) {
          const tipLink = robot.links[`link_${finger}_tip`];
          if (!tipLink) continue;
          tipLink.children.forEach((visual) => { visual.visible = false; });
          new STLLoader(manager).load(
            assetUrl(`${MODEL_ROOT}/meshes/dg5fs_${handSide}/link_${finger}_tip.STL`),
            (geometry) => {
              if (disposed) {
                geometry.dispose();
                return;
              }
              const visual = new THREE.Mesh(
                geometry,
                new THREE.MeshPhongMaterial({ color: 0xf1f3f2, shininess: 18 }),
              );
              visual.name = `default-tip-${finger}`;
              visual.position.x = 0.003;
              tipLink.add(visual);
              render();
            },
            undefined,
            (error) => failedAssets.push(errorText(error)),
          );
        }
        handFrame.add(robot);
        applyJointState(robot, latestJointState.current);
        updateDebugOverlay(
          overlay,
          latestDebug.current,
          latestForceScale.current,
          true,
          presentationModeRef.current,
          latestContacts.current?.debug ?? null,
          latestShowSurface.current,
          latestSurfaceFrame.current,
          latestContacts.current?.section ?? null,
        );
        render();
      },
      undefined,
      (error) => {
        if (!disposed) setViewer({ status: "error", detail: errorText(error) });
      },
    );

    return () => {
      disposed = true;
      renderer.setAnimationLoop(null);
      resizeObserver.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", onContextLost);
      disposeObject(scene);
      renderer.dispose();
      // React StrictMode and Vite HMR can mount this viewer repeatedly during
      // development. Explicitly return the WebGL context instead of waiting for
      // browser garbage collection so later mounts do not exhaust the limit.
      renderer.forceContextLoss();
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement);
      if (robotRef.current === robotForCleanup) robotRef.current = null;
      if (handFrameRef.current === handFrame) handFrameRef.current = null;
      if (overlayRef.current === overlay) overlayRef.current = null;
      if (sceneRef.current === scene) sceneRef.current = null;
      renderRef.current = () => undefined;
      resetViewRef.current = () => undefined;
    };
  }, [handSide]);

  const frameMatches = !debug || debug.header.frame_id === "link_base";
  const live = viewer.status === "ready" && mappedJointCount === EXPECTED_JOINTS.size;
  const continuousRotationActive = (
    (debug?.controller_phase?.startsWith("continuous_") === true
      || debug?.controller_phase?.startsWith("blind_") === true)
    && debug.controller_phase !== "continuous_error"
  );
  const fullscreenCommandsReady = (
    controlsReady
    && handSide === "right"
    && !debug?.teaching_mode
  );
  const continuousRotationAvailable = (
    fullscreenCommandsReady
    && (
      continuousRotationActive
      || (
        (debug?.pose_type === 5 || debug?.pose_type === 6)
        && (debug?.controller_state === "PRE_GRASP_POSE"
          || (debug?.controller_state === "GROPED_GRASP" && debug?.grasp_type === 5))
      )
    )
  );
  const toggleFullscreen = () => {
    if (document.fullscreenElement === panelRef.current) {
      void document.exitFullscreen();
    } else {
      void panelRef.current?.requestFullscreen();
    }
  };

  return (
    <section
      ref={panelRef}
      className={`panel scene-panel ${presentationMode ? "presentation-mode" : ""}`}
    >
      <div className="panel-head hand-scene-head">
        <div>
          <p className="section-kicker">CONTROL GEOMETRY</p>
          <h2>3D Viewer</h2>
          <p>Live URDF · world axes · R_hand_to_world × link_base calculated forces</p>
        </div>
        <div className="scene-tools">
          <span className={`world-frame-badge ${orientationFromTopic ? "ready" : "default"}`}>
            {orientationFromTopic ? "WORLD · TOPIC" : "WORLD · DEFAULT"}
          </span>
          <span className={`model-live-badge ${live ? "live" : viewer.status}`}>
            {viewer.status === "error"
              ? "MODEL ERROR"
              : viewer.status === "loading"
                ? "MODEL LOADING"
                : `${mappedJointCount}/${EXPECTED_JOINTS.size} JOINTS`}
          </span>
          <label className="scale-control">
            <span>Force scale</span>
            <input
              type="range"
              min="5"
              max="60"
              step="1"
              value={forceScale}
              onChange={(event) => setForceScale(Number(event.target.value))}
            />
            <strong>{forceScale} mm/N</strong>
          </label>
          <button className="view-reset-button" type="button" onClick={() => resetViewRef.current()}>
            Reset view
          </button>
        </div>
      </div>

      <div className="scene-wrap hand-scene-wrap">
        <div ref={mountRef} className="hand-canvas-mount" />

        <button
          className="scene-fullscreen-button"
          type="button"
          onClick={toggleFullscreen}
        >
          {presentationMode ? "EXIT FULL SCREEN" : "FULL SCREEN"}
        </button>

        <div className="scene-orientation-controls">
          <button
            type="button"
            disabled={!rotationControlsEnabled}
            onClick={() => onRotationMatrix([...DEMO_ROTATION_MATRIX])}
          >
            DEMO
          </button>
          <button
            type="button"
            disabled={!rotationControlsEnabled}
            onClick={() => onRotationMatrix([...IDENTITY_ROTATION_MATRIX])}
          >
            RESET
          </button>
          <button
            type="button"
            disabled={!rotationControlsEnabled}
            onClick={() => onRotationMatrix([...UPWARD_ROTATION_MATRIX])}
          >
            UPWARD
          </button>
          <button
            type="button"
            disabled={!rotationControlsEnabled}
            onClick={() => onRotationMatrix([...DOWNWARD_ROTATION_MATRIX])}
          >
            DOWNWARD
          </button>
          <button type="button" aria-pressed={showSurface} onClick={() => setShowSurface(value => !value)}
            title="Live circular-section fit over the observed 5F contact heights; not a full object reconstruction.">
            {showSurface ? "HIDE SURFACE" : "SHOW SURFACE"}
          </button>
          {[
            [0, "FRICTION", "FRICTION_ONLY"],
            [1, "GRAVITY", "GRAVITY_ONLY"],
            [2, "GRAVITY + FRICTION", "GRAVITY_FRICTION"],
          ].map(([mode, label, state]) => (
            <button
              key={mode}
              type="button"
              className={`compensation-button ${debug?.controller_state === state ? "active" : ""}`}
              disabled={!compensationControlsEnabled}
              onClick={() => onCompensationMode(Number(mode))}
            >
              {label}
            </button>
          ))}
        </div>

        {presentationMode && (
          <>
            <button type="button" className="fullscreen-direction-button"
              disabled={!fullscreenCommandsReady || !continuousRotationActive}
              onClick={onBlindDirectionToggle}>↔ SWITCH DIRECTION</button>

            <div className="fullscreen-command-bar">
              <button
                type="button"
                className={lastFullscreenCommand === "pre-grasp" ? "active" : ""}
                disabled={!fullscreenCommandsReady}
                title={debug?.pose_type === 6 ? "Pre-rotation 2" : "Pre-rotation"}
                onClick={() => {
                  if (onPose(debug?.pose_type === 6 ? 6 : 5)) setLastFullscreenCommand("pre-grasp");
                }}
              >
                PRE-GRASP
              </button>
              <button
                type="button"
                className={lastFullscreenCommand === "5f" ? "active" : ""}
                disabled={!fullscreenCommandsReady}
                onClick={() => {
                  if (onGrasp(5)) setLastFullscreenCommand("5f");
                }}
              >
                5F
              </button>
              <button
                type="button"
                className={lastFullscreenCommand === "rotation" ? "active" : ""}
                disabled={!continuousRotationAvailable}
                onClick={() => {
                  if (onContinuousRotation(!continuousRotationActive)) {
                    setLastFullscreenCommand("rotation");
                  }
                }}
              >
                {continuousRotationActive ? "STOP ROTATION" : "CONTINUOUS ROTATION"}
              </button>
            </div>
          </>
        )}

        {viewer.status !== "ready" && (
          <div className={`model-state-overlay ${viewer.status}`} role="status">
            <span className="model-state-spinner" />
            <strong>{viewer.status === "error" ? "3D Model Error" : "Loading 3D Model"}</strong>
            <small>{viewer.detail}</small>
          </div>
        )}

        <div className="scene-warning-stack">
          {viewer.status === "ready" && mappedJointCount < EXPECTED_JOINTS.size && (
            <div className="scene-data-warning">
              Waiting for JointState · {mappedJointCount}/{EXPECTED_JOINTS.size} joints mapped
            </div>
          )}

          {!frameMatches && (
            <div className="scene-data-warning frame-warning">
              Force overlay hidden · source frame {debug?.header.frame_id || "—"}
            </div>
          )}
        </div>

        {debug?.pose_type === 6 && <ContactSectionsPreview
          section={contacts?.section ?? null} contacts={contacts?.debug.fingertip_positions ?? null}
          handToWorldRotation={handToWorldRotation} debug={debug} />}
        {debug?.pose_type !== 6 && <>
          <SurfacePreview model={uvnFit?.model ?? null} frame={referenceFrame}
            reason={uvnFit?.reason ?? "Waiting for a valid 5F PCA plane"} />
          <TriangleHeightPanel key={handSide} debug={debug} live={live}
            canCapture={live && controlsReady && !debug?.teaching_mode} />
        </>}
        <div className="scene-help">Drag: rotate · Wheel: zoom · Right drag: pan</div>
      </div>

      <div className="scene-legend hand-scene-legend">
        {debug?.pose_type !== 6 && <span><i style={{ width: 13, height: 9, background: "#38bdf8", opacity: .7, border: "1px solid #0284c7" }} />
          Local surface fit · live 5F · observed height range
        </span>}
        <span><i className="legend-model" />URDF hand · JointState</span>
        <span><i className="legend-dot cg" />Geometric centroid</span>
        <span><i className="legend-diamond" />Virtual centroid</span>
        <span><i className="legend-line" />Calculated total force</span>
        <span className="world-axis-legend">
          <b className="axis-x">X</b><b className="axis-y">Y</b><b className="axis-z">Z</b>
          World axes
        </span>
        <span className="scene-frame-label">
          display world · source {debug?.header.frame_id || "link_base"} · orientation {orientationFromTopic ? "topic" : "default I"}
        </span>
      </div>
    </section>
  );
}
