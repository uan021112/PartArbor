import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { PCDLoader } from 'three/addons/loaders/PCDLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const canvas = document.getElementById('threeCanvas');
const overlayCanvas = document.getElementById('overlayCanvas');
const localFileInput = document.getElementById('localFileInput');
const modelIdInput = document.getElementById('modelIdInput');
const typeIdInput = document.getElementById('typeIdInput');
const uploadBtn = document.getElementById('uploadBtn');
const activateViewToolBtn = document.getElementById('activateViewToolBtn');
const activateBrushToolBtn = document.getElementById('activateBrushToolBtn');
const activateLassoToolBtn = document.getElementById('activateLassoToolBtn');
const worldRotateResetBtn = document.getElementById('worldRotateResetBtn');
const toggleOrientationGizmoBtn = document.getElementById('toggleOrientationGizmoBtn');
const cameraSpeedSlider = document.getElementById('cameraSpeedSlider');
const cameraSpeedValue = document.getElementById('cameraSpeedValue');
const brushRadiusInput = document.getElementById('brushRadius');
const brushRadiusValue = document.getElementById('brushRadiusValue');
const pointSizeSlider = document.getElementById('pointSizeSlider');
const pointSizeValue = document.getElementById('pointSizeValue');
const addModeInput = document.getElementById('addMode');
const removeModeInput = document.getElementById('removeMode');
const clearSelectionBtn = document.getElementById('clearSelectionBtn');
const importSelectionBtn = document.getElementById('importSelectionBtn');
const importSelectionInput = document.getElementById('importSelectionInput');
const exportSelectionBtn = document.getElementById('exportSelectionBtn');
const stashSelectionBtn = document.getElementById('stashSelectionBtn');
const createGroupBtn = document.getElementById('createGroupBtn');
const visualizeNodeBtn = document.getElementById('visualizeNodeBtn');
const explodeNodeBtn = document.getElementById('explodeNodeBtn');
const uploadTreeBtn = document.getElementById('uploadTreeBtn');
const uploadTreeInput = document.getElementById('uploadTreeInput');
const moveNodeUpBtn = document.getElementById('moveNodeUpBtn');
const moveNodeDownBtn = document.getElementById('moveNodeDownBtn');
const indentNodeBtn = document.getElementById('indentNodeBtn');
const outdentNodeBtn = document.getElementById('outdentNodeBtn');
const collapseAllGroupsBtn = document.getElementById('collapseAllGroupsBtn');
const expandAllGroupsBtn = document.getElementById('expandAllGroupsBtn');
const downloadTreeBtn = document.getElementById('downloadTreeBtn');
const stashTree = document.getElementById('stashTree');
const clearStashBtn = document.getElementById('clearStashBtn');
const statusText = document.getElementById('statusText');
const selectedCount = document.getElementById('selectedCount');
const brushCircle = document.getElementById('brushCircle');
const viewportOrientationWidget = document.getElementById('viewportOrientationWidget');
const panelResizer = document.getElementById('panelResizer');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f8fd);

const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 2000);
camera.position.set(0, 0, 3);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
const transformControls = new TransformControls(camera, canvas);
transformControls.setMode('rotate');
transformControls.setSpace('world');
transformControls.setSize(0.85);
transformControls.enabled = false;
transformControls.visible = false;
scene.add(transformControls);

const overlayCtx = overlayCanvas.getContext('2d');

scene.add(new THREE.AmbientLight(0xffffff, 0.75));
const dir = new THREE.DirectionalLight(0xffffff, 0.7);
dir.position.set(1, 1, 1);
scene.add(dir);

const worldAxesHelper = new THREE.AxesHelper(0.9);
const worldUpGrid = new THREE.GridHelper(8, 16, 0x8fa8c1, 0xcfdcea);
scene.add(worldAxesHelper);
scene.add(worldUpGrid);

function configureHelperMaterial(material, opacity = 1) {
  if (!material) return;
  if (Array.isArray(material)) {
    for (let i = 0; i < material.length; i += 1) configureHelperMaterial(material[i], opacity);
    return;
  }
  material.transparent = opacity < 1;
  material.opacity = opacity;
  material.depthTest = false;
  material.depthWrite = false;
}

configureHelperMaterial(worldAxesHelper.material, 1);
configureHelperMaterial(worldUpGrid.material, 0.55);
const worldUpAxis = new THREE.Vector3(0, 1, 0);
worldUpGrid.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), worldUpAxis.clone().normalize());

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
raycaster.params.Points.threshold = 0.03;

let currentObject = null;
let currentGeometry = null;
let isMeshObject = false;
let currentModelName = '';
let originalColors = null;
let selectionMask = null;
let selectedCountValue = 0;

let worldPositions = null;
let spatialHash = null;
let spatialCellSize = 1.0;
let spatialIndexReady = false;
let indexBuildId = 0;
let indexWorker = null;

let activeTool = 'view';
let isAnnotating = false;
let annotationPointerId = null;
let isCtrlHeld = false;
let isTransformDragging = false;
let orientationGizmoEnabled = true;
let isLookDragging = false;
let lookPointerId = null;
let lookLastX = 0;
let lookLastY = 0;

let brushRafScheduled = false;
let latestBrushPoint = null;

let lassoPoints = [];
let lassoPointerMoved = false;
let lassoShiftSegmentActive = false;
let cameraMoveSpeedScale = 1.0;
let pointSize = 0.01;
const cameraMoveKeys = {
  forward: false,
  backward: false,
  left: false,
  right: false,
  up: false,
  down: false,
};
let lastFrameTimeMs = performance.now();

const selectedColor = new THREE.Color(0xff5533);
const explosionPalette = [
  0xe4572e,
  0x17bebb,
  0xffc914,
  0x2e86de,
  0x76b041,
  0xb33951,
  0x6c5ce7,
  0xf39c12,
];
const tmpV3 = new THREE.Vector3();
const tmpV3b = new THREE.Vector3();
const tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const tmpForward = new THREE.Vector3();
const tmpBox = new THREE.Box3();

const undoStack = [];
const MAX_UNDO = 80;
const treeNodes = new Map();
const treeRootIds = [];
let treeNodeCounter = 1;
let selectedTreeNodeId = null;
let draggingTreeNodeId = null;
let subdivisionState = null;
let explosionView = null;
let isPanelResizing = false;
let panelResizeRaf = 0;

function setStatus(msg) {
  statusText.textContent = msg;
}

function getPanelWidthLimit() {
  const min = 260;
  const max = Math.max(min + 40, Math.floor(window.innerWidth * 0.7));
  return { min, max };
}

function setPanelWidth(px) {
  const { min, max } = getPanelWidthLimit();
  const width = Math.min(max, Math.max(min, Math.round(px)));
  document.documentElement.style.setProperty('--panel-width', `${width}px`);
  if (panelResizeRaf) cancelAnimationFrame(panelResizeRaf);
  panelResizeRaf = requestAnimationFrame(() => {
    panelResizeRaf = 0;
    onResize();
  });
}

function updateCameraSpeedUI() {
  const v = Number(cameraMoveSpeedScale);
  if (cameraSpeedValue) cameraSpeedValue.textContent = `${v.toFixed(1)}x`;
}

function swallowWidgetEvent(e) {
  if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
  e.stopPropagation();
  if (e.type === 'wheel' || e.type === 'contextmenu') e.preventDefault();
}

function isAddMode() {
  return addModeInput.checked && !removeModeInput.checked;
}

function updateSelectedCount() {
  selectedCount.textContent = `Selected: ${selectedCountValue}`;
}

function hashKey(ix, iy, iz) {
  return `${ix},${iy},${iz}`;
}

function updateControlsEnabled() {
  if (isAnnotating || isTransformDragging || isLookDragging) {
    controls.enabled = false;
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    controls.mouseButtons.MIDDLE = THREE.MOUSE.DOLLY;
    return;
  }

  if (activeTool === 'view') {
    // Move tool: left drag handled by custom look mode; right drag pans camera.
    controls.mouseButtons.LEFT = -1;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    controls.mouseButtons.MIDDLE = THREE.MOUSE.DOLLY;
    controls.enabled = true;
    return;
  }

  // OrbitControls has a built-in Ctrl modifier behavior that flips left/right
  // action priority. In annotate tools we swap bindings while Ctrl is held so
  // users still get left-rotate / right-pan as expected.
  if (isCtrlHeld && activeTool !== 'view') {
    controls.mouseButtons.LEFT = THREE.MOUSE.PAN;
    controls.mouseButtons.RIGHT = THREE.MOUSE.ROTATE;
  } else {
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
  }
  controls.mouseButtons.MIDDLE = THREE.MOUSE.DOLLY;
  controls.enabled = isCtrlHeld;
}

function updateOrientationGizmoState() {
  const hasObject = !!currentObject;
  const visible = orientationGizmoEnabled && hasObject && !explosionView;
  transformControls.enabled = visible;
  transformControls.visible = visible;
  worldUpGrid.visible = visible;
  if (visible) {
    if (transformControls.object !== currentObject) transformControls.attach(currentObject);
  } else if (transformControls.object) {
    transformControls.detach();
  }
  if (toggleOrientationGizmoBtn) {
    toggleOrientationGizmoBtn.textContent = orientationGizmoEnabled ? 'Hide gizmo' : 'Show gizmo';
    toggleOrientationGizmoBtn.classList.toggle('active', orientationGizmoEnabled);
  }
}

function updateToolUI() {
  activateViewToolBtn?.classList.toggle('active', activeTool === 'view');
  activateBrushToolBtn?.classList.toggle('active', activeTool === 'brush');
  activateLassoToolBtn?.classList.toggle('active', activeTool === 'lasso');
  explodeNodeBtn?.classList.toggle('active', !!explosionView);

  if (activeTool === 'brush') {
    brushCircle.classList.remove('hidden');
  } else {
    brushCircle.classList.add('hidden');
    brushCircle.style.display = 'none';
  }

  updateOrientationGizmoState();
  updateControlsEnabled();
}

function setActiveTool(tool) {
  activeTool = tool;
  updateToolUI();
  if (tool === 'view') setStatus('Navigation enabled.');
  else if (tool === 'brush') setStatus('Brush enabled.');
  else setStatus('Lasso enabled.');
}

function clearCurrentObject() {
  clearExplosionView(false);
  if (transformControls.object) transformControls.detach();
  if (currentObject) scene.remove(currentObject);
  currentObject = null;
  currentGeometry = null;
  isMeshObject = false;
  originalColors = null;
  selectionMask = null;
  selectedCountValue = 0;
  worldPositions = null;
  spatialHash = null;
  spatialIndexReady = false;
  currentModelName = '';
  undoStack.length = 0;
  updateSelectedCount();
}

function ensureVertexColor(geometry) {
  const pos = geometry.getAttribute('position');
  const count = pos.count;
  const colorAttr = geometry.getAttribute('color');

  if (!colorAttr || colorAttr.count !== count) {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) {
      arr[i * 3 + 0] = 0.78;
      arr[i * 3 + 1] = 0.85;
      arr[i * 3 + 2] = 0.95;
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(arr, 3));
  }

  originalColors = new Float32Array(geometry.getAttribute('color').array);
  selectionMask = new Uint8Array(count);
  selectedCountValue = 0;
}

function initIndexWorker() {
  if (indexWorker) return;
  indexWorker = new Worker('/static/spatial-index-worker.js');
  indexWorker.onerror = (e) => {
    spatialIndexReady = false;
    setStatus(`Selection index worker error: ${e?.message || 'unknown error'}`);
  };
  indexWorker.onmessage = (e) => {
    const { buildId, worldPositionsBuffer, cellSize, buckets, error } = e.data || {};
    if (error) {
      spatialIndexReady = false;
      setStatus(`Selection index failed: ${error}`);
      return;
    }
    if (buildId !== indexBuildId || !currentGeometry) return;

    worldPositions = new Float32Array(worldPositionsBuffer);
    spatialCellSize = cellSize;
    spatialHash = new Map(Object.entries(buckets || {}));
    spatialIndexReady = true;
    setStatus('Ready to select parts.');
  };
}

function buildSpatialIndexAsync() {
  if (!currentObject || !currentGeometry) return;
  const pos = currentGeometry.getAttribute('position');
  if (!pos) return;

  try {
    initIndexWorker();
    indexBuildId += 1;
    spatialIndexReady = false;
    worldPositions = null;
    spatialHash = null;
    setStatus('Preparing selection...');

    scene.updateMatrixWorld(true);
    const matrixWorld = Array.from(currentObject.matrixWorld.elements);
    const positionsCopy = Float32Array.from(pos.array);

    indexWorker.postMessage(
      {
        buildId: indexBuildId,
        positionsBuffer: positionsCopy.buffer,
        matrixWorld,
        targetCells: 80,
      },
      [positionsCopy.buffer],
    );
  } catch (err) {
    spatialIndexReady = false;
    setStatus(`Could not prepare selection: ${err?.message || err}`);
  }
}

function queryCandidateIndices(center, radius) {
  if (!spatialHash || !worldPositions) return [];
  const out = [];
  const r = Math.max(radius, spatialCellSize);
  const minX = Math.floor((center.x - r) / spatialCellSize);
  const maxX = Math.floor((center.x + r) / spatialCellSize);
  const minY = Math.floor((center.y - r) / spatialCellSize);
  const maxY = Math.floor((center.y + r) / spatialCellSize);
  const minZ = Math.floor((center.z - r) / spatialCellSize);
  const maxZ = Math.floor((center.z + r) / spatialCellSize);

  for (let ix = minX; ix <= maxX; ix += 1) {
    for (let iy = minY; iy <= maxY; iy += 1) {
      for (let iz = minZ; iz <= maxZ; iz += 1) {
        const bucket = spatialHash.get(hashKey(ix, iy, iz));
        if (bucket) {
          for (let k = 0; k < bucket.length; k += 1) out.push(bucket[k]);
        }
      }
    }
  }
  return out;
}

function makeObjectFromGeometry(geometry, type) {
  geometry.computeBoundingSphere();
  geometry.computeVertexNormals?.();
  ensureVertexColor(geometry);

  if (type === 'pointcloud') {
    return new THREE.Points(geometry, new THREE.PointsMaterial({ size: pointSize, vertexColors: true }));
  }

  return new THREE.Mesh(
    geometry,
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.85,
      metalness: 0.05,
      side: THREE.DoubleSide,
    }),
  );
}

function computeGeometryBoundsInfo(obj, geometry) {
  if (!geometry?.boundingBox) geometry?.computeBoundingBox?.();
  const hasGeometryBounds = !!geometry?.boundingBox;
  const box = hasGeometryBounds ? geometry.boundingBox.clone() : new THREE.Box3().setFromObject(obj);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  if (hasGeometryBounds) center.applyMatrix4(obj.matrixWorld);
  return { size, center };
}

function frameObject(obj, geometry = null) {
  scene.updateMatrixWorld(true);
  const { size, center } = computeGeometryBoundsInfo(obj, geometry);
  const maxSize = Math.max(size.x, size.y, size.z) || 1;
  const dist = maxSize * 1.8;
  camera.position.copy(center).add(new THREE.Vector3(dist, dist * 0.7, dist));
  camera.near = dist / 200;
  camera.far = dist * 200;
  camera.updateProjectionMatrix();

  controls.target.copy(center);
  controls.update();
}

function finalizeLoad(obj, geometry, label, isMesh) {
  clearCurrentObject();
  ensureVertexColor(geometry);
  currentObject = obj;
  currentGeometry = geometry;
  isMeshObject = isMesh;
  currentModelName = label || currentModelName;
  if (modelIdInput && !modelIdInput.value.trim()) modelIdInput.value = currentModelName || '';
  scene.add(obj);
  frameObject(obj, geometry);
  setStatus(`Loaded: ${label}`);
  // Let render/frame finish first so model is visible even if index build is slow.
  setTimeout(() => buildSpatialIndexAsync(), 0);
  updateSelectedCount();
}

function loadByExt(url, ext, nameForStatus = '') {
  const lower = ext.toLowerCase();

  if (lower === '.obj') {
    new OBJLoader().load(url, (group) => {
      let picked = null;
      group.traverse((c) => {
        if (c.isMesh && c.geometry && !picked) picked = c.geometry.clone();
      });
      if (!picked) return setStatus('No usable mesh found in the OBJ file.');
      finalizeLoad(makeObjectFromGeometry(picked, 'mesh'), picked, nameForStatus || 'OBJ', true);
    });
    return;
  }

  if (lower === '.stl') {
    new STLLoader().load(url, (geo) => {
      finalizeLoad(makeObjectFromGeometry(geo, 'mesh'), geo, nameForStatus || 'STL', true);
    });
    return;
  }

  if (lower === '.ply') {
    new PLYLoader().load(url, (geo) => {
      const isPoint = !geo.index;
      // PLYLoader unconditionally divides color values by 255,
      // which breaks float-type color properties (0-1 range).
      const colorAttr = geo.getAttribute('color');
      if (colorAttr) {
        const arr = colorAttr.array;
        let max = 0;
        for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
        if (max < 0.01) { // float colors were incorrectly divided by 255
          for (let i = 0; i < arr.length; i++) {
            const s = arr[i] <= 0.0031308
              ? arr[i] * 12.92
              : 1.055 * (arr[i] ** (1 / 2.4)) - 0.055;
            const srgb = s * 255;
            arr[i] = srgb <= 0.04045
              ? srgb / 12.92
              : ((srgb + 0.055) / 1.055) ** 2.4;
          }
          colorAttr.needsUpdate = true;
        }
      }
      finalizeLoad(makeObjectFromGeometry(geo, isPoint ? 'pointcloud' : 'mesh'), geo, nameForStatus || 'PLY', !isPoint);
    });
    return;
  }

  if (lower === '.pcd') {
    new PCDLoader().load(url, (points) => {
      const geo = points.geometry;
      points.material = new THREE.PointsMaterial({ size: pointSize, vertexColors: true });
      finalizeLoad(points, geo, nameForStatus || 'PCD', false);
    });
    return;
  }

  if (lower === '.glb' || lower === '.gltf') {
    new GLTFLoader().load(url, (gltf) => {
      let picked = null;
      let type = 'mesh';
      gltf.scene.traverse((c) => {
        if (!picked && c.isMesh) {
          picked = c.geometry.clone();
          type = 'mesh';
        }
        if (!picked && c.isPoints) {
          picked = c.geometry.clone();
          type = 'pointcloud';
        }
      });
      if (!picked) return setStatus('No usable geometry found in the glTF file.');
      finalizeLoad(makeObjectFromGeometry(picked, type), picked, nameForStatus || 'GLTF', type === 'mesh');
    });
    return;
  }

  setStatus(`Unsupported file extension: ${ext}`);
}

function setPointerNDC(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
}

function getCanvasRelativeXY(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  return { x: clientX - rect.left, y: clientY - rect.top };
}

function setVertexSelection(i, add, col, diffs) {
  if (!selectionMask || !originalColors) return false;
  if (i < 0 || i >= selectionMask.length) return false;
  if (subdivisionState && !subdivisionState.baseSet.has(i)) return false;

  const next = add ? 1 : 0;
  const prev = selectionMask[i];
  if (prev === next) return false;

  selectionMask[i] = next;
  selectedCountValue += next ? 1 : -1;
  diffs.push({ i, prev, next });

  if (next) col.setXYZ(i, selectedColor.r, selectedColor.g, selectedColor.b);
  else {
    col.setXYZ(
      i,
      originalColors[i * 3 + 0],
      originalColors[i * 3 + 1],
      originalColors[i * 3 + 2],
    );
  }
  return true;
}

function resetObjectOrientation() {
  if (!currentObject || !currentGeometry) {
    setStatus('Load a mesh or point cloud first.');
    return;
  }
  currentObject.rotation.set(0, 0, 0);
  currentObject.quaternion.identity();
  currentObject.updateMatrixWorld(true);
  buildSpatialIndexAsync();
  setStatus('Orientation reset.');
}

function hasCameraMoveIntent() {
  return (
    cameraMoveKeys.forward
    || cameraMoveKeys.backward
    || cameraMoveKeys.left
    || cameraMoveKeys.right
    || cameraMoveKeys.up
    || cameraMoveKeys.down
  );
}

function beginLookDrag(e) {
  // Gizmo is active: force left-drag to be handled by TransformControls.
  if (orientationGizmoEnabled && transformControls.visible) return false;
  if (activeTool !== 'view' || e.button !== 0 || isTransformDragging || e.ctrlKey || isCtrlHeld) return false;
  isLookDragging = true;
  lookPointerId = e.pointerId;
  lookLastX = e.clientX;
  lookLastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
  updateControlsEnabled();
  e.preventDefault();
  e.stopImmediatePropagation();
  e.stopPropagation();
  return true;
}

function updateLookDrag(e) {
  if (!isLookDragging || lookPointerId !== e.pointerId) return false;
  const dx = e.clientX - lookLastX;
  const dy = e.clientY - lookLastY;
  lookLastX = e.clientX;
  lookLastY = e.clientY;

  const sensitivity = 0.003;
  tmpEuler.setFromQuaternion(camera.quaternion, 'YXZ');
  tmpEuler.y -= dx * sensitivity;
  tmpEuler.x -= dy * sensitivity;
  const pitchLimit = Math.PI / 2 - 0.02;
  tmpEuler.x = Math.max(-pitchLimit, Math.min(pitchLimit, tmpEuler.x));
  camera.quaternion.setFromEuler(tmpEuler);

  const dist = Math.max(1e-3, camera.position.distanceTo(controls.target));
  camera.getWorldDirection(tmpForward);
  controls.target.copy(camera.position).addScaledVector(tmpForward, dist);
  controls.update();
  return true;
}

function endLookDrag(pointerId = null) {
  if (!isLookDragging) return;
  if (pointerId !== null && pointerId !== lookPointerId) return;
  if (lookPointerId !== null && canvas.hasPointerCapture(lookPointerId)) {
    canvas.releasePointerCapture(lookPointerId);
  }
  isLookDragging = false;
  lookPointerId = null;
  updateControlsEnabled();
}

function updateCameraByKeyboard(deltaSeconds) {
  if (!hasCameraMoveIntent()) return;
  const moveSpeed = Math.max(0.02, camera.position.distanceTo(controls.target) * 0.8) * cameraMoveSpeedScale;
  const step = moveSpeed * deltaSeconds;

  camera.getWorldDirection(tmpV3);
  const right = tmpV3b.crossVectors(tmpV3, camera.up).normalize();
  const move = new THREE.Vector3();

  if (cameraMoveKeys.forward) move.addScaledVector(tmpV3, step);
  if (cameraMoveKeys.backward) move.addScaledVector(tmpV3, -step);
  if (cameraMoveKeys.right) move.addScaledVector(right, step);
  if (cameraMoveKeys.left) move.addScaledVector(right, -step);
  if (cameraMoveKeys.up) move.addScaledVector(camera.up, step);
  if (cameraMoveKeys.down) move.addScaledVector(camera.up, -step);
  if (move.lengthSq() <= 1e-12) return;

  camera.position.add(move);
  controls.target.add(move);
}

function pushUndo(diffs) {
  if (!diffs || diffs.length === 0) return;
  undoStack.push(diffs);
  if (undoStack.length > MAX_UNDO) undoStack.shift();
}

function applyDiffs(diffs, reverse = false) {
  if (!currentGeometry || !selectionMask) return;
  const col = currentGeometry.getAttribute('color');
  for (let k = 0; k < diffs.length; k += 1) {
    const d = diffs[k];
    const val = reverse ? d.prev : d.next;
    const prevVal = selectionMask[d.i];
    if (prevVal === val) continue;
    selectionMask[d.i] = val;
    selectedCountValue += val ? 1 : -1;

    if (val) col.setXYZ(d.i, selectedColor.r, selectedColor.g, selectedColor.b);
    else {
      col.setXYZ(
        d.i,
        originalColors[d.i * 3 + 0],
        originalColors[d.i * 3 + 1],
        originalColors[d.i * 3 + 2],
      );
    }
  }
  col.needsUpdate = true;
  if (selectedCountValue < 0) selectedCountValue = 0;
  if (selectedCountValue > selectionMask.length) selectedCountValue = selectionMask.length;
  updateSelectedCount();
}

function undoLastAction() {
  if (undoStack.length === 0) {
    setStatus('No selection changes to undo.');
    return;
  }
  const diffs = undoStack.pop();
  applyDiffs(diffs, true);
  setStatus(`Undid changes to ${diffs.length} vertices.`);
}

function paintAt(clientX, clientY, add = true) {
  if (!currentObject || !currentGeometry || !selectionMask) {
    setStatus(`Brush selection failed: object=${!!currentObject}, geometry=${!!currentGeometry}, mask=${!!selectionMask}`);
    return;
  }
  const useSpatialIndex = spatialIndexReady && !!worldPositions;

  try {
    scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    setPointerNDC(clientX, clientY);
    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObject(currentObject, false);

    const pos = currentGeometry.getAttribute('position');
    const col = currentGeometry.getAttribute('color');
    if (!pos || !col) return;

    const radiusPx = Number(brushRadiusInput.value);
    const viewportH = Math.max(1, canvas.clientHeight);
    let changed = 0;
    const diffs = [];

    if (hits.length > 0) {
      const hit = hits[0];
      const hitPoint = hit.point;
      const depth = camera.position.distanceTo(hitPoint);
      const worldPerPixel =
        (2 * depth * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5))) / viewportH;
      const worldRadius = Math.max(1e-6, radiusPx * worldPerPixel);
      const worldRadius2 = worldRadius * worldRadius;

      if (useSpatialIndex) {
        const candidates = queryCandidateIndices(hitPoint, worldRadius * 1.2);
        for (let k = 0; k < candidates.length; k += 1) {
          const i = candidates[k];
          const dx = worldPositions[i * 3 + 0] - hitPoint.x;
          const dy = worldPositions[i * 3 + 1] - hitPoint.y;
          const dz = worldPositions[i * 3 + 2] - hitPoint.z;
          if (dx * dx + dy * dy + dz * dz <= worldRadius2) {
            if (setVertexSelection(i, add, col, diffs)) changed += 1;
          }
        }
      }

      if (changed === 0 && hit.face) {
        if (setVertexSelection(hit.face.a, add, col, diffs)) changed += 1;
        if (setVertexSelection(hit.face.b, add, col, diffs)) changed += 1;
        if (setVertexSelection(hit.face.c, add, col, diffs)) changed += 1;
      }
    } else {
      if (useSpatialIndex) {
        const depth = camera.position.distanceTo(controls.target);
        const center = raycaster.ray.at(depth, tmpV3b);
        const candidates = queryCandidateIndices(center, spatialCellSize * 2.5);

        let nearestIdx = -1;
        let nearestRayDist2 = Infinity;
        for (let k = 0; k < candidates.length; k += 1) {
          const i = candidates[k];
          tmpV3.set(worldPositions[i * 3 + 0], worldPositions[i * 3 + 1], worldPositions[i * 3 + 2]);
          const d2 = raycaster.ray.distanceSqToPoint(tmpV3);
          if (d2 < nearestRayDist2) {
            nearestRayDist2 = d2;
            nearestIdx = i;
          }
        }
        if (nearestIdx >= 0 && setVertexSelection(nearestIdx, add, col, diffs)) changed += 1;
      }
    }

    if (selectedCountValue < 0) selectedCountValue = 0;
    if (selectedCountValue > selectionMask.length) selectedCountValue = selectionMask.length;

    if (changed > 0) {
      col.needsUpdate = true;
      updateSelectedCount();
      pushUndo(diffs);
    }
  } catch (err) {
    setStatus(`Brush selection error: ${err?.message || err}`);
  }
}

function scheduleBrushPaint(clientX, clientY) {
  latestBrushPoint = { x: clientX, y: clientY };
  if (brushRafScheduled) return;
  brushRafScheduled = true;
  requestAnimationFrame(() => {
    brushRafScheduled = false;
    if (!isAnnotating || !latestBrushPoint || activeTool !== 'brush') return;
    paintAt(latestBrushPoint.x, latestBrushPoint.y, isAddMode());
  });
}

function clearOverlay() {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function drawLasso() {
  clearOverlay();
  if (lassoPoints.length < 2) return;
  overlayCtx.lineWidth = 2;
  overlayCtx.strokeStyle = '#0b84f3';
  overlayCtx.beginPath();
  overlayCtx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
  for (let i = 1; i < lassoPoints.length; i += 1) overlayCtx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
  overlayCtx.stroke();
}

function closeAndDrawLasso() {
  if (lassoPoints.length < 3) return;
  overlayCtx.beginPath();
  overlayCtx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
  for (let i = 1; i < lassoPoints.length; i += 1) overlayCtx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
  overlayCtx.closePath();
  overlayCtx.fillStyle = 'rgba(11, 132, 243, 0.14)';
  overlayCtx.strokeStyle = '#0b84f3';
  overlayCtx.lineWidth = 2;
  overlayCtx.fill();
  overlayCtx.stroke();
}

function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function applyLassoSelection(add = true) {
  if (!currentGeometry || !selectionMask || !originalColors || !worldPositions || lassoPoints.length < 3) {
    return;
  }

  const col = currentGeometry.getAttribute('color');
  const pos = currentGeometry.getAttribute('position');
  const diffs = [];
  let changed = 0;

  for (let i = 0; i < pos.count; i += 1) {
    tmpV3.set(worldPositions[i * 3 + 0], worldPositions[i * 3 + 1], worldPositions[i * 3 + 2]);
    tmpV3.project(camera);
    if (tmpV3.z < -1 || tmpV3.z > 1) continue;

    const x = ((tmpV3.x + 1) * 0.5) * overlayCanvas.width;
    const y = ((-tmpV3.y + 1) * 0.5) * overlayCanvas.height;

    if (pointInPolygon(x, y, lassoPoints)) {
      if (setVertexSelection(i, add, col, diffs)) changed += 1;
    }
  }

  if (changed > 0) {
    col.needsUpdate = true;
    updateSelectedCount();
    pushUndo(diffs);
    setStatus(`Lasso updated ${changed} vertices.`);
  } else {
    setStatus('No editable vertices inside the lasso.');
  }
}

function clearSelection() {
  if (!currentGeometry || !selectionMask || !originalColors) return;
  const col = currentGeometry.getAttribute('color');
  const diffs = [];

  for (let i = 0; i < selectionMask.length; i += 1) {
    if (selectionMask[i] !== 0) {
      diffs.push({ i, prev: 1, next: 0 });
      selectionMask[i] = 0;
    }
    col.setXYZ(
      i,
      originalColors[i * 3 + 0],
      originalColors[i * 3 + 1],
      originalColors[i * 3 + 2],
    );
  }

  if (diffs.length > 0) pushUndo(diffs);
  selectedCountValue = 0;
  col.needsUpdate = true;
  updateSelectedCount();
}

function clearSelectionWithConfirm() {
  if (!selectionMask || selectedCountValue === 0) {
    clearSelection();
    return;
  }
  const ok = window.confirm(`Clear all ${selectedCountValue} selected vertices?`);
  if (!ok) return;
  clearSelection();
  setStatus('Selection cleared.');
}

function extractSelectionIndicesFromPayload(data, preferPointCloud) {
  if (Array.isArray(data?.selected_vertex_indices)) return data.selected_vertex_indices;
  if (Array.isArray(data?.selected_indices)) return data.selected_indices;

  const masks = preferPointCloud
    ? parseMaybeStringObject(data?.point_masks, null)
    : parseMaybeStringObject(data?.vertex_masks, null);
  if (masks && typeof masks === 'object') {
    if (Array.isArray(masks['0'])) return masks['0'];
    const firstKey = Object.keys(masks).find((key) => Array.isArray(masks[key]));
    if (firstKey !== undefined) return masks[firstKey];
  }

  const fallbackMasks = preferPointCloud
    ? parseMaybeStringObject(data?.vertex_masks, null)
    : parseMaybeStringObject(data?.point_masks, null);
  if (fallbackMasks && typeof fallbackMasks === 'object') {
    if (Array.isArray(fallbackMasks['0'])) return fallbackMasks['0'];
    const firstKey = Object.keys(fallbackMasks).find((key) => Array.isArray(fallbackMasks[key]));
    if (firstKey !== undefined) return fallbackMasks[firstKey];
  }

  return null;
}

function importSelectionFromJson(data) {
  if (!currentGeometry || !selectionMask || !originalColors) {
    setStatus('Load geometry before importing indices.');
    return;
  }

  const col = currentGeometry.getAttribute('color');
  const diffs = [];
  const nextMask = new Uint8Array(selectionMask.length);

  if (isMeshObject) {
    const verts = extractSelectionIndicesFromPayload(data, false);
    if (!verts) {
      setStatus('Mesh import needs selected_vertex_indices, selected_indices or vertex_masks.');
      return;
    }
    for (let k = 0; k < verts.length; k += 1) {
      const i = Number(verts[k]);
      if (!Number.isInteger(i) || i < 0 || i >= nextMask.length) continue;
      nextMask[i] = 1;
    }
  } else {
    const verts = extractSelectionIndicesFromPayload(data, true);
    if (!verts) {
      setStatus('Point cloud import needs selected_vertex_indices, selected_indices or point_masks.');
      return;
    }
    for (let k = 0; k < verts.length; k += 1) {
      const i = Number(verts[k]);
      if (!Number.isInteger(i) || i < 0 || i >= nextMask.length) continue;
      nextMask[i] = 1;
    }
  }

  for (let i = 0; i < selectionMask.length; i += 1) {
    const prev = selectionMask[i];
    const next = nextMask[i];
    if (prev === next) continue;
    diffs.push({ i, prev, next });
    selectionMask[i] = next;
    if (next) {
      col.setXYZ(i, selectedColor.r, selectedColor.g, selectedColor.b);
    } else {
      col.setXYZ(
        i,
        originalColors[i * 3 + 0],
        originalColors[i * 3 + 1],
        originalColors[i * 3 + 2],
      );
    }
  }

  if (diffs.length > 0) pushUndo(diffs);
  selectedCountValue = 0;
  for (let i = 0; i < selectionMask.length; i += 1) {
    if (selectionMask[i]) selectedCountValue += 1;
  }
  col.needsUpdate = true;
  updateSelectedCount();
  setStatus(`Imported selection: ${diffs.length} vertices updated.`);
}

function collectSelectedFaceIndices() {
  if (!currentGeometry || !selectionMask) return [];
  const out = [];
  const indexAttr = currentGeometry.getIndex();

  if (indexAttr) {
    const idx = indexAttr.array;
    const triCount = Math.floor(idx.length / 3);
    for (let f = 0; f < triCount; f += 1) {
      const a = idx[f * 3 + 0];
      const b = idx[f * 3 + 1];
      const c = idx[f * 3 + 2];
      if (selectionMask[a] && selectionMask[b] && selectionMask[c]) out.push(f);
    }
  } else {
    const pos = currentGeometry.getAttribute('position');
    const triCount = Math.floor(pos.count / 3);
    for (let f = 0; f < triCount; f += 1) {
      const a = f * 3 + 0;
      const b = f * 3 + 1;
      const c = f * 3 + 2;
      if (selectionMask[a] && selectionMask[b] && selectionMask[c]) out.push(f);
    }
  }

  return out;
}

function collectSelectedVertexIndices() {
  if (!selectionMask) return [];
  const out = [];
  for (let i = 0; i < selectionMask.length; i += 1) {
    if (selectionMask[i]) out.push(i);
  }
  return out;
}

function createTreeNode({
  name,
  nodeType,
  contentType = null,
  data = null,
  parentId = null,
  insertBeforeId = null,
}) {
  const id = `node_${treeNodeCounter}`;
  treeNodeCounter += 1;
  const node = {
    id,
    name,
    nodeType, // 'leaf' | 'group'
    collapsed: false,
    contentType, // 'mesh' | 'pointcloud' | null
    data, // only for leaf
    parentId,
    children: [],
    createdAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
  };
  treeNodes.set(id, node);

  let inserted = false;
  if (insertBeforeId) {
    const refNode = getTreeNode(insertBeforeId);
    const refParentId = refNode ? refNode.parentId || null : null;
    if (refNode && refParentId === (parentId || null)) {
      if (parentId) {
        const p = treeNodes.get(parentId);
        if (p) {
          const idx = p.children.indexOf(insertBeforeId);
          if (idx >= 0) {
            p.children.splice(idx, 0, id);
            inserted = true;
          }
        }
      } else {
        const idx = treeRootIds.indexOf(insertBeforeId);
        if (idx >= 0) {
          treeRootIds.splice(idx, 0, id);
          inserted = true;
        }
      }
    }
  }

  if (inserted) return node;

  if (parentId) {
    const p = treeNodes.get(parentId);
    if (p) p.children.push(id);
    else treeRootIds.unshift(id);
  } else {
    treeRootIds.unshift(id);
  }
  return node;
}

function getTreeNode(id) {
  return id ? treeNodes.get(id) || null : null;
}

function setGroupCollapsed(nodeId, collapsed) {
  const node = getTreeNode(nodeId);
  if (!node || node.nodeType !== 'group') return;
  node.collapsed = !!collapsed;
}

function toggleGroupCollapsed(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node || node.nodeType !== 'group') return;
  setGroupCollapsed(nodeId, !node.collapsed);
}

function setAllGroupsCollapsed(collapsed) {
  let changed = 0;
  treeNodes.forEach((node) => {
    if (node.nodeType !== 'group') return;
    const next = !!collapsed;
    if (!!node.collapsed === next) return;
    node.collapsed = next;
    changed += 1;
  });
  renderTree();
  setStatus(changed > 0 ? (collapsed ? `Collapsed ${changed} groups.` : `Expanded ${changed} groups.`) : 'No groups to update.');
}

function removeFromParentArray(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return;
  if (node.parentId) {
    const p = getTreeNode(node.parentId);
    if (!p) return;
    p.children = p.children.filter((x) => x !== nodeId);
  } else {
    const idx = treeRootIds.indexOf(nodeId);
    if (idx >= 0) treeRootIds.splice(idx, 1);
  }
}

function isDescendantNode(candidateId, ancestorId) {
  if (!candidateId || !ancestorId) return false;
  const n = getTreeNode(candidateId);
  if (!n) return false;
  let cur = n.parentId;
  while (cur) {
    if (cur === ancestorId) return true;
    cur = getTreeNode(cur)?.parentId || null;
  }
  return false;
}

function gatherNodeStats(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return { leafCount: 0, groupCount: 0 };
  if (node.nodeType === 'leaf') return { leafCount: 1, groupCount: 0 };
  let leafCount = 0;
  let groupCount = 1;
  for (let i = 0; i < node.children.length; i += 1) {
    const s = gatherNodeStats(node.children[i]);
    leafCount += s.leafCount;
    groupCount += s.groupCount;
  }
  return { leafCount, groupCount };
}

function deleteNodeRecursive(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return;
  for (let i = 0; i < node.children.length; i += 1) {
    deleteNodeRecursive(node.children[i]);
  }
  treeNodes.delete(nodeId);
}

function deleteTreeNodeWithConfirm(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return;
  if (explosionView?.nodeId && (explosionView.nodeId === nodeId || isDescendantNode(explosionView.nodeId, nodeId))) {
    clearExplosionView(false);
  }
  if (subdivisionState?.nodeId === nodeId) {
    restoreSubdivisionViewportState(subdivisionState);
    subdivisionState = null;
  }
  const s = gatherNodeStats(nodeId);
  const ok = window.confirm(
    `Delete "${node.name}" and its ${s.groupCount} groups and ${s.leafCount} leaves?`,
  );
  if (!ok) return;
  removeFromParentArray(nodeId);
  deleteNodeRecursive(nodeId);
  if (selectedTreeNodeId && !treeNodes.has(selectedTreeNodeId)) selectedTreeNodeId = null;
  renderTree();
  setStatus(`Deleted node: ${node.name}`);
}

function clearStash() {
  if (treeNodes.size === 0) return;
  const ok = window.confirm(`Clear the hierarchy with ${treeNodes.size} nodes?`);
  if (!ok) return;
  clearExplosionView(false);
  if (subdivisionState) restoreSubdivisionViewportState(subdivisionState);
  subdivisionState = null;
  treeNodes.clear();
  treeRootIds.length = 0;
  selectedTreeNodeId = null;
  renderTree();
  setStatus('Hierarchy cleared.');
}

function appendJsonStringChunks(value, parts) {
  parts.push('"');
  const chunkSize = 32768;
  const text = String(value);
  for (let start = 0; start < text.length; start += chunkSize) {
    const chunk = text.slice(start, start + chunkSize).replace(/[\\"\u0000-\u001f]/g, (ch) => {
      if (ch === '\\') return '\\\\';
      if (ch === '"') return '\\"';
      if (ch === '\n') return '\\n';
      if (ch === '\r') return '\\r';
      if (ch === '\t') return '\\t';
      if (ch === '\f') return '\\f';
      if (ch === '\b') return '\\b';
      return `\\u${ch.charCodeAt(0).toString(16).padStart(4, '0')}`;
    });
    parts.push(chunk);
  }
  parts.push('"');
}

function appendJsonValueChunks(value, parts) {
  if (value === null || value === undefined) {
    parts.push('null');
    return;
  }
  if (typeof value === 'string') {
    appendJsonStringChunks(value, parts);
    return;
  }
  if (typeof value === 'number') {
    parts.push(Number.isFinite(value) ? String(value) : 'null');
    return;
  }
  if (typeof value === 'boolean') {
    parts.push(value ? 'true' : 'false');
    return;
  }
  if (Array.isArray(value)) {
    parts.push('[');
    for (let i = 0; i < value.length; i += 1) {
      if (i > 0) parts.push(',');
      appendJsonValueChunks(value[i], parts);
    }
    parts.push(']');
    return;
  }
  if (typeof value === 'object') {
    parts.push('{');
    const keys = Object.keys(value);
    for (let i = 0; i < keys.length; i += 1) {
      if (i > 0) parts.push(',');
      appendJsonStringChunks(keys[i], parts);
      parts.push(':');
      appendJsonValueChunks(value[keys[i]], parts);
    }
    parts.push('}');
    return;
  }
  parts.push('null');
}

function buildJsonBlob(data) {
  try {
    return new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  } catch (err) {
    if (!(err instanceof RangeError)) throw err;
    const parts = [];
    appendJsonValueChunks(data, parts);
    return new Blob(parts, { type: 'application/json' });
  }
}

function downloadJson(data, filename) {
  const blob = buildJsonBlob(data);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function stringifyPythonLiteral(value) {
  if (value === null || value === undefined) return 'None';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'None';
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  if (typeof value === 'string') {
    const escaped = value
      .replace(/\\/g, '\\\\')
      .replace(/'/g, "\\'")
      .replace(/\n/g, '\\n')
      .replace(/\r/g, '\\r')
      .replace(/\t/g, '\\t');
    return `'${escaped}'`;
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stringifyPythonLiteral(item)).join(', ')}]`;
  }
  if (typeof value === 'object') {
    const entries = Object.keys(value).map(
      (k) => `${stringifyPythonLiteral(String(k))}: ${stringifyPythonLiteral(value[k])}`,
    );
    return `{${entries.join(', ')}}`;
  }
  return 'None';
}

function pythonLiteralToJsonString(input) {
  let out = '';
  let i = 0;
  let inSingle = false;
  let escaped = false;
  while (i < input.length) {
    const ch = input[i];
    if (inSingle) {
      if (escaped) {
        if (ch === "'") out += "'";
        else if (ch === '\\') out += '\\\\';
        else if (ch === '"') out += '\\"';
        else if (ch === 'n') out += '\\n';
        else if (ch === 'r') out += '\\r';
        else if (ch === 't') out += '\\t';
        else out += ch;
        escaped = false;
        i += 1;
        continue;
      }
      if (ch === '\\') {
        escaped = true;
        i += 1;
        continue;
      }
      if (ch === "'") {
        inSingle = false;
        out += '"';
        i += 1;
        continue;
      }
      if (ch === '"') out += '\\"';
      else out += ch;
      i += 1;
      continue;
    }

    if (ch === "'") {
      inSingle = true;
      out += '"';
      i += 1;
      continue;
    }

    if (input.startsWith('True', i) && !/[A-Za-z0-9_]/.test(input[i - 1] || '') && !/[A-Za-z0-9_]/.test(input[i + 4] || '')) {
      out += 'true';
      i += 4;
      continue;
    }
    if (input.startsWith('False', i) && !/[A-Za-z0-9_]/.test(input[i - 1] || '') && !/[A-Za-z0-9_]/.test(input[i + 5] || '')) {
      out += 'false';
      i += 5;
      continue;
    }
    if (input.startsWith('None', i) && !/[A-Za-z0-9_]/.test(input[i - 1] || '') && !/[A-Za-z0-9_]/.test(input[i + 4] || '')) {
      out += 'null';
      i += 4;
      continue;
    }

    out += ch;
    i += 1;
  }
  return out;
}

function buildMeshFaceNumFromGeometry() {
  if (!currentGeometry) return { '0': 0 };
  const indexAttr = currentGeometry.getIndex();
  let triCount = 0;
  if (indexAttr) triCount = Math.floor(indexAttr.array.length / 3);
  else triCount = Math.floor(currentGeometry.getAttribute('position').count / 3);
  return { '0': triCount };
}

function buildPointXYZFromGeometry() {
  const pos = currentGeometry?.getAttribute('position');
  if (!pos) return [];
  const xyz = [];
  for (let i = 0; i < pos.count; i += 1) {
    xyz.push([pos.getX(i), pos.getY(i), pos.getZ(i)]);
  }
  return xyz;
}

function buildHierarchyNodeForExport(nodeId, state) {
  const node = getTreeNode(nodeId);
  if (!node) return null;
  const base = {
    name: node.name,
    nodeId: state.nextNodeId++,
    refNodeId: 0,
  };
  if (node.nodeType === 'leaf') {
    const maskId = state.nextMaskId++;
    state.leafToMaskId.set(node.id, maskId);
    return { ...base, maskId };
  }
  const children = [];
  for (let i = 0; i < node.children.length; i += 1) {
    const child = buildHierarchyNodeForExport(node.children[i], state);
    if (child) children.push(child);
  }
  return { ...base, children };
}

function buildPartNeXtExportSample() {
  const modelId = modelIdInput?.value.trim() || currentModelName || 'unknown_model';
  const typeId = typeIdInput?.value.trim() || '000-000';
  const roots = treeRootIds.map((id) => getTreeNode(id)).filter(Boolean);

  let hierarchyRoots = [];
  if (roots.length === 0) {
    hierarchyRoots = [{ name: 'Object', nodeId: 0, refNodeId: 0, children: [] }];
  } else if (roots.length === 1) {
    const state = { nextNodeId: 0, nextMaskId: 0, leafToMaskId: new Map() };
    const root = buildHierarchyNodeForExport(roots[0].id, state);
    hierarchyRoots = root ? [root] : [];
    return finalizePartNeXtSample(modelId, typeId, hierarchyRoots, state.leafToMaskId);
  } else {
    const state = { nextNodeId: 1, nextMaskId: 0, leafToMaskId: new Map() };
    const children = [];
    for (let i = 0; i < roots.length; i += 1) {
      const c = buildHierarchyNodeForExport(roots[i].id, state);
      if (c) children.push(c);
    }
    hierarchyRoots = [{ name: 'Object', nodeId: 0, refNodeId: 0, children }];
    return finalizePartNeXtSample(modelId, typeId, hierarchyRoots, state.leafToMaskId);
  }

  return finalizePartNeXtSample(modelId, typeId, hierarchyRoots, new Map());
}

function finalizePartNeXtSample(modelId, typeId, hierarchyRoots, leafToMaskId) {
  if (isMeshObject) {
    const vertexCount = currentGeometry?.getAttribute('position')?.count || 0;
    const vertexMasks = {};
    for (const [leafId, maskId] of leafToMaskId.entries()) {
      const leaf = getTreeNode(leafId);
      const ids = Array.isArray(leaf?.data?.selected_vertex_indices) ? leaf.data.selected_vertex_indices : [];
      vertexMasks[String(maskId)] = Array.from(
        new Set(ids.map(Number).filter((v) => Number.isFinite(v) && v >= 0 && v < vertexCount)),
      ).sort((a, b) => a - b);
    }
    return {
      model_id: modelId,
      type_id: typeId,
      geometry_type: 'mesh',
      vertex_count: vertexCount,
      vertex_masks: stringifyPythonLiteral(vertexMasks),
      hierarchyList: stringifyPythonLiteral(hierarchyRoots),
    };
  }

  const pointCount = currentGeometry?.getAttribute('position')?.count || 0;
  const pointMasks = {};
  for (const [leafId, maskId] of leafToMaskId.entries()) {
    const leaf = getTreeNode(leafId);
    const ids = Array.isArray(leaf?.data?.selected_vertex_indices) ? leaf.data.selected_vertex_indices : [];
    pointMasks[String(maskId)] = Array.from(new Set(ids.map(Number).filter((v) => Number.isFinite(v) && v >= 0 && v < pointCount))).sort((a, b) => a - b);
  }
  return {
    model_id: modelId,
    type_id: typeId,
    geometry_type: 'pointcloud',
    point_count: pointCount,
    points: stringifyPythonLiteral({ xyz: [] }),
    point_masks: stringifyPythonLiteral(pointMasks),
    hierarchyList: stringifyPythonLiteral(hierarchyRoots),
  };
}

function buildPartNeXtExportFromCurrentSelection() {
  const modelId = modelIdInput?.value.trim() || currentModelName || 'unknown_model';
  const typeId = typeIdInput?.value.trim() || '000-000';
  const hierarchyRoots = [
    {
      name: 'Object',
      nodeId: 0,
      refNodeId: 0,
      children: [{ name: 'Leaf', nodeId: 1, refNodeId: 0, maskId: 0 }],
    },
  ];

  if (isMeshObject) {
    const ids = collectSelectedVertexIndices();
    const vertexCount = currentGeometry?.getAttribute('position')?.count || 0;
    return {
      model_id: modelId,
      type_id: typeId,
      geometry_type: 'mesh',
      vertex_count: vertexCount,
      vertex_masks: stringifyPythonLiteral({ '0': ids }),
      hierarchyList: stringifyPythonLiteral(hierarchyRoots),
    };
  }

  const ids = collectSelectedVertexIndices();
  const xyz = buildPointXYZFromGeometry();
  return {
    model_id: modelId,
    type_id: typeId,
    geometry_type: 'pointcloud',
    point_count: xyz.length,
    points: stringifyPythonLiteral({ xyz }),
    point_masks: stringifyPythonLiteral({ '0': ids }),
    hierarchyList: stringifyPythonLiteral(hierarchyRoots),
  };
}

function downloadFullTree() {
  const payload = buildPartNeXtExportSample();
  const modelId = payload.model_id || 'annotation';
  downloadJson(payload, `${modelId}.partnext.json`);
  setStatus(`Exported PartNeXt annotation (${treeNodes.size} nodes).`);
}

function createGroupNode({ parentId = null, insertBeforeId = null } = {}) {
  const name = `group_${String(treeNodeCounter).padStart(3, '0')}`;
  const node = createTreeNode({ name, nodeType: 'group', parentId, insertBeforeId });
  selectedTreeNodeId = node.id;
  renderTree();
  setStatus(`Created group: ${name}`);
}

function parseMaybeStringObject(v, fallback) {
  if (v && typeof v === 'object') return v;
  if (typeof v !== 'string') return fallback;
  try {
    return JSON.parse(v);
  } catch {
    try {
      const normalized = pythonLiteralToJsonString(v);
      return JSON.parse(normalized);
    } catch {
      return fallback;
    }
  }
}

function importHierarchyNodeRecursive(srcNode, parentId, vertexMasksObj, pointMasksObj, pointcloudMode) {
  if (!srcNode || typeof srcNode !== 'object') return null;
  const hasChildren = Array.isArray(srcNode.children) && srcNode.children.length > 0;
  const rawName = typeof srcNode.name === 'string' && srcNode.name.trim() ? srcNode.name.trim() : 'Node';

  if (!hasChildren && Number.isInteger(srcNode.maskId)) {
    const maskKey = String(srcNode.maskId);
    let data;
    let contentType;
    if (pointcloudMode) {
      const ids = Array.isArray(pointMasksObj?.[maskKey]) ? pointMasksObj[maskKey] : [];
      data = { selected_vertex_indices: ids.map(Number).filter(Number.isFinite) };
      contentType = 'pointcloud';
    } else {
      const directVerts = Array.isArray(vertexMasksObj?.[maskKey]) ? vertexMasksObj[maskKey] : [];
      data = { selected_vertex_indices: directVerts.map(Number).filter(Number.isFinite) };
      contentType = 'mesh';
    }
    return createTreeNode({
      name: rawName,
      nodeType: 'leaf',
      contentType,
      data,
      parentId,
    });
  }

  const group = createTreeNode({
    name: rawName,
    nodeType: 'group',
    parentId,
  });

  if (hasChildren) {
    for (let i = 0; i < srcNode.children.length; i += 1) {
      importHierarchyNodeRecursive(
        srcNode.children[i],
        group.id,
        vertexMasksObj,
        pointMasksObj,
        pointcloudMode,
      );
    }
  }
  return group;
}

function importTreeFromPartNeXtPayload(payload) {
  if (!payload || typeof payload !== 'object') {
    setStatus('Hierarchy import failed: expected a JSON object.');
    return;
  }

  const hierarchy = parseMaybeStringObject(payload.hierarchyList, null);
  if (!Array.isArray(hierarchy)) {
    setStatus('Hierarchy import failed: missing or invalid hierarchyList.');
    return;
  }

  const vertexMasksObj = parseMaybeStringObject(payload.vertex_masks, {});
  const pointMasksObj = parseMaybeStringObject(payload.point_masks, {});
  const pointcloudMode = payload.geometry_type === 'pointcloud' || Object.keys(pointMasksObj).length > 0;

  if (treeNodes.size > 0) {
    const ok = window.confirm('Importing will replace the current hierarchy. Continue?');
    if (!ok) return;
  }

  treeNodes.clear();
  treeRootIds.length = 0;
  selectedTreeNodeId = null;
  treeNodeCounter = 1;

  for (let i = 0; i < hierarchy.length; i += 1) {
    importHierarchyNodeRecursive(
      hierarchy[i],
      null,
      vertexMasksObj,
      pointMasksObj,
      pointcloudMode,
    );
  }

  if (typeof payload.model_id === 'string' && modelIdInput) modelIdInput.value = payload.model_id;
  if (typeof payload.type_id === 'string' && typeIdInput) typeIdInput.value = payload.type_id;

  renderTree();
  setStatus(`Imported hierarchy: ${treeNodes.size} nodes.`);
}

function stashCurrentSelection() {
  if (!selectionMask) {
    setStatus('Load geometry to begin annotating.');
    return;
  }

  let data;
  let count = 0;
  let contentType = 'pointcloud';

  if (isMeshObject) {
    const ids = collectSelectedVertexIndices();
    data = { selected_vertex_indices: ids };
    count = ids.length;
    contentType = 'mesh';
  } else {
    const ids = collectSelectedVertexIndices();
    data = { selected_vertex_indices: ids };
    count = ids.length;
    contentType = 'pointcloud';
  }

  if (count === 0) {
    setStatus('Select some vertices before saving a leaf.');
    return;
  }

  let parentId = null;
  const currentNode = getTreeNode(selectedTreeNodeId);
  if (currentNode?.nodeType === 'group') parentId = currentNode.id;
  else if (currentNode?.parentId) parentId = currentNode.parentId;

  const name = `part_${String(treeNodeCounter).padStart(3, '0')}`;
  const node = createTreeNode({
    name,
    nodeType: 'leaf',
    contentType,
    data,
    parentId,
  });
  selectedTreeNodeId = node.id;
  renderTree();
  setStatus(`Saved leaf: ${name} (${count} vertices).`);
}

function sanitizeIndexArray(ids, maxCount) {
  return Array.from(
    new Set(
      (Array.isArray(ids) ? ids : [])
        .map(Number)
        .filter((v) => Number.isInteger(v) && v >= 0 && v < maxCount),
    ),
  ).sort((a, b) => a - b);
}

function toIndexTypedArray(indices, vertexCount) {
  const maxIdx = Math.max(0, vertexCount - 1);
  if (maxIdx > 65535) return Uint32Array.from(indices);
  return Uint16Array.from(indices);
}

function buildSubsetRenderIndices(baseSet) {
  if (!currentGeometry) return [];
  if (currentObject?.isPoints) {
    return Array.from(baseSet).sort((a, b) => a - b);
  }

  const indexAttr = currentGeometry.getIndex();
  const out = [];
  if (indexAttr) {
    const idx = indexAttr.array;
    const triCount = Math.floor(idx.length / 3);
    for (let t = 0; t < triCount; t += 1) {
      const a = idx[t * 3 + 0];
      const b = idx[t * 3 + 1];
      const c = idx[t * 3 + 2];
      if (baseSet.has(a) && baseSet.has(b) && baseSet.has(c)) {
        out.push(a, b, c);
      }
    }
  } else {
    const pos = currentGeometry.getAttribute('position');
    const triCount = Math.floor(pos.count / 3);
    for (let t = 0; t < triCount; t += 1) {
      const a = t * 3 + 0;
      const b = t * 3 + 1;
      const c = t * 3 + 2;
      if (baseSet.has(a) && baseSet.has(b) && baseSet.has(c)) {
        out.push(a, b, c);
      }
    }
  }
  return out;
}

function restoreSubdivisionViewportState(state) {
  if (!currentGeometry) return;
  const prevIndexArray = state?.prevIndexArray || null;
  if (!prevIndexArray) {
    currentGeometry.setIndex(null);
    return;
  }
  currentGeometry.setIndex(new THREE.BufferAttribute(prevIndexArray.slice(0), 1));
}

function beginLeafSubdivision(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node || node.nodeType !== 'leaf') {
    setStatus('Choose a leaf to subdivide.');
    return;
  }
  if (!currentGeometry || !selectionMask || !originalColors) {
    setStatus('Load geometry before subdividing.');
    return;
  }
  if (subdivisionState) {
    setStatus('Finish or cancel the current subdivision first.');
    return;
  }
  clearExplosionView(false);

  const maxCount = selectionMask.length;
  const baseIds = sanitizeIndexArray(node.data?.selected_vertex_indices, maxCount);
  if (baseIds.length < 2) {
    setStatus('Not enough vertices to subdivide this leaf.');
    return;
  }

  const baseSet = new Set(baseIds);
  const col = currentGeometry.getAttribute('color');
  const prevSelectionMask = Uint8Array.from(selectionMask);
  const prevColorArray = Float32Array.from(col.array);
  const prevSelectedCount = selectedCountValue;
  const prevIndexAttr = currentGeometry.getIndex();
  const prevIndexArray = prevIndexAttr ? prevIndexAttr.array.slice(0) : null;

  const subsetIndices = buildSubsetRenderIndices(baseSet);
  if (subsetIndices.length === 0) {
    setStatus('This leaf has no visible geometry to subdivide.');
    return;
  }
  currentGeometry.setIndex(new THREE.BufferAttribute(toIndexTypedArray(subsetIndices, maxCount), 1));

  for (let i = 0; i < selectionMask.length; i += 1) {
    // In subdivision mode, keep visible region in original color and start with empty selection.
    selectionMask[i] = 0;
    col.setXYZ(
      i,
      originalColors[i * 3 + 0],
      originalColors[i * 3 + 1],
      originalColors[i * 3 + 2],
    );
  }
  col.needsUpdate = true;
  selectedCountValue = 0;
  updateSelectedCount();

  subdivisionState = {
    nodeId: node.id,
    originalName: node.name,
    contentType: node.contentType || (isMeshObject ? 'mesh' : 'pointcloud'),
    baseIds,
    baseSet,
    prevSelectionMask,
    prevColorArray,
    prevSelectedCount,
    prevIndexArray,
  };
  selectedTreeNodeId = node.id;
  renderTree();
  setStatus(`Subdividing ${node.name}: select a portion, then click Finish subdivision.`);
}

function cancelLeafSubdivision() {
  if (!subdivisionState) return;
  const state = subdivisionState;
  const col = currentGeometry?.getAttribute('color');
  subdivisionState = null;
  restoreSubdivisionViewportState(state);
  if (selectionMask && state.prevSelectionMask && state.prevSelectionMask.length === selectionMask.length) {
    selectionMask.set(state.prevSelectionMask);
  }
  if (col && state.prevColorArray && state.prevColorArray.length === col.array.length) {
    col.array.set(state.prevColorArray);
    col.needsUpdate = true;
  }
  selectedCountValue = Number.isFinite(state.prevSelectedCount) ? state.prevSelectedCount : 0;
  updateSelectedCount();
  renderTree();
  setStatus('Subdivision cancelled.');
}

function finishLeafSubdivision() {
  if (!subdivisionState) {
    setStatus('No subdivision in progress.');
    return;
  }
  if (!selectionMask) {
    setStatus('Select vertices before finishing subdivision.');
    return;
  }

  const state = subdivisionState;
  const node = getTreeNode(state.nodeId);
  if (!node || node.nodeType !== 'leaf') {
    subdivisionState = null;
    setStatus('The target leaf changed. Start subdivision again.');
    return;
  }

  const picked = [];
  const rest = [];
  for (let i = 0; i < state.baseIds.length; i += 1) {
    const idx = state.baseIds[i];
    if (selectionMask[idx]) picked.push(idx);
    else rest.push(idx);
  }
  if (picked.length === 0 || rest.length === 0) {
    setStatus('Select a proper subset so both new parts contain vertices.');
    return;
  }

  const oldName = node.name;
  node.nodeType = 'group';
  node.contentType = null;
  node.data = null;
  node.children = [];

  const childA = createTreeNode({
    name: `${oldName}_A`,
    nodeType: 'leaf',
    contentType: state.contentType,
    data: { selected_vertex_indices: picked },
    parentId: node.id,
  });
  const childB = createTreeNode({
    name: `${oldName}_B`,
    nodeType: 'leaf',
    contentType: state.contentType,
    data: { selected_vertex_indices: rest },
    parentId: node.id,
  });

  subdivisionState = null;
  restoreSubdivisionViewportState(state);
  selectedTreeNodeId = childA.id;
  importSelectionFromJson({ selected_vertex_indices: picked });
  renderTree();
  setStatus(`Subdivision complete: ${oldName} -> ${childA.name}(${picked.length}) + ${childB.name}(${rest.length})`);
}

function gatherLeafSelections(nodeId, out) {
  const node = getTreeNode(nodeId);
  if (!node) return;

  if (node.nodeType === 'leaf') {
    if (node.contentType === 'mesh' && Array.isArray(node.data?.selected_vertex_indices)) {
      out.meshType = true;
      const arr = node.data.selected_vertex_indices;
      for (let i = 0; i < arr.length; i += 1) out.vertexSet.add(Number(arr[i]));
    } else if (
      node.contentType === 'pointcloud'
      && Array.isArray(node.data?.selected_vertex_indices)
    ) {
      out.pointType = true;
      const arr = node.data.selected_vertex_indices;
      for (let i = 0; i < arr.length; i += 1) out.vertexSet.add(Number(arr[i]));
    }
    return;
  }

  for (let i = 0; i < node.children.length; i += 1) {
    gatherLeafSelections(node.children[i], out);
  }
}

function collectDescendantLeafNodeIds(nodeId, out) {
  const node = getTreeNode(nodeId);
  if (!node) return;
  if (node.nodeType === 'leaf') {
    out.push(node.id);
    return;
  }
  for (let i = 0; i < node.children.length; i += 1) {
    collectDescendantLeafNodeIds(node.children[i], out);
  }
}

function buildMergedLeafPayload(leafIds) {
  if (!Array.isArray(leafIds) || leafIds.length === 0) return null;
  let contentType = null;
  const merged = [];
  for (let i = 0; i < leafIds.length; i += 1) {
    const leaf = getTreeNode(leafIds[i]);
    if (!leaf || leaf.nodeType !== 'leaf') continue;
    const t = leaf.contentType || null;
    if (!contentType) contentType = t;
    if (contentType !== t) {
      setStatus('Cannot merge leaves of different geometry types.');
      return null;
    }
    const ids = Array.isArray(leaf.data?.selected_vertex_indices) ? leaf.data.selected_vertex_indices : [];
    for (let k = 0; k < ids.length; k += 1) merged.push(Number(ids[k]));
  }
  if (!contentType) {
    setStatus('No valid leaf data to merge.');
    return null;
  }
  const maxCount = currentGeometry?.getAttribute('position')?.count;
  const cleanIds = Number.isInteger(maxCount) && maxCount > 0
    ? sanitizeIndexArray(merged, maxCount)
    : Array.from(new Set(merged.filter((v) => Number.isInteger(v) && v >= 0))).sort((a, b) => a - b);
  if (cleanIds.length === 0) {
    setStatus('The merged leaf would be empty.');
    return null;
  }
  return { contentType, selected_vertex_indices: cleanIds };
}

function mergeSiblingLeaves(leafNodeId) {
  const leaf = getTreeNode(leafNodeId);
  if (!leaf || leaf.nodeType !== 'leaf') {
    setStatus('Choose a leaf to merge with its siblings.');
    return;
  }
  const parentId = leaf.parentId || null;
  const siblings = parentId
    ? (getTreeNode(parentId)?.children || [])
    : treeRootIds;
  const siblingLeafIds = siblings.filter((id) => getTreeNode(id)?.nodeType === 'leaf');
  if (siblingLeafIds.length < 2) {
    setStatus('At least two sibling leaves are needed to merge.');
    return;
  }

  if (subdivisionState && siblingLeafIds.includes(subdivisionState.nodeId)) {
    cancelLeafSubdivision();
  }

  const mergedPayload = buildMergedLeafPayload(siblingLeafIds);
  if (!mergedPayload) return;

  if (parentId) {
    const parent = getTreeNode(parentId);
    if (parent) parent.children = parent.children.filter((id) => !siblingLeafIds.includes(id));
  } else {
    for (let i = treeRootIds.length - 1; i >= 0; i -= 1) {
      if (siblingLeafIds.includes(treeRootIds[i])) treeRootIds.splice(i, 1);
    }
  }
  for (let i = 0; i < siblingLeafIds.length; i += 1) {
    treeNodes.delete(siblingLeafIds[i]);
  }

  const mergedNode = createTreeNode({
    name: `merged_${String(treeNodeCounter).padStart(3, '0')}`,
    nodeType: 'leaf',
    contentType: mergedPayload.contentType,
    data: { selected_vertex_indices: mergedPayload.selected_vertex_indices },
    parentId,
  });
  selectedTreeNodeId = mergedNode.id;
  renderTree();
  setStatus(`Merged sibling leaves: ${siblingLeafIds.length} -> 1`);
}

function mergeLeavesUnderGroup(groupNodeId) {
  const group = getTreeNode(groupNodeId);
  if (!group || group.nodeType !== 'group') {
    setStatus('Choose a group to merge its leaves.');
    return;
  }

  const leafIds = [];
  collectDescendantLeafNodeIds(groupNodeId, leafIds);
  if (leafIds.length < 2) {
    setStatus('This group needs at least two leaves to merge.');
    return;
  }

  if (subdivisionState && leafIds.includes(subdivisionState.nodeId)) {
    cancelLeafSubdivision();
  }

  const mergedPayload = buildMergedLeafPayload(leafIds);
  if (!mergedPayload) return;

  const childrenCopy = [...group.children];
  for (let i = 0; i < childrenCopy.length; i += 1) {
    deleteNodeRecursive(childrenCopy[i]);
  }
  group.children = [];

  const mergedNode = createTreeNode({
    name: `${group.name}_merged`,
    nodeType: 'leaf',
    contentType: mergedPayload.contentType,
    data: { selected_vertex_indices: mergedPayload.selected_vertex_indices },
    parentId: group.id,
  });
  selectedTreeNodeId = mergedNode.id;
  renderTree();
  setStatus(`Merged group leaves: ${leafIds.length} -> 1`);
}

function collectExplosionLeaves(nodeId, out) {
  const node = getTreeNode(nodeId);
  if (!node) return;
  if (node.nodeType === 'leaf') {
    out.push(node);
    return;
  }
  for (let i = 0; i < node.children.length; i += 1) {
    collectExplosionLeaves(node.children[i], out);
  }
}

function clearExplosionView(showStatus = true) {
  if (!explosionView) return;

  const { group, originalVisible, originalNodeId } = explosionView;
  scene.remove(group);
  group.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  });

  if (currentObject) currentObject.visible = originalVisible;
  explosionView = null;
  updateOrientationGizmoState();
  updateToolUI();
  renderTree();

  if (showStatus) {
    const nodeName = getTreeNode(originalNodeId)?.name || 'Node';
    setStatus(`Closed exploded view: ${nodeName}`);
  }
}

function makeExplosionMaterial(color, isPointCloud) {
  if (isPointCloud) {
    return new THREE.PointsMaterial({
      color,
      size: 0.018,
      sizeAttenuation: true,
      opacity: 0.95,
      transparent: true,
    });
  }
  return new THREE.MeshStandardMaterial({
    color,
    roughness: 0.78,
    metalness: 0.04,
    side: THREE.DoubleSide,
  });
}

function buildExplosionPointGeometry(baseGeometry, vertexIds) {
  const pos = baseGeometry.getAttribute('position');
  if (!pos) return null;
  const positions = new Float32Array(vertexIds.length * 3);
  for (let i = 0; i < vertexIds.length; i += 1) {
    const v = vertexIds[i];
    positions[i * 3 + 0] = pos.getX(v);
    positions[i * 3 + 1] = pos.getY(v);
    positions[i * 3 + 2] = pos.getZ(v);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

function buildExplosionMeshGeometry(baseGeometry, vertexIds) {
  const pos = baseGeometry.getAttribute('position');
  if (!pos) return null;

  const selected = new Set(vertexIds);
  const remap = new Map();
  const positions = [];
  const indices = [];

  function pushVertex(oldIndex) {
    let next = remap.get(oldIndex);
    if (next !== undefined) return next;
    next = remap.size;
    remap.set(oldIndex, next);
    positions.push(pos.getX(oldIndex), pos.getY(oldIndex), pos.getZ(oldIndex));
    return next;
  }

  const indexAttr = baseGeometry.getIndex();
  if (indexAttr) {
    const src = indexAttr.array;
    const triCount = Math.floor(src.length / 3);
    for (let t = 0; t < triCount; t += 1) {
      const a = src[t * 3 + 0];
      const b = src[t * 3 + 1];
      const c = src[t * 3 + 2];
      if (!selected.has(a) || !selected.has(b) || !selected.has(c)) continue;
      indices.push(pushVertex(a), pushVertex(b), pushVertex(c));
    }
  } else {
    const triCount = Math.floor(pos.count / 3);
    for (let t = 0; t < triCount; t += 1) {
      const a = t * 3 + 0;
      const b = t * 3 + 1;
      const c = t * 3 + 2;
      if (!selected.has(a) || !selected.has(b) || !selected.has(c)) continue;
      indices.push(pushVertex(a), pushVertex(b), pushVertex(c));
    }
  }

  if (indices.length === 0) return buildExplosionPointGeometry(baseGeometry, vertexIds);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
  geometry.setIndex(new THREE.BufferAttribute(toIndexTypedArray(indices, remap.size), 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

function showExplosionTreeNode(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) {
    setStatus('Select a hierarchy node first.');
    return;
  }
  if (!currentObject || !currentGeometry || !selectionMask) {
    setStatus('Load a mesh or point cloud first.');
    return;
  }

  if (explosionView?.nodeId === nodeId) {
    clearExplosionView();
    return;
  }
  clearExplosionView(false);

  const leaves = [];
  collectExplosionLeaves(nodeId, leaves);
  const maxCount = selectionMask.length;
  const validLeaves = [];
  let meshType = false;
  let pointType = false;

  for (let i = 0; i < leaves.length; i += 1) {
    const leaf = leaves[i];
    const ids = sanitizeIndexArray(leaf.data?.selected_vertex_indices, maxCount);
    if (ids.length === 0) continue;
    if (leaf.contentType === 'mesh') meshType = true;
    else if (leaf.contentType === 'pointcloud') pointType = true;
    validLeaves.push({ leaf, ids });
  }

  if (validLeaves.length === 0) {
    setStatus('This node has no leaves for an exploded view.');
    return;
  }
  if (meshType && pointType) {
    setStatus('Mixed mesh and point cloud leaves cannot be exploded together.');
    return;
  }
  if (meshType && !isMeshObject) {
    setStatus('Cannot explode mesh leaves on a point cloud.');
    return;
  }
  if (pointType && isMeshObject) {
    setStatus('Cannot explode point cloud leaves on a mesh.');
    return;
  }

  currentGeometry.computeBoundingBox();
  const wholeBox = currentGeometry.boundingBox?.clone() || new THREE.Box3().setFromObject(currentObject);
  const wholeCenter = new THREE.Vector3();
  const wholeSize = new THREE.Vector3();
  wholeBox.getCenter(wholeCenter);
  wholeBox.getSize(wholeSize);
  const scale = Math.max(wholeSize.x, wholeSize.y, wholeSize.z, 1);
  const group = new THREE.Group();
  group.name = `explosion_${node.id}`;
  group.matrix.copy(currentObject.matrix);
  group.matrixAutoUpdate = false;

  let partCount = 0;
  for (let i = 0; i < validLeaves.length; i += 1) {
    const { leaf, ids } = validLeaves[i];
    const geometry = isMeshObject
      ? buildExplosionMeshGeometry(currentGeometry, ids)
      : buildExplosionPointGeometry(currentGeometry, ids);
    if (!geometry) continue;

    tmpBox.setFromBufferAttribute(geometry.getAttribute('position'));
    const partCenter = new THREE.Vector3();
    tmpBox.getCenter(partCenter);
    const direction = partCenter.clone().sub(wholeCenter);
    if (direction.lengthSq() < 1e-8) {
      const angle = (Math.PI * 2 * i) / Math.max(1, validLeaves.length);
      direction.set(Math.cos(angle), 0.35, Math.sin(angle));
    }
    direction.normalize();

    const color = explosionPalette[i % explosionPalette.length];
    const material = makeExplosionMaterial(color, !isMeshObject);
    const part = isMeshObject
      ? new THREE.Mesh(geometry, material)
      : new THREE.Points(geometry, material);
    part.name = leaf.name;
    part.position.copy(direction.multiplyScalar(scale * 0.22));
    group.add(part);
    partCount += 1;
  }

  if (partCount === 0) {
    setStatus('No complete faces or points for an exploded view.');
    return;
  }

  scene.add(group);
  explosionView = {
    nodeId,
    originalNodeId: nodeId,
    group,
    originalVisible: currentObject.visible,
  };
  currentObject.visible = false;
  selectedTreeNodeId = nodeId;
  frameObject(group);
  updateOrientationGizmoState();
  updateToolUI();
  renderTree();
  setStatus(`Exploded view: ${node.name} (${partCount} parts).`);
}

function visualizeTreeNode(nodeId) {
  clearExplosionView(false);
  const node = getTreeNode(nodeId);
  if (!node) {
    setStatus('Select a hierarchy node first.');
    return;
  }
  if (!selectionMask || !currentGeometry) {
    setStatus('Load a mesh or point cloud first.');
    return;
  }

  const out = {
    vertexSet: new Set(),
    meshType: false,
    pointType: false,
  };
  gatherLeafSelections(nodeId, out);

  if (out.meshType && out.pointType) {
    setStatus('Mixed mesh and point cloud leaves cannot be visualized together.');
    return;
  }

  if (out.meshType) {
    if (!isMeshObject) {
      setStatus('Cannot visualize mesh leaves on a point cloud.');
      return;
    }
    importSelectionFromJson({ selected_vertex_indices: Array.from(out.vertexSet).filter(Number.isFinite) });
    setStatus(`Visualizing: ${node.name}`);
    return;
  }

  if (out.pointType) {
    if (isMeshObject) {
      setStatus('Cannot visualize point cloud leaves on a mesh.');
      return;
    }
    importSelectionFromJson({
      selected_vertex_indices: Array.from(out.vertexSet).filter(Number.isFinite),
    });
    setStatus(`Visualizing: ${node.name}`);
    return;
  }

  setStatus('This node has no leaf geometry to visualize.');
}

function tryMoveTreeNode(sourceId, targetId) {
  if (!sourceId || !targetId || sourceId === targetId) return;
  const source = getTreeNode(sourceId);
  const target = getTreeNode(targetId);
  if (!source || !target) return;
  if (target.nodeType !== 'group') {
    setStatus('Drop nodes into a group.');
    return;
  }
  if (isDescendantNode(targetId, sourceId)) {
    setStatus('A node cannot become a child of its own descendant.');
    return;
  }
  if (source.parentId === targetId) return;

  removeFromParentArray(sourceId);
  source.parentId = targetId;
  target.children.push(sourceId);
  renderTree();
  setStatus(`Hierarchy updated: ${source.name} -> ${target.name}`);
}

function getSiblingContainer(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return null;
  if (node.parentId) {
    const parent = getTreeNode(node.parentId);
    if (!parent) return null;
    return { arr: parent.children, parent };
  }
  return { arr: treeRootIds, parent: null };
}

function moveSelectedNodeUp() {
  const node = getTreeNode(selectedTreeNodeId);
  if (!node) {
    setStatus('Select a node to move.');
    return;
  }
  const c = getSiblingContainer(node.id);
  if (!c) return;
  const idx = c.arr.indexOf(node.id);
  if (idx <= 0) return;
  [c.arr[idx - 1], c.arr[idx]] = [c.arr[idx], c.arr[idx - 1]];
  renderTree();
}

function moveSelectedNodeDown() {
  const node = getTreeNode(selectedTreeNodeId);
  if (!node) {
    setStatus('Select a node to move.');
    return;
  }
  const c = getSiblingContainer(node.id);
  if (!c) return;
  const idx = c.arr.indexOf(node.id);
  if (idx < 0 || idx >= c.arr.length - 1) return;
  [c.arr[idx + 1], c.arr[idx]] = [c.arr[idx], c.arr[idx + 1]];
  renderTree();
}

function indentSelectedNode() {
  const node = getTreeNode(selectedTreeNodeId);
  if (!node) {
    setStatus('Select a node to move.');
    return;
  }
  const c = getSiblingContainer(node.id);
  if (!c) return;
  const idx = c.arr.indexOf(node.id);
  if (idx <= 0) {
    setStatus('No previous sibling to use as a parent.');
    return;
  }
  const prev = getTreeNode(c.arr[idx - 1]);
  if (!prev || prev.nodeType !== 'group') {
    setStatus('The previous sibling must be a group.');
    return;
  }
  c.arr.splice(idx, 1);
  node.parentId = prev.id;
  prev.children.push(node.id);
  renderTree();
}

function outdentSelectedNode() {
  const node = getTreeNode(selectedTreeNodeId);
  if (!node) {
    setStatus('Select a node to move.');
    return;
  }
  if (!node.parentId) {
    setStatus('The node is already at the root level.');
    return;
  }
  const parent = getTreeNode(node.parentId);
  if (!parent) return;
  const parentContainer = getSiblingContainer(parent.id);
  if (!parentContainer) return;
  const idxInParent = parent.children.indexOf(node.id);
  const parentIdxInUpper = parentContainer.arr.indexOf(parent.id);
  if (idxInParent < 0 || parentIdxInUpper < 0) return;

  parent.children.splice(idxInParent, 1);
  node.parentId = parent.parentId || null;
  parentContainer.arr.splice(parentIdxInUpper + 1, 0, node.id);
  renderTree();
}

function renderTreeNodeRecursive(nodeId) {
  const node = getTreeNode(nodeId);
  if (!node) return null;

  const wrap = document.createElement('div');
  wrap.className = 'tree-node';
  if (node.id === selectedTreeNodeId) wrap.classList.add('selected');
  wrap.draggable = true;
  wrap.dataset.nodeId = node.id;

  wrap.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedTreeNodeId = node.id;
    renderTree();
  });

  wrap.addEventListener('dragstart', (e) => {
    draggingTreeNodeId = node.id;
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', node.id);
  });
  wrap.addEventListener('dragover', (e) => {
    e.preventDefault();
    if (node.nodeType === 'group') {
      e.dataTransfer.dropEffect = 'move';
      wrap.classList.add('tree-drop-target');
    } else {
      e.dataTransfer.dropEffect = 'none';
    }
  });
  wrap.addEventListener('dragleave', () => {
    wrap.classList.remove('tree-drop-target');
  });
  wrap.addEventListener('drop', (e) => {
    e.preventDefault();
    wrap.classList.remove('tree-drop-target');
    const sourceId = e.dataTransfer.getData('text/plain') || draggingTreeNodeId;
    tryMoveTreeNode(sourceId, node.id);
    draggingTreeNodeId = null;
  });
  wrap.addEventListener('dragend', () => {
    draggingTreeNodeId = null;
    wrap.classList.remove('tree-drop-target');
  });

  const row = document.createElement('div');
  row.className = 'tree-row';

  if (node.nodeType === 'group') {
    const collapseToggleBtn = document.createElement('button');
    collapseToggleBtn.type = 'button';
    collapseToggleBtn.className = 'tree-collapse-toggle';
    collapseToggleBtn.textContent = node.collapsed ? '▸' : '▾';
    collapseToggleBtn.title = node.collapsed ? 'Expand children' : 'Collapse children';
    collapseToggleBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleGroupCollapsed(node.id);
      renderTree();
    });
    row.appendChild(collapseToggleBtn);
  }

  const name = document.createElement('span');
  name.className = 'tree-name';
  name.textContent = node.name;
  name.contentEditable = 'true';
  name.spellcheck = false;
  name.addEventListener('click', (e) => e.stopPropagation());
  name.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      name.blur();
    }
  });
  name.addEventListener('blur', () => {
    const next = name.textContent.trim();
    if (!next) {
      name.textContent = node.name;
      return;
    }
    if (next !== node.name) {
      node.name = next;
      setStatus(`Renamed node: ${next}`);
      renderTree();
    }
  });

  row.appendChild(name);
  wrap.appendChild(row);

  const meta = document.createElement('div');
  meta.className = 'tree-meta';
  if (node.nodeType === 'leaf') {
    const c = node.data?.selected_vertex_indices?.length || 0;
    meta.textContent = `Leaf | Vertices: ${c} | ${node.createdAt}`;
  } else {
    meta.textContent = `Group | Children: ${node.children.length} | ${node.createdAt}`;
  }
  wrap.appendChild(meta);

  const actions = document.createElement('div');
  actions.className = 'tree-actions';

  const showBtn = document.createElement('button');
  showBtn.type = 'button';
  showBtn.textContent = 'Visualize';
  showBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedTreeNodeId = node.id;
    visualizeTreeNode(node.id);
    renderTree();
  });

  const explodeBtn = document.createElement('button');
  explodeBtn.type = 'button';
  explodeBtn.textContent = explosionView?.nodeId === node.id ? 'Close exploded view' : 'Exploded view';
  explodeBtn.className = explosionView?.nodeId === node.id ? 'active' : '';
  explodeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedTreeNodeId = node.id;
    showExplosionTreeNode(node.id);
  });

  const delBtn = document.createElement('button');
  delBtn.type = 'button';
  delBtn.textContent = 'Delete node';
  delBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    deleteTreeNodeWithConfirm(node.id);
  });

  actions.appendChild(showBtn);
  actions.appendChild(explodeBtn);
  if (node.nodeType === 'leaf') {
    if (subdivisionState?.nodeId === node.id) {
      const finishBtn = document.createElement('button');
      finishBtn.type = 'button';
      finishBtn.textContent = 'Finish subdivision';
      finishBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        finishLeafSubdivision();
      });

      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.textContent = 'Cancel subdivision';
      cancelBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        cancelLeafSubdivision();
      });
      actions.appendChild(finishBtn);
      actions.appendChild(cancelBtn);
    } else {
      const subdivideBtn = document.createElement('button');
      subdivideBtn.type = 'button';
      subdivideBtn.textContent = 'Subdivide';
      subdivideBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        selectedTreeNodeId = node.id;
        beginLeafSubdivision(node.id);
      });
      actions.appendChild(subdivideBtn);
    }
    const mergeSiblingBtn = document.createElement('button');
    mergeSiblingBtn.type = 'button';
    mergeSiblingBtn.textContent = 'Merge siblings';
    mergeSiblingBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      selectedTreeNodeId = node.id;
      mergeSiblingLeaves(node.id);
    });
    actions.appendChild(mergeSiblingBtn);
  }
  if (node.nodeType === 'group') {
    const mergeLeavesBtn = document.createElement('button');
    mergeLeavesBtn.type = 'button';
    mergeLeavesBtn.textContent = 'Merge leaves';
    mergeLeavesBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      selectedTreeNodeId = node.id;
      mergeLeavesUnderGroup(node.id);
    });
    actions.appendChild(mergeLeavesBtn);

    const addGroupBtn = document.createElement('button');
    addGroupBtn.type = 'button';
    addGroupBtn.textContent = 'Add subgroup';
    addGroupBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      createGroupNode({ parentId: node.id });
    });
    actions.appendChild(addGroupBtn);
  }
  actions.appendChild(delBtn);
  wrap.appendChild(actions);

  if (node.children.length > 0 && !node.collapsed) {
    const childWrap = document.createElement('div');
    childWrap.className = 'tree-children';
    for (let i = 0; i < node.children.length; i += 1) {
      const c = renderTreeNodeRecursive(node.children[i]);
      if (c) childWrap.appendChild(c);
    }
    wrap.appendChild(childWrap);
  }

  return wrap;
}

function renderTree() {
  if (!stashTree) return;
  stashTree.innerHTML = '';

  if (treeRootIds.length === 0) {
    stashTree.innerHTML = '<p class="stash-empty">No parts yet.</p>';
    return;
  }

  for (let i = 0; i < treeRootIds.length; i += 1) {
    const n = renderTreeNodeRecursive(treeRootIds[i]);
    if (n) stashTree.appendChild(n);
  }
}

function exportSelection() {
  if (!selectionMask) {
    setStatus('Load geometry to begin annotating.');
    return;
  }
  const count = collectSelectedVertexIndices().length;
  const data = buildPartNeXtExportFromCurrentSelection();
  const modelId = data.model_id || 'annotation';
  downloadJson(data, `${modelId}.selection.partnext.json`);
  setStatus(`Exported selection: ${count} vertices.`);
}

function onResize() {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  overlayCanvas.width = w;
  overlayCanvas.height = h;
  clearOverlay();
}

function shouldStartAnnotation(e) {
  if (e.button !== 0) return false;
  if (activeTool === 'view') return false;
  if (e.ctrlKey || isCtrlHeld) return false;
  return true;
}

function beginAnnotation(e) {
  if (!shouldStartAnnotation(e)) return false;

  e.preventDefault();
  e.stopImmediatePropagation();
  e.stopPropagation();
  canvas.setPointerCapture(e.pointerId);

  isAnnotating = true;
  annotationPointerId = e.pointerId;
  updateControlsEnabled();

  if (activeTool === 'brush') {
    paintAt(e.clientX, e.clientY, isAddMode());
  } else if (activeTool === 'lasso') {
    lassoPoints = [];
    lassoPointerMoved = false;
    lassoShiftSegmentActive = false;
    lassoPoints.push(getCanvasRelativeXY(e.clientX, e.clientY));
    drawLasso();
  }

  return true;
}

function endAnnotation() {
  if (!isAnnotating) return;

  if (activeTool === 'lasso') {
    if (lassoPoints.length >= 3 && lassoPointerMoved) {
      closeAndDrawLasso();
      applyLassoSelection(isAddMode());
    }
    lassoPoints = [];
    lassoShiftSegmentActive = false;
    clearOverlay();
  }

  isAnnotating = false;
  annotationPointerId = null;
  updateControlsEnabled();
}

localFileInput.addEventListener('change', () => {
  const file = localFileInput.files?.[0];
  if (!file) return;
  const ext = `.${file.name.split('.').pop()?.toLowerCase() || ''}`;
  const localURL = URL.createObjectURL(file);
  setStatus(`Loading local file: ${file.name}`);
  loadByExt(localURL, ext, file.name);
});

uploadBtn.addEventListener('click', async () => {
  const file = localFileInput.files?.[0];
  if (!file) {
    setStatus('Choose a file first.');
    return;
  }

  const form = new FormData();
  form.append('file', file);
  setStatus(`Uploading: ${file.name}`);

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) {
      setStatus(`Upload failed: ${data.error || 'unknown error'}`);
      return;
    }
    setStatus(`Upload complete, loading: ${data.filename}`);
    loadByExt(data.url, data.ext, data.filename);
  } catch (err) {
    setStatus(`Upload error: ${err}`);
  }
});

activateViewToolBtn?.addEventListener('click', () => setActiveTool('view'));
activateBrushToolBtn?.addEventListener('click', () => setActiveTool('brush'));
activateLassoToolBtn?.addEventListener('click', () => setActiveTool('lasso'));
worldRotateResetBtn?.addEventListener('click', resetObjectOrientation);
toggleOrientationGizmoBtn?.addEventListener('click', () => {
  orientationGizmoEnabled = !orientationGizmoEnabled;
  updateOrientationGizmoState();
  setStatus(orientationGizmoEnabled ? 'Orientation gizmo enabled.' : 'Orientation gizmo disabled.');
});
cameraSpeedSlider?.addEventListener('input', () => {
  const next = Number(cameraSpeedSlider.value);
  if (!Number.isFinite(next)) return;
  cameraMoveSpeedScale = Math.min(4.0, Math.max(0.2, next));
  updateCameraSpeedUI();
});
cameraSpeedSlider?.dispatchEvent(new Event('input'));
viewportOrientationWidget?.addEventListener('pointerdown', swallowWidgetEvent, true);
viewportOrientationWidget?.addEventListener('pointerup', swallowWidgetEvent, true);
viewportOrientationWidget?.addEventListener('pointermove', swallowWidgetEvent, true);
viewportOrientationWidget?.addEventListener('wheel', swallowWidgetEvent, { capture: true, passive: false });
viewportOrientationWidget?.addEventListener('contextmenu', swallowWidgetEvent, true);

brushRadiusInput.addEventListener('input', () => {
  brushRadiusValue.textContent = brushRadiusInput.value;
  const d = Number(brushRadiusInput.value) * 2;
  brushCircle.style.width = `${d}px`;
  brushCircle.style.height = `${d}px`;
});
brushRadiusInput.dispatchEvent(new Event('input'));

pointSizeSlider.addEventListener('input', () => {
  pointSize = parseFloat(pointSizeSlider.value);
  pointSizeValue.textContent = pointSize.toFixed(3);
  if (currentObject && currentObject.isPoints) {
    if (Array.isArray(currentObject.material)) {
      currentObject.material.forEach((m) => { m.size = pointSize; });
    } else {
      currentObject.material.size = pointSize;
    }
    currentObject.material.needsUpdate = true;
  }
});
pointSizeSlider.dispatchEvent(new Event('input'));

clearSelectionBtn.addEventListener('click', clearSelectionWithConfirm);
importSelectionBtn?.addEventListener('click', () => {
  importSelectionInput?.click();
});
importSelectionInput?.addEventListener('change', async () => {
  const file = importSelectionInput.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const data = JSON.parse(text);
    importSelectionFromJson(data);
  } catch (err) {
    setStatus(`Import failed: ${err?.message || err}`);
  } finally {
    importSelectionInput.value = '';
  }
});
exportSelectionBtn.addEventListener('click', exportSelection);
stashSelectionBtn?.addEventListener('click', stashCurrentSelection);
createGroupBtn?.addEventListener('click', () => {
  const node = getTreeNode(selectedTreeNodeId);
  if (node) createGroupNode({ parentId: node.parentId || null, insertBeforeId: node.id });
  else createGroupNode({ parentId: null });
});
visualizeNodeBtn?.addEventListener('click', () => visualizeTreeNode(selectedTreeNodeId));
explodeNodeBtn?.addEventListener('click', () => showExplosionTreeNode(selectedTreeNodeId));
uploadTreeBtn?.addEventListener('click', () => uploadTreeInput?.click());
uploadTreeInput?.addEventListener('change', async () => {
  const file = uploadTreeInput.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const payload = JSON.parse(text);
    importTreeFromPartNeXtPayload(payload);
  } catch (err) {
    setStatus(`Hierarchy import failed: ${err?.message || err}`);
  } finally {
    uploadTreeInput.value = '';
  }
});
moveNodeUpBtn?.addEventListener('click', moveSelectedNodeUp);
moveNodeDownBtn?.addEventListener('click', moveSelectedNodeDown);
indentNodeBtn?.addEventListener('click', indentSelectedNode);
outdentNodeBtn?.addEventListener('click', outdentSelectedNode);
collapseAllGroupsBtn?.addEventListener('click', () => setAllGroupsCollapsed(true));
expandAllGroupsBtn?.addEventListener('click', () => setAllGroupsCollapsed(false));
downloadTreeBtn?.addEventListener('click', downloadFullTree);
clearStashBtn?.addEventListener('click', clearStash);
panelResizer?.addEventListener(
  'pointerdown',
  (e) => {
    if (window.matchMedia('(max-width: 900px)').matches) return;
    isPanelResizing = true;
    panelResizer.setPointerCapture(e.pointerId);
    setPanelWidth(e.clientX);
    e.preventDefault();
  },
  true,
);
panelResizer?.addEventListener(
  'pointermove',
  (e) => {
    if (!isPanelResizing) return;
    setPanelWidth(e.clientX);
    e.preventDefault();
  },
  true,
);

window.addEventListener('keydown', (e) => {
  const tag = e.target?.tagName?.toLowerCase?.() || '';
  const editable = tag === 'input' || tag === 'textarea' || e.target?.isContentEditable;
  if (!editable) {
    const k = e.key.toLowerCase();
    if (k === 'w') cameraMoveKeys.forward = true;
    else if (k === 's') cameraMoveKeys.backward = true;
    else if (k === 'a') cameraMoveKeys.left = true;
    else if (k === 'd') cameraMoveKeys.right = true;
    else if (k === 'q') cameraMoveKeys.down = true;
    else if (k === 'e') cameraMoveKeys.up = true;

    if ('wasdqe'.includes(k)) {
      e.preventDefault();
    }
  }

  if (e.key === 'Control') {
    isCtrlHeld = true;
    updateControlsEnabled();
  }

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    undoLastAction();
  }
});

window.addEventListener('keyup', (e) => {
  const k = e.key.toLowerCase();
  if (k === 'w') cameraMoveKeys.forward = false;
  else if (k === 's') cameraMoveKeys.backward = false;
  else if (k === 'a') cameraMoveKeys.left = false;
  else if (k === 'd') cameraMoveKeys.right = false;
  else if (k === 'q') cameraMoveKeys.down = false;
  else if (k === 'e') cameraMoveKeys.up = false;

  if (e.key === 'Control') {
    isCtrlHeld = false;
    updateControlsEnabled();
  }
});

window.addEventListener('blur', () => {
  cameraMoveKeys.forward = false;
  cameraMoveKeys.backward = false;
  cameraMoveKeys.left = false;
  cameraMoveKeys.right = false;
  cameraMoveKeys.up = false;
  cameraMoveKeys.down = false;
  isCtrlHeld = false;
  endLookDrag();
  isPanelResizing = false;
  updateControlsEnabled();
});

canvas.addEventListener(
  'pointerdown',
  (e) => {
    if (beginLookDrag(e)) return;
    if (activeTool === 'view' || e.ctrlKey || isCtrlHeld) {
      updateControlsEnabled();
      return;
    }
    beginAnnotation(e);
  },
  true,
);

window.addEventListener(
  'pointerup',
  (e) => {
    if (isPanelResizing) {
      if (panelResizer && panelResizer.hasPointerCapture(e.pointerId)) {
        panelResizer.releasePointerCapture(e.pointerId);
      }
      isPanelResizing = false;
    }
    endLookDrag(e.pointerId);
    if (annotationPointerId !== null && e.pointerId === annotationPointerId) {
      endAnnotation();
    }
    updateControlsEnabled();
  },
  true,
);

window.addEventListener(
  'pointermove',
  (e) => {
    if (!isPanelResizing) return;
    setPanelWidth(e.clientX);
    e.preventDefault();
  },
  true,
);

canvas.addEventListener(
  'pointermove',
  (e) => {
    if (updateLookDrag(e)) return;
    const p = getCanvasRelativeXY(e.clientX, e.clientY);
    if (activeTool === 'brush') {
      brushCircle.classList.remove('hidden');
      brushCircle.style.left = `${p.x}px`;
      brushCircle.style.top = `${p.y}px`;
      brushCircle.style.display = 'block';
    }

    if (!isAnnotating || annotationPointerId !== e.pointerId) return;

    if (activeTool === 'brush') {
      if ((e.buttons & 1) === 1) scheduleBrushPaint(e.clientX, e.clientY);
    } else if (activeTool === 'lasso') {
      if ((e.buttons & 1) !== 1) return;
      const last = lassoPoints[lassoPoints.length - 1];
      if (!last) return;
      if (e.shiftKey) {
        lassoPointerMoved = true;
        if (!lassoShiftSegmentActive) {
          lassoPoints.push({ x: p.x, y: p.y });
          lassoShiftSegmentActive = true;
        } else {
          last.x = p.x;
          last.y = p.y;
        }
        drawLasso();
        return;
      }

      if (lassoShiftSegmentActive) {
        lassoShiftSegmentActive = false;
      }

      const dx = p.x - last.x;
      const dy = p.y - last.y;
      if (dx * dx + dy * dy >= 9) {
        lassoPointerMoved = true;
        lassoPoints.push(p);
        drawLasso();
      }
    }
  },
  true,
);

canvas.addEventListener('mouseleave', () => {
  if (activeTool === 'brush') brushCircle.style.display = 'none';
});

window.addEventListener('resize', onResize);
onResize();
setActiveTool('view');
renderTree();
setPanelWidth(320);

transformControls.addEventListener('dragging-changed', (event) => {
  isTransformDragging = !!event.value;
  updateControlsEnabled();
  if (!isTransformDragging && currentObject && currentGeometry) {
    buildSpatialIndexAsync();
    setStatus('Orientation updated. Preparing selection...');
  }
});

function animate() {
  const now = performance.now();
  const deltaSeconds = Math.min(0.05, Math.max(0, (now - lastFrameTimeMs) / 1000));
  lastFrameTimeMs = now;
  updateCameraByKeyboard(deltaSeconds);
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}
animate();
