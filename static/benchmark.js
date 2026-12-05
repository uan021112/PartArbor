const els = {
  sceneSelect: document.getElementById('sceneSelect'),
  loadSceneBtn: document.getElementById('loadSceneBtn'),
  refreshScenesBtn: document.getElementById('refreshScenesBtn'),
  sceneMeta: document.getElementById('sceneMeta'),
  benchmarkStatus: document.getElementById('benchmarkStatus'),
  queryNameInput: document.getElementById('queryNameInput'),
  newQueryBtn: document.getElementById('newQueryBtn'),
  saveDraftBtn: document.getElementById('saveDraftBtn'),
  clearQueryBtn: document.getElementById('clearQueryBtn'),
  archiveQueryBtn: document.getElementById('archiveQueryBtn'),
  exportBenchmarkBtn: document.getElementById('exportBenchmarkBtn'),
  benchmarkNameInput: document.getElementById('benchmarkNameInput'),
  benchmarkList: document.getElementById('benchmarkList'),
  prevFrameBtn: document.getElementById('prevFrameBtn'),
  nextFrameBtn: document.getElementById('nextFrameBtn'),
  addFrameBtn: document.getElementById('addFrameBtn'),
  removeFrameBtn: document.getElementById('removeFrameBtn'),
  setAnchorBtn: document.getElementById('setAnchorBtn'),
  recomputeBtn: document.getElementById('recomputeBtn'),
  jumpFrameInput: document.getElementById('jumpFrameInput'),
  jumpFrameBtn: document.getElementById('jumpFrameBtn'),
  currentFrameText: document.getElementById('currentFrameText'),
  draftList: document.getElementById('draftList'),
  archiveList: document.getElementById('archiveList'),
  toolbarPrevBtn: document.getElementById('toolbarPrevBtn'),
  toolbarNextBtn: document.getElementById('toolbarNextBtn'),
  toolbarAddBtn: document.getElementById('toolbarAddBtn'),
  toolbarRemoveBtn: document.getElementById('toolbarRemoveBtn'),
  toolbarAnchorBtn: document.getElementById('toolbarAnchorBtn'),
  frameStateBadge: document.getElementById('frameStateBadge'),
  frameImage: document.getElementById('frameImage'),
  queryPointMarker: document.getElementById('queryPointMarker'),
  selectedFramesStrip: document.getElementById('selectedFramesStrip'),
  resultMeta: document.getElementById('resultMeta'),
  matchedPartsList: document.getElementById('matchedPartsList'),
  // Auto-select mode elements
  manualModeTab: document.getElementById('manualModeTab'),
  autoModeTab: document.getElementById('autoModeTab'),
  manualModeControls: document.getElementById('manualModeControls'),
  autoModeControls: document.getElementById('autoModeControls'),
  viewCountInput: document.getElementById('viewCountInput'),
  autoSelectBtn: document.getElementById('autoSelectBtn'),
  autoSelectStatus: document.getElementById('autoSelectStatus'),
};

const state = {
  scenes: [],
  scene: null,
  frameIndices: [],
  frameCursor: -1,
  currentFrame: null,
  frameMetaCache: new Map(),
  frameImageCache: new Map(),
  preloadTaskToken: 0,
  fullPreloadToken: 0,
  fullPreloadQueue: [],
  fullPreloadInFlight: 0,
  fullPreloadResumeTimer: null,
  selectionMode: 'manual',
  lastFrameInteractionAt: 0,
  activeFrameRequest: null,
  pendingFrameRequest: null,
  benchmarks: [],
  session: {
    drafts: [],
    archived_queries: [],
    current_query: emptyQuery(),
  },
};

const FULL_PRELOAD_CONCURRENCY = 4;
const RETAINED_IMAGE_RADIUS = 1;
const FULL_PRELOAD_IDLE_DELAY_MS = 400;

function createId() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function') {
    return globalThis.crypto.randomUUID();
  }
  return `query-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function emptyQuery() {
  return {
    id: createId(),
    name: '',
    frames: [],
    query_point: null,
    node_ids: [],
    matched_parts: [],
    anchor_frame: null,
    status: 'editing',
    updated_at: '',
  };
}

function cloneQuery(query) {
  return JSON.parse(JSON.stringify(query));
}

function setStatus(text) {
  els.benchmarkStatus.textContent = text;
}

function buildFrameImageUrl(sceneName, frameIdx) {
  return `/api/benchmark/scene/${sceneName}/frame/${frameIdx}/image`;
}

function rememberFrameMeta(sceneName, frameIdx) {
  const imageUrl = buildFrameImageUrl(sceneName, frameIdx);
  const prev = state.frameMetaCache.get(frameIdx) || {};
  const next = {
    ...prev,
    scene: sceneName,
    frame_idx: frameIdx,
    image_url: imageUrl,
  };
  state.frameMetaCache.set(frameIdx, next);
  return next;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.decoding = 'async';
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`failed to load image: ${url}`));
    image.src = url;
  });
}

function ensureFrameImagePreloaded(frameIdx, retainImage = true) {
  if (!state.scene || frameIdx == null) return Promise.resolve(null);
  const cached = state.frameImageCache.get(frameIdx);
  if (cached?.loaded) {
    return Promise.resolve(retainImage ? (cached.image || null) : null);
  }
  if (cached?.promise) return cached.promise;

  const sceneName = state.scene.scene;
  const { image_url: imageUrl } = rememberFrameMeta(sceneName, frameIdx);
  const promise = loadImage(imageUrl)
    .then((image) => {
      const retainedImage = retainImage ? image : null;
      state.frameImageCache.set(frameIdx, {
        imageUrl,
        image: retainedImage,
        loaded: true,
        promise: Promise.resolve(retainedImage),
      });
      return retainedImage;
    })
    .catch((error) => {
      state.frameImageCache.delete(frameIdx);
      throw error;
    });

  state.frameImageCache.set(frameIdx, { imageUrl, image: null, loaded: false, promise });
  return promise;
}

function scheduleFramePreload(direction = 1) {
  if (!state.scene || state.frameCursor < 0) return;
  const preloadToken = state.preloadTaskToken + 1;
  state.preloadTaskToken = preloadToken;
  const preferredDirection = direction >= 0 ? 1 : -1;
  const fallbackDirection = -preferredDirection;

  queueMicrotask(() => {
    if (preloadToken !== state.preloadTaskToken) return;
    const directions = [preferredDirection, fallbackDirection];
    for (const delta of directions) {
      const cursor = state.frameCursor + delta;
      if (cursor < 0 || cursor >= state.frameIndices.length) continue;
      ensureFrameImagePreloaded(state.frameIndices[cursor], false).catch(() => {});
      break;
    }
  });
}

function markFrameInteraction() {
  state.lastFrameInteractionAt = Date.now();
  if (state.fullPreloadResumeTimer) {
    clearTimeout(state.fullPreloadResumeTimer);
    state.fullPreloadResumeTimer = null;
  }
}

function trimRetainedImages() {
  if (!state.scene) return;
  const keepFrames = new Set();
  for (let delta = -RETAINED_IMAGE_RADIUS; delta <= RETAINED_IMAGE_RADIUS; delta += 1) {
    const cursor = state.frameCursor + delta;
    if (cursor < 0 || cursor >= state.frameIndices.length) continue;
    keepFrames.add(state.frameIndices[cursor]);
  }

  for (const [frameIdx, cached] of state.frameImageCache.entries()) {
    if (!cached?.loaded || !cached.image) continue;
    if (keepFrames.has(frameIdx)) continue;
    state.frameImageCache.set(frameIdx, {
      ...cached,
      image: null,
      promise: Promise.resolve(null),
    });
  }
}

function runFullPreloadQueue(preloadToken) {
  if (!state.scene || preloadToken !== state.fullPreloadToken) return;
  if (Date.now() - state.lastFrameInteractionAt < FULL_PRELOAD_IDLE_DELAY_MS) {
    if (state.fullPreloadResumeTimer) clearTimeout(state.fullPreloadResumeTimer);
    state.fullPreloadResumeTimer = setTimeout(() => {
      state.fullPreloadResumeTimer = null;
      runFullPreloadQueue(preloadToken);
    }, FULL_PRELOAD_IDLE_DELAY_MS);
    return;
  }

  while (state.fullPreloadInFlight < FULL_PRELOAD_CONCURRENCY && state.fullPreloadQueue.length) {
    const frameIdx = state.fullPreloadQueue.shift();
    if (frameIdx == null) break;
    if (state.frameImageCache.get(frameIdx)?.image) continue;

    state.fullPreloadInFlight += 1;
    ensureFrameImagePreloaded(frameIdx, false)
      .then((image) => {
        if (!state.scene || preloadToken !== state.fullPreloadToken) return;
        cacheResolvedFrame(frameIdx, image, false);
      })
      .catch(() => {})
      .finally(() => {
        state.fullPreloadInFlight -= 1;
        if (!state.scene || preloadToken !== state.fullPreloadToken) return;
        queueMicrotask(() => runFullPreloadQueue(preloadToken));
      });
  }
}

function startFullPreload() {
  if (!state.scene || !state.frameIndices.length) return;
  const preloadToken = state.fullPreloadToken + 1;
  state.fullPreloadToken = preloadToken;
  state.fullPreloadInFlight = 0;

  const currentFrame = state.currentFrame;
  const ahead = [];
  const behind = [];
  for (const frameIdx of state.frameIndices) {
    if (frameIdx === currentFrame) continue;
    if (currentFrame == null || frameIdx > currentFrame) ahead.push(frameIdx);
    else behind.push(frameIdx);
  }
  state.fullPreloadQueue = [...ahead, ...behind];
  runFullPreloadQueue(preloadToken);
}

function cacheResolvedFrame(frameIdx, image, retainImage = true) {
  if (!state.scene || frameIdx == null || !image) return;
  const imageUrl = buildFrameImageUrl(state.scene.scene, frameIdx);
  rememberFrameMeta(state.scene.scene, frameIdx);
  state.frameImageCache.set(frameIdx, {
    imageUrl,
    image: retainImage ? image : null,
    loaded: true,
    promise: Promise.resolve(retainImage ? image : null),
  });

  const cachedMeta = state.frameMetaCache.get(frameIdx) || {};
  state.frameMetaCache.set(frameIdx, {
    ...cachedMeta,
    width: image.naturalWidth,
    height: image.naturalHeight,
  });
  trimRetainedImages();
}

async function processPendingFrameRequest() {
  if (!state.scene) return;
  if (state.activeFrameRequest != null) return;

  const nextFrameIdx = state.pendingFrameRequest;
  if (nextFrameIdx == null) return;
  state.pendingFrameRequest = null;

  const cached = state.frameImageCache.get(nextFrameIdx);
  if (cached?.image) {
    if (state.currentFrame === nextFrameIdx) {
      const imageUrl = buildFrameImageUrl(state.scene.scene, nextFrameIdx);
      if (els.frameImage.src !== imageUrl) {
        els.frameImage.src = imageUrl;
      }
      updateMarker();
    }
    return;
  }

  state.activeFrameRequest = nextFrameIdx;
  const requestScene = state.scene.scene;
  try {
    const image = await ensureFrameImagePreloaded(nextFrameIdx, true);
    if (!state.scene || state.scene.scene !== requestScene) return;
    if (image) cacheResolvedFrame(nextFrameIdx, image, true);
    if (state.currentFrame === nextFrameIdx) {
      const imageUrl = buildFrameImageUrl(requestScene, nextFrameIdx);
      if (els.frameImage.src !== imageUrl) {
        els.frameImage.src = imageUrl;
      }
      updateMarker();
    }
  } catch (error) {
    if (state.currentFrame === nextFrameIdx) {
      setStatus(error.message);
    }
  } finally {
    if (state.activeFrameRequest === nextFrameIdx) {
      state.activeFrameRequest = null;
    }
    if (state.pendingFrameRequest != null && state.pendingFrameRequest !== nextFrameIdx) {
      queueMicrotask(() => {
        processPendingFrameRequest().catch((error) => setStatus(error.message));
      });
    }
  }
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed: ${response.status}`);
  return data;
}

function sortFrames(frames, anchorFrame) {
  const unique = [...new Set(frames.map((v) => Number(v)))].sort((a, b) => a - b);
  if (anchorFrame == null || !unique.includes(anchorFrame)) return unique;
  return [anchorFrame, ...unique.filter((v) => v !== anchorFrame)];
}
function archivedQueryLabel(number) {
  return `Query ${number}`;
}

function parseArchivedQueryLabel(name) {
  const prefix = 'Query ';
  if (!name.startsWith(prefix)) return null;
  const value = Number(name.slice(prefix.length));
  return Number.isInteger(value) && value > 0 ? value : null;
}

function ensureArchivedQueryNames(items) {
  const usedNumbers = new Set();
  for (const item of items) {
    if (!item) continue;
    const trimmedName = (item.name || '').trim();
    if (!trimmedName) continue;
    item.name = trimmedName;
    const number = parseArchivedQueryLabel(trimmedName);
    if (number != null) usedNumbers.add(number);
  }

  let nextNumber = 1;
  for (const item of items) {
    if (!item) continue;
    if ((item.name || '').trim()) continue;
    while (usedNumbers.has(nextNumber)) nextNumber += 1;
    item.name = archivedQueryLabel(nextNumber);
    usedNumbers.add(nextNumber);
    nextNumber += 1;
  }
}

function nextArchivedQueryName(items) {
  const usedNumbers = new Set();
  for (const item of items) {
    const number = parseArchivedQueryLabel((item?.name || '').trim());
    if (number != null) usedNumbers.add(number);
  }
  let nextNumber = 1;
  while (usedNumbers.has(nextNumber)) nextNumber += 1;
  return archivedQueryLabel(nextNumber);
}

function ensureArchivedQueryName(query, items) {
  const trimmedName = (query.name || '').trim();
  if (trimmedName) {
    query.name = trimmedName;
    return;
  }
  ensureArchivedQueryNames(items);
  const existing = items.find((item) => item.id === query.id && item.name);
  if (existing) {
    query.name = existing.name;
    return;
  }
  query.name = nextArchivedQueryName(items);
}

function normalizeHistoryState() {
  ensureArchivedQueryNames(state.session.archived_queries);
}


function currentQuery() {
  return state.session.current_query;
}
function isQueryEmpty(query) {
  if (!query) return true;
  return !query.name
    && !(query.frames || []).length
    && !query.query_point
    && !(query.node_ids || []).length
    && !(query.matched_parts || []).length
    && query.anchor_frame == null;
}


function hasSessionContent() {
  return state.session.drafts.length > 0
    || state.session.archived_queries.length > 0
    || !isQueryEmpty(currentQuery());
}


function syncQueryNameInput() {
  els.queryNameInput.value = currentQuery().name || '';
}


function updateSceneMeta() {
  if (!state.scene) {
    els.sceneMeta.textContent = 'No scene loaded.';
    return;
  }
  const firstFrame = state.scene.first_frame == null ? '-' : state.scene.first_frame;
  const lastFrame = state.scene.last_frame == null ? '-' : state.scene.last_frame;
  let datasetLabel = 'Replica';
  if (state.scene.dataset_type === 'buildingnet') datasetLabel = 'BuildingNet (point cloud)';
  else if (state.scene.dataset_type === 'tnt') datasetLabel = 'TanksAndTemples';
  els.sceneMeta.innerHTML = [
    `Scene: ${state.scene.scene}`,
    `Dataset: ${datasetLabel}`,
    `Frames: ${state.scene.frame_count}`,
    `Range: ${firstFrame} ~ ${lastFrame}`,
    `Annotation: ${state.scene.has_annotation ? 'Ready' : 'Missing'}`,
  ].join('<br />');
}

function frameIncluded(frameIdx) {
  return currentQuery().frames.includes(frameIdx);
}

function updateFrameControls() {
  const frameIdx = state.currentFrame;
  els.currentFrameText.textContent = `Frame: ${frameIdx == null ? '-' : frameIdx}`;
  const included = frameIdx != null && frameIncluded(frameIdx);
  els.addFrameBtn.disabled = !state.scene || frameIdx == null || included;
  els.toolbarAddBtn.disabled = els.addFrameBtn.disabled;
  els.removeFrameBtn.disabled = !state.scene || frameIdx == null || !included;
  els.toolbarRemoveBtn.disabled = els.removeFrameBtn.disabled;
  const canAnchor = frameIdx != null && included;
  els.setAnchorBtn.disabled = !canAnchor;
  els.toolbarAnchorBtn.disabled = !canAnchor;
  els.prevFrameBtn.disabled = state.frameCursor <= 0;
  els.toolbarPrevBtn.disabled = els.prevFrameBtn.disabled;
  els.nextFrameBtn.disabled = state.frameCursor < 0 || state.frameCursor >= state.frameIndices.length - 1;
  els.toolbarNextBtn.disabled = els.nextFrameBtn.disabled;
  els.frameStateBadge.textContent = frameIdx == null ? 'Not loaded' : included ? 'In query' : 'Not in query';
}

function renderMatchedParts() {
  const query = currentQuery();
  if (!query.matched_parts.length) {
    els.matchedPartsList.className = 'list-block empty';
    els.matchedPartsList.textContent = 'No matching parts.';
    return;
  }

  els.matchedPartsList.className = 'list-block';
  els.matchedPartsList.innerHTML = '';
  query.matched_parts.forEach((item) => {
    const row = document.createElement('div');
    row.className = 'list-item';
    row.innerHTML = `
      <div><strong>${item.leaf_name || '(unnamed)'}</strong></div>
      <div class="item-meta">node_ids: ${(item.node_ids || []).join(', ')}</div>
      <div class="item-meta">path: ${(item.path || []).join(' / ')}</div>
    `;
    els.matchedPartsList.appendChild(row);
  });
}

function renderResultMeta() {
  const query = currentQuery();
  if (!query.query_point || query.anchor_frame == null) {
    els.resultMeta.textContent = 'Click a visible surface to set the query point. This frame will be added and set as the anchor.';
    return;
  }
  els.resultMeta.innerHTML = [
    `Anchor: ${query.anchor_frame}`,
    `query_point: [${query.query_point.join(', ')}]`,
    `node_ids: ${(query.node_ids || []).join(', ') || '-'}`,
  ].join('<br />');
}

function renderQueryFrames() {
  const query = currentQuery();
  const orderedFrames = sortFrames(query.frames, query.anchor_frame);
  if (!orderedFrames.length) {
    els.selectedFramesStrip.className = 'thumb-strip empty';
    els.selectedFramesStrip.textContent = 'No views selected for this query.';
    return;
  }

  els.selectedFramesStrip.className = 'thumb-strip';
  els.selectedFramesStrip.innerHTML = '';
  orderedFrames.forEach((frameIdx) => {
    const card = document.createElement('div');
    const thumbMeta = state.frameMetaCache.get(frameIdx);
    const thumbUrl = thumbMeta && thumbMeta.image_url
      ? thumbMeta.image_url
      : `/api/benchmark/scene/${state.scene.scene}/frame/${frameIdx}/image`;
    card.className = `thumb-card${frameIdx === state.currentFrame ? ' active' : ''}${frameIdx === query.anchor_frame ? ' anchor' : ''}`;
    card.innerHTML = `
      <img class="thumb-image" src="${thumbUrl}" alt="frame ${frameIdx}" />
      <div><strong>${frameIdx}</strong>${frameIdx === query.anchor_frame ? ' [anchor]' : ''}</div>
      <div class="thumb-actions">
        <button data-action="view" data-frame="${frameIdx}">View</button>
        <button data-action="anchor" data-frame="${frameIdx}">Set anchor</button>
        <button data-action="remove" data-frame="${frameIdx}">Remove</button>
      </div>
    `;
    els.selectedFramesStrip.appendChild(card);
  });
}

function renderHistoryList(container, items, type) {
  if (!items.length) {
    container.className = 'list-block empty';
    container.textContent = type === 'draft' ? 'No drafts.' : 'No archived queries.';
    return;
  }
  container.className = 'list-block';
  container.innerHTML = '';
  items.forEach((item, index) => {
    const row = document.createElement('div');
    row.className = 'list-item';
    const title = item.name || `${type === 'draft' ? 'Draft' : 'Query'} ${index + 1}`;
    row.innerHTML = `
      <div><strong>${title}</strong></div>
      <div class="item-meta">frames: ${sortFrames(item.frames || [], item.anchor_frame).join(', ') || '-'}</div>
      <div class="item-meta">query_point: ${item.query_point ? `[${item.query_point.join(', ')}]` : '-'}</div>
      <div class="item-meta">node_ids: ${(item.node_ids || []).join(', ') || '-'}</div>
      <div class="item-actions">
        <button data-action="load" data-type="${type}" data-index="${index}">Edit</button>
        <button data-action="clone" data-type="${type}" data-index="${index}">Duplicate</button>
        <button data-action="delete" data-type="${type}" data-index="${index}">Delete</button>
      </div>
    `;
    container.appendChild(row);
  });
}

function renderAll() {
  syncQueryNameInput();
  updateFrameControls();
  renderQueryFrames();
  renderMatchedParts();
  renderResultMeta();
  renderHistoryList(els.draftList, state.session.drafts, 'draft');
  renderHistoryList(els.archiveList, state.session.archived_queries, 'archive');
}

async function saveSession() {
  if (!state.scene) return;
  normalizeHistoryState();
  state.session.current_query.updated_at = new Date().toISOString();
  const data = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/session`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(state.session),
  });
  state.session = data.session;
  normalizeHistoryState();
}


async function loadScenes() {
  setStatus('Loading scenes...');
  const data = await fetchJson('/api/benchmark/scenes');
  state.scenes = data.scenes || [];
  els.sceneSelect.innerHTML = '';
  state.scenes.forEach((scene) => {
    const option = document.createElement('option');
    option.value = scene.scene;
    const prefix = scene.dataset_type === 'buildingnet' ? '[BuildingNet] ' : '';
    option.textContent = `${prefix}${scene.scene} (${scene.frame_count})`;
    els.sceneSelect.appendChild(option);
  });
  if (state.scenes.length) {
    setStatus('Choose a scene and click Load scene.');
  } else {
    setStatus('No ready scenes found. Check your configuration or generate the demo.');
  }
}

async function loadScene(sceneName) {
  setStatus(`Loading scene ${sceneName}...`);
  const data = await fetchJson(`/api/benchmark/scene/${sceneName}`);
  state.scene = data.scene;
  state.frameIndices = data.frames || [];
  state.frameCursor = state.frameIndices.length ? 0 : -1;
  state.currentFrame = state.frameIndices.length ? state.frameIndices[0] : null;
  state.session = data.session || { drafts: [], archived_queries: [], current_query: emptyQuery() };
  if (!state.session.current_query) state.session.current_query = emptyQuery();
  normalizeHistoryState();

  state.benchmarks = [];
  els.benchmarkNameInput.value = '';
  state.frameMetaCache.clear();
  state.frameImageCache.clear();
  state.fullPreloadToken += 1;
  state.fullPreloadQueue = [];
  state.fullPreloadInFlight = 0;
  if (state.fullPreloadResumeTimer) {
    clearTimeout(state.fullPreloadResumeTimer);
    state.fullPreloadResumeTimer = null;
  }
  state.lastFrameInteractionAt = 0;
  state.activeFrameRequest = null;
  state.pendingFrameRequest = null;
  updateSceneMeta();
  await loadCurrentFrame();
  startFullPreload();
  loadBenchmarkList().catch(() => {});
  renderAll();
  setStatus(`Scene ${sceneName} loaded.`);
}

async function loadCurrentFrame() {
  if (!state.scene || state.currentFrame == null) {
    els.frameImage.removeAttribute('src');
    els.queryPointMarker.classList.add('hidden');
    return;
  }
  const frameIdx = state.currentFrame;
  const sceneName = state.scene.scene;
  const imageUrl = buildFrameImageUrl(sceneName, frameIdx);
  const cached = state.frameImageCache.get(frameIdx);
  if (cached?.image) {
    if (els.frameImage.src !== imageUrl) {
      els.frameImage.src = imageUrl;
    }
    updateMarker();
    return;
  }

  rememberFrameMeta(sceneName, frameIdx);
  if (els.frameImage.src !== imageUrl) {
    els.frameImage.src = imageUrl;
  }
  state.pendingFrameRequest = frameIdx;
  if (state.activeFrameRequest === frameIdx) return;
  queueMicrotask(() => {
    processPendingFrameRequest().catch((error) => setStatus(error.message));
  });
}

function updateMarker() {
  const query = currentQuery();
  if (query.anchor_frame !== state.currentFrame || !query.query_point || !els.frameImage.naturalWidth) {
    els.queryPointMarker.classList.add('hidden');
    return;
  }

  const rect = els.frameImage.getBoundingClientRect();
  const scaleX = rect.width / els.frameImage.naturalWidth;
  const scaleY = rect.height / els.frameImage.naturalHeight;
  const parentRect = els.frameImage.parentElement.getBoundingClientRect();
  const imageOffsetX = rect.left - parentRect.left;
  const imageOffsetY = rect.top - parentRect.top;
  els.queryPointMarker.style.left = `${imageOffsetX + query.query_point[0] * scaleX}px`;
  els.queryPointMarker.style.top = `${imageOffsetY + query.query_point[1] * scaleY}px`;
  els.queryPointMarker.classList.remove('hidden');
}

function goToFrame(frameIdx) {
  const cursor = state.frameIndices.indexOf(frameIdx);
  if (cursor < 0) return;
  markFrameInteraction();
  const direction = cursor >= state.frameCursor ? 1 : -1;
  state.frameCursor = cursor;
  state.currentFrame = frameIdx;
  renderAll();
  loadCurrentFrame()
    .then(() => scheduleFramePreload(direction))
    .catch((error) => setStatus(error.message));
}

function stepFrame(delta) {
  if (!state.frameIndices.length) return;
  const nextCursor = Math.max(0, Math.min(state.frameIndices.length - 1, state.frameCursor + delta));
  if (nextCursor === state.frameCursor) return;
  markFrameInteraction();
  state.frameCursor = nextCursor;
  state.currentFrame = state.frameIndices[nextCursor];
  renderAll();
  loadCurrentFrame()
    .then(() => scheduleFramePreload(delta))
    .catch((error) => setStatus(error.message));
}

function addCurrentFrame() {
  if (state.currentFrame == null) return;
  const query = currentQuery();
  if (!query.frames.includes(state.currentFrame)) {
    query.frames.push(state.currentFrame);
    query.frames = sortFrames(query.frames, query.anchor_frame);
  }
  renderAll();
}

function removeCurrentFrame() {
  if (state.currentFrame == null) return;
  const query = currentQuery();
  query.frames = query.frames.filter((v) => v !== state.currentFrame);
  if (query.anchor_frame === state.currentFrame) {
    query.anchor_frame = null;
    query.query_point = null;
    query.node_ids = [];
    query.matched_parts = [];
  }
  renderAll();
}

function setAnchorFrame(frameIdx) {
  const query = currentQuery();
  if (!query.frames.includes(frameIdx)) return;
  query.anchor_frame = frameIdx;
  query.frames = sortFrames(query.frames, frameIdx);
  renderAll();
}

async function recomputeQuery() {
  const query = currentQuery();
  if (query.anchor_frame == null || !query.query_point) {
    setStatus('Set an anchor frame and query point first.');
    return;
  }
  setStatus('Finding matching parts...');
  const result = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/resolve-query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      anchor_frame: query.anchor_frame,
      query_point: query.query_point,
    }),
  });
  query.node_ids = result.node_ids || [];
  query.matched_parts = result.matched_parts || [];
  renderAll();
  setStatus('Matching parts updated.');
}

async function setQueryPointFromEvent(event) {
  if (!state.scene || state.currentFrame == null || !els.frameImage.naturalWidth) return;
  const rect = els.frameImage.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (x < 0 || y < 0 || x > rect.width || y > rect.height) return;

  const u = Math.round((x / rect.width) * els.frameImage.naturalWidth);
  const v = Math.round((y / rect.height) * els.frameImage.naturalHeight);
  const query = currentQuery();

  // Always add current frame and set as anchor (user intent to query here).
  if (!query.frames.includes(state.currentFrame)) {
    query.frames.push(state.currentFrame);
  }
  query.anchor_frame = state.currentFrame;
  query.frames = sortFrames(query.frames, state.currentFrame);

  // Try resolving the query before committing the pixel as query_point.
  // This prevents the marker from being placed on invalid (background) pixels.
  try {
    const result = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/resolve-query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        anchor_frame: state.currentFrame,
        query_point: [u, v],
      }),
    });
    query.query_point = [u, v];
    query.node_ids = result.node_ids || [];
    query.matched_parts = result.matched_parts || [];
    renderAll();
    updateMarker();
    setStatus('Matching parts updated.');
  } catch (error) {
    // Reset query_point on failure — the clicked pixel has no valid depth.
    query.query_point = null;
    query.node_ids = [];
    query.matched_parts = [];
    renderAll();
    updateMarker();
    setStatus(error.message || 'Depth query failed. Click a visible model surface.');
  }
}

async function saveDraft() {
  const query = cloneQuery(currentQuery());
  query.status = 'draft';
  query.updated_at = new Date().toISOString();
  state.session.drafts = [query, ...state.session.drafts.filter((item) => item.id !== query.id)];
  await saveSession();
  renderAll();
  setStatus('Query saved as a draft.');
}

async function archiveCurrentQuery() {
  normalizeHistoryState();
  const query = cloneQuery(currentQuery());
  if (!query.frames.length || !query.query_point || !query.node_ids.length) {
    setStatus('Select views and a query point before archiving.');
    return;
  }
  ensureArchivedQueryName(query, state.session.archived_queries);
  query.status = 'archived';
  query.updated_at = new Date().toISOString();
  state.session.archived_queries = [query, ...state.session.archived_queries.filter((item) => item.id !== query.id)];

  state.session.drafts = state.session.drafts.filter((item) => item.id !== query.id);
  state.session.current_query = emptyQuery();
  await saveSession();
  renderAll();
  setStatus('Query archived.');
}

function getHistoryQuery(type, index) {
  const source = type === 'draft' ? state.session.drafts : state.session.archived_queries;
  if (!Number.isInteger(index) || index < 0 || index >= source.length) return null;
  return source[index];
}

async function loadHistoryQuery(type, index) {
  const found = getHistoryQuery(type, index);
  if (!found) return;
  state.session.current_query = cloneQuery(found);
  syncQueryNameInput();
  if (found.anchor_frame != null) {
    goToFrame(found.anchor_frame);
  } else {
    renderAll();
  }
  setStatus('Query loaded for editing.');
}


function cloneHistoryQuery(type, index) {
  const found = getHistoryQuery(type, index);
  if (!found) return;
  const next = cloneQuery(found);
  next.id = createId();
  next.name = next.name ? `${next.name}-copy` : '';
  next.status = 'editing';
  state.session.current_query = next;
  renderAll();
  setStatus('Query duplicated.');
}

async function deleteHistoryQuery(type, index) {
  const source = type === 'draft' ? state.session.drafts : state.session.archived_queries;
  if (!Number.isInteger(index) || index < 0 || index >= source.length) return;
  source.splice(index, 1);
  await saveSession();
  renderAll();
  setStatus('Query deleted.');
}

async function loadBenchmarkList() {
  if (!state.scene) return;
  const data = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/benchmarks`);
  state.benchmarks = data.benchmarks || [];
  renderBenchmarkList();
}

function renderBenchmarkList() {
  if (!state.benchmarks.length) {
    els.benchmarkList.className = 'list-block empty';
    els.benchmarkList.textContent = 'No exported benchmarks.';
    return;
  }
  els.benchmarkList.className = 'list-block';
  els.benchmarkList.innerHTML = '';
  state.benchmarks.forEach((item) => {
    const row = document.createElement('div');
    row.className = 'list-item';
    row.innerHTML = `
      <div><strong>${item.name}</strong></div>
      <div class="item-meta">queries: ${item.query_count} | ${item.filename}</div>
      <div class="item-actions">
        <button data-action="import-benchmark" data-filename="${item.filename}">Load benchmark</button>
      </div>
    `;
    els.benchmarkList.appendChild(row);
  });
}


async function importBenchmark(filename) {
  if (!state.scene) return;
  const benchmark = state.benchmarks.find((item) => item.filename === filename);
  if (!benchmark) {
    throw new Error(`Benchmark not found: ${filename}`);
  }
  if (hasSessionContent() && !confirm(`Loading "${benchmark.filename}" replaces the current drafts and archive. Continue?`)) {
    return;
  }

  setStatus(`Loading benchmark ${benchmark.filename}...`);
  const data = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/benchmarks/${encodeURIComponent(filename)}`);
  state.session = {
    scene: state.scene.scene,
    drafts: [],
    archived_queries: data.queries || [],
    current_query: emptyQuery(),
  };
  normalizeHistoryState();
  els.benchmarkNameInput.value = benchmark.name === state.scene.scene ? '' : benchmark.name;
  await saveSession();
  renderAll();
  setStatus(`Loaded ${benchmark.filename}: ${state.session.archived_queries.length} queries.`);
}

async function exportBenchmark() {
  if (!state.scene) return;
  const name = els.benchmarkNameInput.value.trim() || state.scene.scene;
  const existing = state.benchmarks.find((b) => b.name === name);
  if (existing && !confirm(`"${name}" already exists. Overwrite it?`)) return;
  await saveSession();
  const data = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  const blob = new Blob([JSON.stringify(data.benchmark, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = data.filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  setStatus(`Exported ${data.query_count} queries to ${data.path}`);
  await loadBenchmarkList();
}

async function autoSelectFrames() {
  const query = currentQuery();
  if (!query.query_point || query.anchor_frame == null) {
    els.autoSelectStatus.textContent = 'Click the image to set a query point first.';
    return;
  }

  const viewCount = parseInt(els.viewCountInput.value);
  if (!viewCount || viewCount < 1) {
    els.autoSelectStatus.textContent = 'Enter a valid view count (at least 1).';
    return;
  }

  els.autoSelectStatus.textContent = 'Selecting views...';
  els.autoSelectBtn.disabled = true;

  try {
    const result = await fetchJson(`/api/benchmark/scene/${state.scene.scene}/auto-select-frames`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        anchor_frame: query.anchor_frame,
        query_point: query.query_point,
        view_count: viewCount,
      }),
    });

    query.frames = result.frame_indices;
    await saveSession();
    renderAll();

    if (result.warning) {
      els.autoSelectStatus.textContent = `Done: ${result.warning}`;
    } else {
      els.autoSelectStatus.textContent = `Selected ${result.frame_indices.length} views (${result.candidate_count} candidates).`;
    }
  } catch (error) {
    els.autoSelectStatus.textContent = error.message || 'View selection failed.';
  } finally {
    els.autoSelectBtn.disabled = false;
  }
}

function switchMode(mode) {
  state.selectionMode = mode;
  if (mode === 'manual') {
    els.manualModeTab.classList.add('active');
    els.autoModeTab.classList.remove('active');
    els.manualModeControls.style.display = '';
    els.autoModeControls.style.display = 'none';
  } else {
    els.manualModeTab.classList.remove('active');
    els.autoModeTab.classList.add('active');
    els.manualModeControls.style.display = 'none';
    els.autoModeControls.style.display = '';
  }
}

function bindListActions(container) {
  container.addEventListener('click', async (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    const action = button.dataset.action;
    const frame = button.dataset.frame ? Number(button.dataset.frame) : null;
    const type = button.dataset.type;
    const index = button.dataset.index == null ? null : Number(button.dataset.index);
    const filename = button.dataset.filename;

    try {
      if (action === 'view' && frame != null) goToFrame(frame);
      if (action === 'anchor' && frame != null) setAnchorFrame(frame);
      if (action === 'remove' && frame != null) {
        if (state.currentFrame !== frame) state.currentFrame = frame;
        removeCurrentFrame();
      }
      if (action === 'load' && type && index != null) await loadHistoryQuery(type, index);
      if (action === 'clone' && type && index != null) cloneHistoryQuery(type, index);
      if (action === 'delete' && type && index != null) await deleteHistoryQuery(type, index);
      if (action === 'import-benchmark' && filename) await importBenchmark(filename);
      renderAll();
    } catch (error) {
      setStatus(error.message);
    }
  });
}

function bindEvents() {
  els.refreshScenesBtn.addEventListener('click', () => loadScenes().catch((error) => setStatus(error.message)));
  els.loadSceneBtn.addEventListener('click', () => {
    const sceneName = els.sceneSelect.value;
    if (!sceneName) return;
    loadScene(sceneName).catch((error) => setStatus(error.message));
  });
  els.queryNameInput.addEventListener('input', () => {
    currentQuery().name = els.queryNameInput.value.trim();
  });
  els.newQueryBtn.addEventListener('click', () => {
    state.session.current_query = emptyQuery();
    renderAll();
    setStatus('New query created.');
  });
  els.clearQueryBtn.addEventListener('click', () => {
    state.session.current_query = emptyQuery();
    renderAll();
    setStatus('Query cleared.');
  });
  els.saveDraftBtn.addEventListener('click', () => saveDraft().catch((error) => setStatus(error.message)));
  els.archiveQueryBtn.addEventListener('click', () => archiveCurrentQuery().catch((error) => setStatus(error.message)));
  els.exportBenchmarkBtn.addEventListener('click', () => exportBenchmark().catch((error) => setStatus(error.message)));

  // Mode switching
  els.manualModeTab.addEventListener('click', () => switchMode('manual'));
  els.autoModeTab.addEventListener('click', () => switchMode('auto'));
  els.autoSelectBtn.addEventListener('click', () => autoSelectFrames());
  els.prevFrameBtn.addEventListener('click', () => stepFrame(-1));
  els.nextFrameBtn.addEventListener('click', () => stepFrame(1));
  els.toolbarPrevBtn.addEventListener('click', () => stepFrame(-1));
  els.toolbarNextBtn.addEventListener('click', () => stepFrame(1));
  els.addFrameBtn.addEventListener('click', () => addCurrentFrame());
  els.toolbarAddBtn.addEventListener('click', () => addCurrentFrame());
  els.removeFrameBtn.addEventListener('click', () => removeCurrentFrame());
  els.toolbarRemoveBtn.addEventListener('click', () => removeCurrentFrame());
  els.setAnchorBtn.addEventListener('click', () => {
    if (state.currentFrame != null) setAnchorFrame(state.currentFrame);
  });
  els.toolbarAnchorBtn.addEventListener('click', () => {
    if (state.currentFrame != null) setAnchorFrame(state.currentFrame);
  });
  els.recomputeBtn.addEventListener('click', () => recomputeQuery().catch((error) => setStatus(error.message)));
  els.jumpFrameBtn.addEventListener('click', () => {
    const value = Number(els.jumpFrameInput.value);
    if (!Number.isFinite(value)) return;
    goToFrame(value);
  });
  els.frameImage.addEventListener('load', () => {
    if (!state.scene || state.currentFrame == null) return;
    const frameIdx = state.currentFrame;
    cacheResolvedFrame(frameIdx, els.frameImage, true);
    updateMarker();
  });
  els.frameImage.addEventListener('click', (event) => {
    setQueryPointFromEvent(event).catch((error) => setStatus(error.message));
  });
  window.addEventListener('resize', () => updateMarker());
  bindListActions(els.selectedFramesStrip);
  bindListActions(els.draftList);
  bindListActions(els.archiveList);
  bindListActions(els.benchmarkList);

  document.addEventListener('keydown', (event) => {
    if (event.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) return;
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      stepFrame(-1);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      stepFrame(1);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      addCurrentFrame();
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      removeCurrentFrame();
    }
  });
}

bindEvents();
loadScenes().catch((error) => setStatus(error.message));
