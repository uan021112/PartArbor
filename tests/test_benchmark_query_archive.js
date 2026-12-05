import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

function createElement(id = '') {
  return {
    id,
    value: '',
    textContent: '',
    innerHTML: '',
    className: '',
    disabled: false,
    src: '',
    naturalWidth: 100,
    naturalHeight: 100,
    style: {},
    dataset: {},
    parentElement: {
      getBoundingClientRect() {
        return { left: 0, top: 0, width: 100, height: 100 };
      },
    },
    classList: {
      add() {},
      remove() {},
    },
    appendChild() {},
    addEventListener() {},
    removeAttribute() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 100, height: 100 };
    },
    closest() {
      return null;
    },
    tagName: 'DIV',
  };
}

async function loadBenchmarkScript() {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, createElement(id));
      return elements.get(id);
    },
    createElement(tagName) {
      const element = createElement(tagName);
      element.tagName = String(tagName).toUpperCase();
      return element;
    },
    addEventListener() {},
  };

  const fetch = async (url, options = {}) => {
    if (url === '/api/benchmark/scenes') {
      return {
        ok: true,
        async json() {
          return { scenes: [] };
        },
      };
    }

    if (typeof url === 'string' && url.endsWith('/auto-select-frames')) {
      const request = JSON.parse(options.body);
      assert.equal(request.anchor_frame, 0);
      return { ok: true, async json() { return { frame_indices: [0, 2, 4], candidate_count: 8 }; } };
    }
    if (typeof url === 'string' && url.includes('/session')) {
      return {
        ok: true,
        async json() {
          return { ok: true, session: JSON.parse(options.body) };
        },
      };
    }

    throw new Error(`Unexpected fetch: ${url}`);
  };

  const context = {
    console,
    fetch,
    document,
    window: { addEventListener() {} },
    confirm: () => true,
    setTimeout,
    clearTimeout,
    queueMicrotask,
    crypto: globalThis.crypto,
  };
  context.globalThis = context;

  const source = `${fs.readFileSync(path.join(process.cwd(), 'static/benchmark.js'), 'utf8')}\n;globalThis.__testApi = { state, emptyQuery, archiveCurrentQuery, autoSelectFrames, els };`;
  vm.createContext(context);
  vm.runInContext(source, context, { filename: 'static/benchmark.js' });
  await new Promise((resolve) => setImmediate(resolve));
  return context.__testApi;
}

test('archiving unnamed query preserves existing Query 1', async () => {
  const { state, emptyQuery, archiveCurrentQuery } = await loadBenchmarkScript();
  state.scene = { scene: 'room0' };
  state.session.archived_queries = [
    {
      ...emptyQuery(),
      id: 'existing',
      frames: [11],
      query_point: [10, 20],
      node_ids: [7],
      anchor_frame: 11,
      status: 'archived',
      updated_at: '2026-06-04T00:00:00.000Z',
    },
  ];
  state.session.current_query = {
    ...emptyQuery(),
    id: 'new-query',
    frames: [23],
    query_point: [30, 40],
    node_ids: [8],
    anchor_frame: 23,
  };

  await archiveCurrentQuery();

  assert.deepEqual(
    state.session.archived_queries.map((item) => item.name),
    ['Query 2', 'Query 1'],
  );
  assert.equal(state.session.archived_queries[0].id, 'new-query');
  assert.equal(state.session.archived_queries[1].id, 'existing');
});

test('re-archiving existing unnamed query keeps its assigned name', async () => {
  const { state, emptyQuery, archiveCurrentQuery } = await loadBenchmarkScript();
  state.scene = { scene: 'room0' };
  state.session.archived_queries = [
    {
      ...emptyQuery(),
      id: 'existing',
      frames: [11],
      query_point: [10, 20],
      node_ids: [7],
      anchor_frame: 11,
      status: 'archived',
      updated_at: '2026-06-04T00:00:00.000Z',
    },
  ];
  state.session.current_query = {
    ...emptyQuery(),
    id: 'existing',
    frames: [99],
    query_point: [50, 60],
    node_ids: [42],
    anchor_frame: 99,
  };

  await archiveCurrentQuery();

  assert.equal(state.session.archived_queries.length, 1);
  assert.equal(state.session.archived_queries[0].name, 'Query 1');
  assert.deepEqual(state.session.archived_queries[0].frames, [99]);
});

test('automatic view selection accepts anchor frame zero', async () => {
  const { state, emptyQuery, autoSelectFrames, els } = await loadBenchmarkScript();
  state.scene = { scene: 'demo-cabinet' };
  state.session.current_query = { ...emptyQuery(), frames: [0], anchor_frame: 0, query_point: [135, 120] };
  els.viewCountInput.value = '3';
  await autoSelectFrames();
  assert.deepEqual(state.session.current_query.frames, [0, 2, 4]);
  assert.equal(els.autoSelectBtn.disabled, false);
});
