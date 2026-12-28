/* Station Console: a same-origin browser client of the station's /call RPC surface.
   The station owns motion planning, safety checks and cameras; this page only
   streams targets (servo_start / servo_target / servo_stop) while a deadman is held. */
'use strict';

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const approach = (current, target, maxDelta) => current + clamp(target - current, -maxDelta, maxDelta);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function zeroVelocity() {
  return { vx: 0, vy: 0, vz: 0, roll: 0, pitch: 0, yaw: 0, joint: 0 };
}

class AuthFailure extends Error {
  constructor(message) {
    super(message || '令牌缺失或无效');
    this.name = 'AuthFailure';
  }
}

class RpcFailure extends Error {
  constructor(message, type = '') {
    super(message || '调用失败');
    this.name = 'RpcFailure';
    this.type = type;
  }
}

const state = {
  token: '',
  connecting: false,
  connected: false,
  describe: null,
  status: { execute: false, blocked: null },
  q: [],
  pose: null,
  gripperOpening: 1,
  gripperWidth: null,
  gripperMeasured: false,
  protectiveStop: false,
  fault: null,
  armed: false,
  arming: false,
  homing: false,
  armGeneration: 0,
  mode: 'cartesian',
  frame: 'world',
  selectedJoint: 0,
  jointLimits: null,
  goal: null,
  qGoal: null,
  goalGripper: null,
  servoResponse: null,
  controlBusy: false,
  stateBusy: false,
  lastControlAt: 0,
  lastStateAt: 0,
  lastStatusAt: 0,
  hadMotion: false,
  velocity: zeroVelocity(),
  deadmanActive: false,
  requireRelease: false,
  refuseUntil: 0,
  lastErrorAt: 0,
  lastErrorText: '',
  pad: { connected: false, id: '', blocked: false },
  jointRows: [],
  jointReadoutValues: [],
  stateTimer: null,
  controlTimer: null,
  reconnectTimer: null,
  refreshPending: false,
  tokenModalOpen: false,
  lastMotionInput: { deadman: false },
  speedPct: 35,
  stepM: 0.03,
  stepping: false,
  detecting: false,
  recovering: false,
  eeMarker: false,
  depthAll: false,
};

const input = {
  keys: new Set(),
  padPrev: [],
  pad: null,
  virtual: {
    move: { x: 0, y: 0, active: false },
    rot: { x: 0, y: 0, active: false },
    zUp: false,
    zDown: false,
    rollNeg: false,
    rollPos: false,
    joint: { index: -1, dir: 0, active: false },
  },
};

const resetVirtualControls = [];
const cameraView = { key: '', entries: [] };

/* ------------------------------------------------------------------ RPC */
function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  return headers;
}

function base64Bytes(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function reshape(values, shape) {
  if (!shape.length) return values[0];
  if (shape.length === 1) return values;
  const [count, ...rest] = shape;
  const stride = rest.reduce((product, size) => product * size, 1);
  const out = [];
  for (let i = 0; i < count; i += 1) out.push(reshape(values.slice(i * stride, (i + 1) * stride), rest));
  return out;
}

function decodeNumpy(value) {
  if (Array.isArray(value)) return value.map(decodeNumpy);
  if (value && typeof value === 'object') {
    if (typeof value.__ndarray__ === 'string') {
      const bytes = base64Bytes(value.__ndarray__);
      const shape = Array.isArray(value.shape) ? value.shape : [];
      const dtype = String(value.dtype || 'float64').replace(/^[<>|=]/, '');
      const sizes = {
        float64: 8, float32: 4, int64: 8, uint64: 8, int32: 4, uint32: 4,
        int16: 2, uint16: 2, int8: 1, uint8: 1, bool: 1,
      };
      const size = sizes[dtype] || 1;
      const count = Math.floor(bytes.byteLength / size);
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const flat = new Array(count);
      for (let i = 0; i < count; i += 1) {
        const offset = i * size;
        switch (dtype) {
          case 'float64': flat[i] = view.getFloat64(offset, true); break;
          case 'float32': flat[i] = view.getFloat32(offset, true); break;
          case 'int64': flat[i] = Number(view.getBigInt64(offset, true)); break;
          case 'uint64': flat[i] = Number(view.getBigUint64(offset, true)); break;
          case 'int32': flat[i] = view.getInt32(offset, true); break;
          case 'uint32': flat[i] = view.getUint32(offset, true); break;
          case 'int16': flat[i] = view.getInt16(offset, true); break;
          case 'uint16': flat[i] = view.getUint16(offset, true); break;
          case 'bool': case 'uint8': flat[i] = bytes[offset] !== 0; break;
          default: flat[i] = bytes[offset]; break;
        }
      }
      return reshape(flat, shape);
    }
    if ('__npscalar__' in value) return value.__npscalar__;
    const out = {};
    for (const [key, item] of Object.entries(value)) out[key] = decodeNumpy(item);
    return out;
  }
  return value;
}

async function callRpc(method, args = [], kwargs = {}, options = {}) {
  if (!state.token) throw new AuthFailure('尚未输入工作站令牌');
  const timeoutMs = options.timeoutMs || 15000;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let response;
    try {
      response = await fetch('/call', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ method, args, kwargs, session_id: null }),
        signal: controller.signal,
        cache: 'no-store',
      });
    } catch (error) {
      if (error && error.name === 'AbortError') {
        throw new RpcFailure(`${method} 超时（${Math.round(timeoutMs / 1000)} s）`, 'TimeoutError');
      }
      throw new RpcFailure(`无法连接工作站：${error.message || error}`, 'NetworkError');
    }
    if (response.status === 401) throw new AuthFailure('令牌缺失或无效');
    let payload;
    try {
      payload = await response.json();
    } catch (error) {
      throw new RpcFailure(`${method}: HTTP ${response.status}`, 'ProtocolError');
    }
    if (!response.ok) {
      throw new RpcFailure((payload && payload.error) || `${method}: HTTP ${response.status}`, payload?.type || '');
    }
    if (!payload || !payload.ok) {
      throw new RpcFailure((payload && payload.error) || `${method} 失败`, payload?.type || '');
    }
    return decodeNumpy(payload.result);
  } finally {
    clearTimeout(timer);
  }
}

/* ----------------------------------------------------------- pose math */
function identity4() {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

function flattenPose(value) {
  if (!Array.isArray(value)) return null;
  const rows = value.length === 4 && value.every((row) => Array.isArray(row) && row.length === 4)
    ? value.flat(Infinity)
    : value;
  if (rows.length !== 16) return null;
  const flat = rows.map(Number);
  return flat.every(Number.isFinite) ? flat : null;
}

function poseToRows(flat) {
  return [flat.slice(0, 4), flat.slice(4, 8), flat.slice(8, 12), flat.slice(12, 16)];
}

function mat4Mul(a, b) {
  const out = new Array(16);
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      let total = 0;
      for (let k = 0; k < 4; k += 1) total += a[r * 4 + k] * b[k * 4 + c];
      out[r * 4 + c] = total;
    }
  }
  return out;
}

function rotVec4(rx, ry, rz) {
  const theta = Math.hypot(rx, ry, rz);
  if (theta < 1e-12) return identity4();
  const x = rx / theta;
  const y = ry / theta;
  const z = rz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const t = 1 - c;
  return [
    t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0,
    0, 0, 0, 1,
  ];
}

function applyPoseRotation(pose, vector) {
  return [
    pose[0] * vector[0] + pose[1] * vector[1] + pose[2] * vector[2],
    pose[4] * vector[0] + pose[5] * vector[1] + pose[6] * vector[2],
    pose[8] * vector[0] + pose[9] * vector[1] + pose[10] * vector[2],
  ];
}

function translatePose(pose, delta) {
  const out = pose.slice();
  out[3] += delta[0];
  out[7] += delta[1];
  out[11] += delta[2];
  return out;
}

function rotatePose(pose, rotation, frame) {
  const delta = rotVec4(rotation[0], rotation[1], rotation[2]);
  const full = frame === 'tool' ? mat4Mul(pose, delta) : mat4Mul(delta, pose);
  const out = pose.slice();
  out[0] = full[0]; out[1] = full[1]; out[2] = full[2];
  out[4] = full[4]; out[5] = full[5]; out[6] = full[6];
  out[8] = full[8]; out[9] = full[9]; out[10] = full[10];
  return out;
}

function poseRpyDegrees(pose) {
  const pitch = Math.asin(clamp(-pose[8], -1, 1));
  const roll = Math.atan2(pose[9], pose[10]);
  const yaw = Math.atan2(pose[4], pose[0]);
  const scale = 180 / Math.PI;
  return [roll * scale, pitch * scale, yaw * scale];
}

/* --------------------------------------------------------------- messages */
function setMessage(text, kind = '') {
  const element = $('msg');
  if (!element) return;
  element.textContent = text || '';
  element.className = kind || '';
}

function setBanner(text, kind = 'info') {
  const banner = $('banner');
  if (!banner) return;
  if (!text) {
    banner.hidden = true;
    banner.textContent = '';
    return;
  }
  banner.hidden = false;
  banner.className = `banner ${kind}`;
  banner.textContent = text;
}

function setChip(id, text, className = '') {
  const element = $(id);
  if (!element) return;
  element.textContent = text;
  element.className = `chip ${className}`.trim();
}

/* ---------------------------------------------------------------- cameras */
function decodeImage(blob) {
  if ('createImageBitmap' in window) {
    return createImageBitmap(blob);
  }
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('图像解码失败'));
    };
    image.src = url;
  });
}

const VIEW_MODES = ['rgb', 'depth', 'side', 'blend'];
const VIEW_LABELS = { rgb: 'RGB', depth: '深度', side: '并排', blend: '叠加' };

function closeImage(image) {
  if (image && typeof image.close === 'function') image.close();
}

/* Draw one decoded frame onto a canvas, optionally blending a second (depth) frame on top. */
function paintCanvas(canvas, context, image, blendImage = null) {
  const width = image.width || image.naturalWidth || 0;
  const height = image.height || image.naturalHeight || 0;
  if (!width || !height) return false;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  context.globalAlpha = 1;
  context.drawImage(image, 0, 0, width, height);
  if (blendImage) {
    context.globalAlpha = 0.5;
    context.drawImage(blendImage, 0, 0, width, height);
    context.globalAlpha = 1;
  }
  return true;
}

function drawFrames(entry, rgb, depth) {
  const mode = entry.view;
  if (mode === 'depth') {
    if (depth && paintCanvas(entry.canvas, entry.context, depth)) drawOverlay(entry, entry.canvas, entry.context);
  } else if (mode === 'blend') {
    if (rgb && paintCanvas(entry.canvas, entry.context, rgb, depth)) drawOverlay(entry, entry.canvas, entry.context);
  } else {
    if (rgb && paintCanvas(entry.canvas, entry.context, rgb)) drawOverlay(entry, entry.canvas, entry.context);
    if (mode === 'side' && depth && paintCanvas(entry.depthCanvas, entry.depthContext, depth)) {
      drawOverlay(entry, entry.depthCanvas, entry.depthContext);
    }
  }
  closeImage(rgb);
}

/* Project a world point (m) onto an entry's served frame, in canvas pixels; null if behind/unknown. */
function projectWorld(entry, point, canvas = entry.canvas) {
  const model = entry.model;
  if (!model || !model.K || !model.T_world_optical || !canvas.width) return null;
  const T = model.T_world_optical;
  const d = [point[0] - T[0][3], point[1] - T[1][3], point[2] - T[2][3]];
  // inverse rotation = transpose
  const x = T[0][0] * d[0] + T[1][0] * d[1] + T[2][0] * d[2];
  const y = T[0][1] * d[0] + T[1][1] * d[1] + T[2][1] * d[2];
  const z = T[0][2] * d[0] + T[1][2] * d[1] + T[2][2] * d[2];
  if (!(z > 0.02)) return null;
  const K = model.K;
  const scale = canvas.width / model.width;
  const u = (K[0][0] * x / z + K[0][2]) * scale;
  const v = (K[1][1] * y / z + K[1][2]) * scale;
  if (u < -50 || v < -50 || u > canvas.width + 50 || v > canvas.height + 50) return null;
  return [u, v];
}

function drawMarker(context, u, v, label, color, scale) {
  const r = 7 * scale;
  context.save();
  context.lineWidth = 2 * scale;
  context.strokeStyle = '#ffffff';
  context.beginPath();
  context.arc(u, v, r + 1.5 * scale, 0, Math.PI * 2);
  context.stroke();
  context.strokeStyle = color;
  context.beginPath();
  context.arc(u, v, r, 0, Math.PI * 2);
  context.moveTo(u - r * 1.8, v); context.lineTo(u - r * 0.5, v);
  context.moveTo(u + r * 0.5, v); context.lineTo(u + r * 1.8, v);
  context.moveTo(u, v - r * 1.8); context.lineTo(u, v - r * 0.5);
  context.moveTo(u, v + r * 0.5); context.lineTo(u, v + r * 1.8);
  context.stroke();
  if (label) {
    context.font = `${Math.round(12 * scale)}px system-ui, sans-serif`;
    const width = context.measureText(label).width + 10 * scale;
    const height = 18 * scale;
    const x = u + r * 1.6;
    const y = v - r * 1.6 - height;
    context.fillStyle = 'rgba(255,255,255,0.92)';
    context.strokeStyle = color;
    context.lineWidth = 1 * scale;
    context.beginPath();
    if (typeof context.roundRect === 'function') context.roundRect(x, y, width, height, 4 * scale);
    else context.rect(x, y, width, height);
    context.fill();
    context.stroke();
    context.fillStyle = '#1d2127';
    context.fillText(label, x + 5 * scale, y + height - 5 * scale);
  }
  context.restore();
}

function drawOverlay(entry, canvas, context) {
  const scale = Math.max(1, canvas.width / 640);
  for (const mark of entry.marks || []) {
    const pixel = projectWorld(entry, mark.world, canvas);
    if (pixel) drawMarker(context, pixel[0], pixel[1], mark.label, mark.color, scale);
  }
  if (state.eeMarker && state.pose) {
    const pixel = projectWorld(entry, [state.pose[3], state.pose[7], state.pose[11]], canvas);
    if (pixel) drawMarker(context, pixel[0], pixel[1], '末端', '#2e6edc', scale);
  }
}

async function fetchCameraModel(entry) {
  try {
    const response = await fetch(`/ui/camera_model?camera=${encodeURIComponent(entry.camera.name)}`,
      { headers: authHeaders(), cache: 'no-store' });
    if (!response.ok) return null;
    entry.model = await response.json();
    entry.modelAt = performance.now();
    for (const mode of ['depth', 'side', 'blend']) {
      if (entry.viewButtons[mode]) entry.viewButtons[mode].disabled = !entry.model.depth;
    }
    if (!entry.model.depth && entry.view !== 'rgb') setTileView(entry, 'rgb');
    else if (entry.model.depth && !entry.userView && entry.view === 'rgb') setTileView(entry, 'side');
    return entry.model;
  } catch (error) {
    return null;
  }
}

function setTileView(entry, view) {
  const allowed = VIEW_MODES.includes(view) && (view === 'rgb' || !entry.model || entry.model.depth);
  entry.view = allowed ? view : 'rgb';
  for (const [mode, button] of Object.entries(entry.viewButtons)) button.classList.toggle('on', mode === entry.view);
  entry.legend.hidden = entry.view === 'rgb';
  entry.depthPane.hidden = entry.view !== 'side';
  entry.tile.classList.toggle('side-view', entry.view === 'side');
  const wide = cameraView.entries.some((item) => item.view === 'side');
  $('cameras')?.classList.toggle('wide', wide);
  const capable = cameraView.entries.filter((item) => item.model && item.model.depth);
  state.depthAll = capable.length > 0 && capable.every((item) => item.view === 'side');
  const button = $('btn-depth');
  if (button) {
    button.setAttribute('aria-pressed', state.depthAll ? 'true' : 'false');
    button.classList.toggle('on', state.depthAll);
  }
}

async function fetchFrame(entry, kind, width, signal) {
  const url = `/ui/frame?camera=${encodeURIComponent(entry.camera.name)}&kind=${kind}&width=${width}&t=${Date.now()}`;
  const response = await fetch(url, { headers: authHeaders(), cache: 'no-store', signal });
  if (response.status === 401) throw new AuthFailure('令牌缺失或无效');
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      if (payload && payload.error) message = payload.error;
    } catch (error) { /* keep the status text */ }
    throw new Error(message);
  }
  if (kind === 'depth') {
    const near = Number(response.headers.get('X-Depth-Near-M'));
    const far = Number(response.headers.get('X-Depth-Far-M'));
    if (Number.isFinite(near) && Number.isFinite(far)) {
      entry.legendNear.textContent = `${near.toFixed(2)} m`;
      entry.legendFar.textContent = `${far.toFixed(2)} m`;
    }
  }
  return decodeImage(await response.blob());
}

async function cameraLoop(entry) {
  const controller = new AbortController();
  entry.controller = controller;
  let lastStarted = 0;
  let smoothedFps = 0;
  const tick = async () => {
    if (controller.signal.aborted) {
      releaseCameraController(entry, controller);
      return;
    }
    if (document.visibilityState !== 'visible') {
      setTimeout(tick, 350);
      return;
    }
    const started = performance.now();
    try {
      const dot = Math.min(window.devicePixelRatio || 1, 1.5);
      const mode = entry.view;
      const paneWidth = mode === 'side' ? entry.viewport.clientWidth / 2 : entry.viewport.clientWidth;
      const width = clamp(Math.round((paneWidth || 640) * dot), 320, 960);
      const wantRgb = mode !== 'depth';
      const wantDepth = mode !== 'rgb';
      // Depth (network stereo on some stations, a few fps) refreshes on its own schedule, so a
      // slow depth source never holds the colour stream back; the newest depth frame is reused.
      let depthJob = null;
      if (wantDepth && !entry.depthInflight) {
        entry.depthInflight = true;
        depthJob = fetchFrame(entry, 'depth', width, controller.signal).then((image) => {
          closeImage(entry.lastDepth);
          entry.lastDepth = image;
          entry.depthError = '';
        }, (error) => {
          if (error instanceof AuthFailure) throw error;
          entry.depthError = error.message || String(error);
        }).finally(() => { entry.depthInflight = false; });
      }
      if (!wantDepth && entry.lastDepth) {
        closeImage(entry.lastDepth);
        entry.lastDepth = null;
      }
      const rgb = wantRgb ? await fetchFrame(entry, 'rgb', width, controller.signal) : null;
      if (!wantRgb && depthJob) await depthJob;
      else if (!wantRgb) await sleep(60);
      if (mode === 'depth' && !entry.lastDepth && entry.depthError) throw new Error(`深度不可用：${entry.depthError}`);
      entry.depthNote.hidden = !(wantDepth && entry.depthError);
      entry.depthNote.textContent = entry.depthError ? `深度暂不可用：${entry.depthError}` : '';
      const depth = wantDepth ? entry.lastDepth : null;
      if ((!entry.model || !entry.model.depth) && performance.now() - (entry.modelAt || 0) > 5000) {
        entry.modelAt = performance.now();
        void fetchCameraModel(entry);
      }
      if (entry.model && entry.model.source === 'eye_in_hand'
          && (state.eeMarker || (entry.marks && entry.marks.length))
          && performance.now() - (entry.modelAt || 0) > 1000) {
        void fetchCameraModel(entry);
      }
      if (controller.signal.aborted) {
        closeImage(rgb);
        releaseCameraController(entry, controller);
        return;
      }
      drawFrames(entry, rgb, depth);
      entry.placeholder.hidden = true;
      if (lastStarted) {
        const fps = 1000 / Math.max(1, started - lastStarted);
        smoothedFps = smoothedFps ? smoothedFps * 0.8 + fps * 0.2 : fps;
        entry.fps.textContent = `${smoothedFps.toFixed(1)} fps`;
      }
      lastStarted = started;
      setTimeout(tick, Math.max(15, 90 - (performance.now() - started)));
    } catch (error) {
      if (controller.signal.aborted || error.name === 'AbortError') {
        releaseCameraController(entry, controller);
        return;
      }
      if (error instanceof AuthFailure) {
        releaseCameraController(entry, controller);
        handleAuthFailure(error);
        return;
      }
      entry.placeholder.hidden = false;
      entry.placeholder.textContent = `画面不可用：${error.message || error}`;
      entry.fps.textContent = '离线';
      setTimeout(tick, 1200);
    }
  };
  await tick();
}

function stopCameraLoops() {
  for (const entry of cameraView.entries) {
    if (entry.controller) entry.controller.abort();
    entry.controller = null;
  }
}

function releaseCameraController(entry, controller) {
  if (entry.controller === controller) entry.controller = null;
}

function startCameraLoops() {
  if (!state.connected) return;
  for (const entry of cameraView.entries) {
    if (!entry.controller) void cameraLoop(entry);
  }
}

function ensureCameras(cameras) {
  const normalized = Array.isArray(cameras) ? cameras : [];
  const key = JSON.stringify(normalized.map((camera) => [camera.name, camera.role]));
  const container = $('cameras');
  if (cameraView.key === key && cameraView.entries.length) {
    for (const entry of cameraView.entries) void fetchCameraModel(entry);
    startCameraLoops();
    return;
  }
  stopCameraLoops();
  cameraView.key = '';
  cameraView.entries = [];
  container.replaceChildren();
  if (!normalized.length) {
    const empty = document.createElement('div');
    empty.className = 'cameras-empty';
    empty.textContent = '此工作站未配置相机';
    container.appendChild(empty);
    cameraView.key = key;
    return;
  }
  const roles = state.describe?.camera_roles || {};
  for (const camera of normalized) {
    let role = String(camera.role || 'scene').toUpperCase();
    if (roles.scene === camera.name) role = 'SCENE';
    if (roles.wrist === camera.name) role = 'WRIST';
    const tile = document.createElement('article');
    tile.className = 'camera-tile';
    const viewport = document.createElement('div');
    viewport.className = 'viewport';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('aria-label', `${camera.name} 相机画面`);
    const placeholder = document.createElement('div');
    placeholder.className = 'cam-placeholder';
    placeholder.textContent = '等待画面…';
    const mainPane = document.createElement('div');
    mainPane.className = 'pane';
    mainPane.append(canvas, placeholder);
    const depthPane = document.createElement('div');
    depthPane.className = 'pane depth-pane';
    depthPane.hidden = true;
    const depthCanvas = document.createElement('canvas');
    depthCanvas.setAttribute('aria-label', `${camera.name} 深度画面`);
    const depthTag = document.createElement('span');
    depthTag.className = 'pane-tag';
    depthTag.textContent = 'DEPTH';
    const depthNote = document.createElement('div');
    depthNote.className = 'cam-placeholder depth-note';
    depthNote.hidden = true;
    depthPane.append(depthCanvas, depthTag, depthNote);
    viewport.append(mainPane, depthPane);
    const overlay = document.createElement('div');
    overlay.className = 'cam-overlay';
    const roleBadge = document.createElement('span');
    roleBadge.className = `cam-role ${String(camera.role || '').toLowerCase()}`;
    roleBadge.textContent = role;
    const nameBadge = document.createElement('span');
    nameBadge.className = 'cam-name';
    nameBadge.textContent = camera.name;
    const fpsBadge = document.createElement('span');
    fpsBadge.className = 'cam-fps';
    fpsBadge.textContent = '—';
    overlay.append(roleBadge, nameBadge, fpsBadge);
    const viewToggle = document.createElement('div');
    viewToggle.className = 'segmented small cam-view';
    viewToggle.setAttribute('role', 'group');
    viewToggle.setAttribute('aria-label', `${camera.name} 画面类型`);
    const viewButtons = {};
    for (const mode of VIEW_MODES) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = mode === 'rgb' ? 'seg on' : 'seg';
      button.textContent = VIEW_LABELS[mode];
      viewButtons[mode] = button;
      viewToggle.appendChild(button);
    }
    const legend = document.createElement('div');
    legend.className = 'cam-legend';
    legend.hidden = true;
    const legendNear = document.createElement('span');
    legendNear.textContent = '近';
    const legendBar = document.createElement('i');
    const legendFar = document.createElement('span');
    legendFar.textContent = '远';
    legend.append(legendNear, legendBar, legendFar);
    const expand = document.createElement('button');
    expand.className = 'cam-expand';
    expand.type = 'button';
    expand.title = '全屏';
    expand.setAttribute('aria-label', `${camera.name} 全屏`);
    expand.textContent = '⤢';
    const toggleFullscreen = () => {
      if (document.fullscreenElement === tile) {
        document.exitFullscreen().catch(() => {});
      } else {
        tile.requestFullscreen().catch(() => {});
      }
    };
    expand.addEventListener('click', toggleFullscreen);
    canvas.addEventListener('dblclick', toggleFullscreen);
    depthCanvas.addEventListener('dblclick', toggleFullscreen);
    tile.append(viewport, overlay, viewToggle, legend, expand);
    container.appendChild(tile);
    const entry = {
      camera, tile, canvas, context: canvas.getContext('2d'), placeholder, fps: fpsBadge, controller: null,
      viewport, depthPane, depthCanvas, depthContext: depthCanvas.getContext('2d'), depthNote, userView: false,
      view: 'rgb', model: null, modelAt: 0, marks: [], viewButtons, legend, legendNear, legendFar,
    };
    for (const [mode, button] of Object.entries(viewButtons)) {
      button.addEventListener('click', () => {
        entry.userView = true;
        setTileView(entry, mode);
      });
    }
    cameraView.entries.push(entry);
    void fetchCameraModel(entry);
  }
  cameraView.key = key;
  startCameraLoops();
}

/* ------------------------------------------------------------- input state */
function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

function speedFraction() {
  return clamp(Number(state.speedPct) / 100, 0.01, 1);
}

function setSpeedPct(value) {
  state.speedPct = Math.round(clamp(Number(value) || 0, 5, 100));
  updateSpeedLabel();
}

/* rlinf-style track: thin line, accent fill, round knob; pointer drag and arrow keys. */
function setupSpeedTrack() {
  const track = $('speed');
  if (!track) return;
  const fromPointer = (event) => {
    const rect = track.getBoundingClientRect();
    const ratio = clamp((event.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    setSpeedPct(5 + ratio * 95);
  };
  let pointerId = null;
  track.addEventListener('pointerdown', (event) => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    event.preventDefault();
    pointerId = event.pointerId;
    try { track.setPointerCapture(pointerId); } catch (error) { /* ignore */ }
    track.classList.add('dragging');
    track.focus();
    fromPointer(event);
  });
  track.addEventListener('pointermove', (event) => {
    if (pointerId === null || event.pointerId !== pointerId) return;
    fromPointer(event);
  });
  const end = (event) => {
    if (pointerId === null || (event.pointerId !== undefined && event.pointerId !== pointerId)) return;
    pointerId = null;
    track.classList.remove('dragging');
  };
  track.addEventListener('pointerup', end);
  track.addEventListener('pointercancel', end);
  track.addEventListener('lostpointercapture', end);
  track.addEventListener('keydown', (event) => {
    const steps = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 };
    if (event.code in steps || event.key in steps) {
      setSpeedPct(state.speedPct + (steps[event.key] ?? steps[event.code]));
    } else if (event.key === 'Home') {
      setSpeedPct(5);
    } else if (event.key === 'End') {
      setSpeedPct(100);
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  });
  for (const button of document.querySelectorAll('.speed-preset')) {
    button.addEventListener('click', () => setSpeedPct(Number(button.dataset.speed)));
  }
}

function speedSettings() {
  const pct = speedFraction();
  return {
    pct,
    linearSpeed: 0.015 + 0.225 * pct,
    angularSpeed: 0.05 + 1.05 * pct,
    jointRate: 0.04 + 0.76 * pct,
    linearAccel: 0.20 + 0.80 * pct,
    angularAccel: 0.80 + 2.20 * pct,
    jointAccel: 0.50 + 2.00 * pct,
    maxJointSpeed: 0.20 + 1.10 * pct,
    maxJointAccel: 0.80 + 3.20 * pct,
  };
}

function updateSpeedLabel() {
  const settings = speedSettings();
  const track = $('speed');
  if (track) {
    const ratio = (state.speedPct - 5) / 95;
    track.style.setProperty('--ratio', `${(ratio * 100).toFixed(2)}%`);
    track.setAttribute('aria-valuenow', String(state.speedPct));
    track.setAttribute('aria-valuetext', `${state.speedPct}%`);
  }
  for (const button of document.querySelectorAll('.speed-preset')) {
    button.classList.toggle('on', Number(button.dataset.speed) === state.speedPct);
  }
  const output = $('speed-out');
  if (output) {
    output.textContent = `${Math.round(settings.pct * 100)}% · ${settings.linearSpeed.toFixed(2)} m/s`;
    output.title = `线速度 ${settings.linearSpeed.toFixed(2)} m/s，角速度 ${settings.angularSpeed.toFixed(2)} rad/s；`
      + `加速度上限 ${settings.linearAccel.toFixed(2)} m/s² / ${settings.angularAccel.toFixed(2)} rad/s²`;
  }
}

function resetInputState(requireRelease = true, preserveMotion = false) {
  input.keys.clear();
  for (const reset of resetVirtualControls) reset();
  input.virtual.joint = { index: -1, dir: 0, active: false };
  input.pad = null;
  input.padPrev = [];
  if (!preserveMotion) {
    state.hadMotion = false;
    state.velocity = zeroVelocity();
  }
  state.deadmanActive = false;
  if (requireRelease) state.requireRelease = true;
  const chip = $('chip-deadman');
  if (chip) chip.classList.remove('active');
}

function clearInputs(options = {}) {
  const preserveMotion = options.preserveMotion !== false && state.armed && state.hadMotion;
  resetInputState(true, preserveMotion);
  input.virtual.zUp = false;
  input.virtual.zDown = false;
  input.virtual.rollNeg = false;
  input.virtual.rollPos = false;
  if (state.armed) void controlTick();
}

function setupDirectionalPad(prefix, role) {
  const active = { up: false, down: false, left: false, right: false };
  const target = role === 'move' ? input.virtual.move : input.virtual.rot;
  const apply = () => {
    target.x = (active.right ? 1 : 0) - (active.left ? 1 : 0);
    target.y = (active.up ? 1 : 0) - (active.down ? 1 : 0);
    target.active = active.up || active.down || active.left || active.right;
  };
  for (const direction of ['up', 'down', 'left', 'right']) {
    const button = $(`btn-${prefix}-${direction}`);
    if (!button) continue;
    bindHoldButton(button, (pressed) => {
      active[direction] = pressed;
      apply();
    });
  }
  resetVirtualControls.push(() => {
    active.up = false;
    active.down = false;
    active.left = false;
    active.right = false;
    apply();
  });
}

function bindHoldButton(element, onChange) {
  let active = false;
  let pointerId = null;
  const set = (value) => {
    if (active === value) return;
    active = value;
    element.classList.toggle('active', value);
    onChange(value);
  };
  element.addEventListener('pointerdown', (event) => {
    if (element.disabled) return;
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    event.preventDefault();
    pointerId = event.pointerId;
    try { element.setPointerCapture(pointerId); } catch (error) { /* ignore */ }
    set(true);
  });
  const end = (event) => {
    if (pointerId === null || (event.pointerId !== undefined && event.pointerId !== pointerId)) return;
    pointerId = null;
    set(false);
  };
  element.addEventListener('pointerup', end);
  element.addEventListener('pointercancel', end);
  element.addEventListener('lostpointercapture', end);
  element.addEventListener('blur', () => set(false));
  element.addEventListener('contextmenu', (event) => event.preventDefault());
  const reset = () => {
    pointerId = null;
    set(false);
  };
  resetVirtualControls.push(reset);
  return reset;
}

function keyboardSource() {
  const keys = input.keys;
  if (!keys.has('Space')) return null;
  const value = (code) => (keys.has(code) ? 1 : 0);
  const vx = value('KeyW') - value('KeyS');
  // Station world = robot base: +X forward, +Y left, +Z up; right input is therefore -Y.
  const vy = value('KeyA') - value('KeyD');
  const vz = value('KeyR') - value('KeyF');
  const roll = value('KeyE') - value('KeyQ');
  // Positive pitch about +Y tips a forward-pointing tool down, so "up" is negative pitch.
  const pitch = value('ArrowDown') - value('ArrowUp');
  const yaw = value('ArrowLeft') - value('ArrowRight');
  return { deadman: true, vx, vy, vz, roll, pitch, yaw, jointAxis: vx };
}

function virtualSource() {
  const v = input.virtual;
  const moveActive = v.move.active;
  const rotActive = v.rot.active;
  const zActive = v.zUp || v.zDown;
  const rollActive = v.rollNeg || v.rollPos;
  const jointActive = v.joint.active;
  if (!moveActive && !rotActive && !zActive && !rollActive && !jointActive) return null;
  const jointAxis = (moveActive && state.mode === 'joint' ? v.move.y : 0)
    + (jointActive && v.joint.index === state.selectedJoint ? v.joint.dir : 0);
  return {
    deadman: true,
    vx: moveActive && state.mode === 'cartesian' ? v.move.y : 0,
    vy: moveActive && state.mode === 'cartesian' ? -v.move.x : 0,
    vz: (v.zUp ? 1 : 0) - (v.zDown ? 1 : 0),
    roll: (v.rollPos ? 1 : 0) - (v.rollNeg ? 1 : 0),
    pitch: rotActive && state.mode === 'cartesian' ? -v.rot.y : 0,
    yaw: rotActive && state.mode === 'cartesian' ? -v.rot.x : 0,
    jointAxis,
  };
}

function sampleInput() {
  const sources = [];
  const keyboard = keyboardSource();
  if (keyboard) sources.push(keyboard);
  if (input.pad && input.pad.deadman) sources.push(input.pad);
  const virtual = virtualSource();
  if (virtual) sources.push(virtual);
  let combined = {
    deadman: sources.length > 0,
    vx: 0, vy: 0, vz: 0, roll: 0, pitch: 0, yaw: 0, jointAxis: 0,
  };
  for (const source of sources) {
    combined.vx += source.vx || 0;
    combined.vy += source.vy || 0;
    combined.vz += source.vz || 0;
    combined.roll += source.roll || 0;
    combined.pitch += source.pitch || 0;
    combined.yaw += source.yaw || 0;
    combined.jointAxis += source.jointAxis || 0;
  }
  for (const key of ['vx', 'vy', 'vz', 'roll', 'pitch', 'yaw', 'jointAxis']) {
    combined[key] = clamp(combined[key], -1, 1);
  }
  if (state.requireRelease) {
    if (combined.deadman) {
      return { deadman: false, vx: 0, vy: 0, vz: 0, roll: 0, pitch: 0, yaw: 0, jointAxis: 0 };
    }
    state.requireRelease = false;
  }
  return combined;
}

function inputHasMotion(sample) {
  if (!sample || !sample.deadman) return false;
  if (state.mode === 'joint') return Math.abs(sample.jointAxis) > 1e-3;
  return Math.abs(sample.vx) + Math.abs(sample.vy) + Math.abs(sample.vz)
    + Math.abs(sample.roll) + Math.abs(sample.pitch) + Math.abs(sample.yaw) > 1e-3;
}

function setPadBlocked() {
  if (state.pad.blocked) return;
  state.pad = { connected: false, id: '', blocked: true };
}

function pollGamepad() {
  if (typeof navigator.getGamepads !== 'function') {
    setPadBlocked();
    return;
  }
  let pads;
  try {
    pads = Array.from(navigator.getGamepads() || []);
  } catch (error) {
    setPadBlocked();
    return;
  }
  let gamepad = null;
  for (const candidate of pads) {
    if (candidate && candidate.connected) {
      gamepad = candidate;
      break;
    }
  }
  if (!gamepad) {
    if (state.pad.connected) setPadConnection(false, '');
    input.padPrev = [];
    input.pad = null;
    return;
  }
  if (!state.pad.connected || state.pad.id !== gamepad.id) setPadConnection(true, gamepad.id);
  const buttons = gamepad.buttons || [];
  const pressed = {};
  for (let index = 0; index < buttons.length; index += 1) {
    const button = buttons[index];
    pressed[index] = !!(button && (button.pressed || button.value > 0.5));
  }
  const edge = (index) => !!pressed[index] && !input.padPrev[index];
  if (edge(5)) toggleGripper();
  if (edge(0)) void setGripper(1.0);
  if (edge(1)) void setGripper(0.0);
  if (edge(2)) void stopAll();
  if (state.mode === 'joint' && state.q.length) {
    if (edge(14)) selectJoint((state.selectedJoint + state.q.length - 1) % state.q.length);
    if (edge(15)) selectJoint((state.selectedJoint + 1) % state.q.length);
  }
  input.padPrev = pressed;
  const axis = (index) => {
    const value = Number(gamepad.axes?.[index] || 0);
    return Math.abs(value) < 0.12 ? 0 : Math.sign(value) * ((Math.abs(value) - 0.12) / 0.88);
  };
  const trigger = (index) => {
    const value = Number(buttons[index]?.value || 0);
    return value < 0.08 ? 0 : (value - 0.08) / 0.92;
  };
  const lx = axis(0);
  const ly = axis(1);
  const rx = axis(2);
  const ry = axis(3);
  const lt = trigger(6);
  const rt = trigger(7);
  const dpadLeft = !!pressed[14];
  const dpadRight = !!pressed[15];
  const dpadUp = !!pressed[12];
  const dpadDown = !!pressed[13];
  const deadman = !!pressed[4];
  input.pad = {
    connected: true,
    id: gamepad.id,
    deadman,
    vx: -ly,
    vy: -lx,
    vz: clamp(rt - lt + (dpadUp ? 1 : 0) - (dpadDown ? 1 : 0), -1, 1),
    roll: state.mode === 'cartesian' ? (dpadRight ? 1 : 0) - (dpadLeft ? 1 : 0) : 0,
    pitch: ry,
    yaw: -rx,
    jointAxis: -ly,
  };
}

function setPadConnection(connected, id) {
  const changed = state.pad.connected !== connected;
  state.pad = { connected, id: id || '', blocked: false };
  if (changed) {
    setMessage(connected ? `手柄已连接：${id}` : '手柄已断开，运动输入已清零', connected ? 'ok' : 'warn');
    if (!connected) {
      input.pad = null;
      input.padPrev = [];
      state.requireRelease = true;
    }
  }
}

/* --------------------------------------------------------------- UI build */
function buildJointRows() {
  const container = $('joint-list');
  if (!container) return;
  container.replaceChildren();
  state.jointRows = [];
  const names = Array.isArray(state.describe?.joint_names) && state.describe.joint_names.length
    ? state.describe.joint_names
    : Array.from({ length: state.describe?.dof || 6 }, (_, index) => `joint_${index + 1}`);
  state.jointRowsKey = JSON.stringify(names);
  for (let index = 0; index < names.length; index += 1) {
    const row = document.createElement('div');
    row.className = 'joint-row';
    const name = document.createElement('span');
    name.className = 'jname';
    name.textContent = names[index];
    const value = document.createElement('span');
    value.className = 'jval';
    value.textContent = '—';
    const minus = document.createElement('button');
    minus.className = 'btn jbtn';
    minus.type = 'button';
    minus.textContent = '−';
    minus.setAttribute('aria-label', `${names[index]} 负向`);
    const plus = document.createElement('button');
    plus.className = 'btn jbtn';
    plus.type = 'button';
    plus.textContent = '+';
    plus.setAttribute('aria-label', `${names[index]} 正向`);
    row.addEventListener('click', () => selectJoint(index));
    bindHoldButton(minus, (active) => {
      if (active) {
        selectJoint(index);
        input.virtual.joint = { index, dir: -1, active: true };
      } else if (input.virtual.joint.index === index && input.virtual.joint.dir === -1) {
        input.virtual.joint.active = false;
      }
    });
    bindHoldButton(plus, (active) => {
      if (active) {
        selectJoint(index);
        input.virtual.joint = { index, dir: 1, active: true };
      } else if (input.virtual.joint.index === index && input.virtual.joint.dir === 1) {
        input.virtual.joint.active = false;
      }
    });
    row.append(name, value, minus, plus);
    container.appendChild(row);
    state.jointRows.push({ row, value, minus, plus, name: names[index] });
  }
}

function buildJointReadout() {
  const container = $('joints-readout');
  if (!container) return;
  container.replaceChildren();
  state.jointReadoutValues = [];
  const names = state.jointRows.length
    ? state.jointRows.map((row) => row.name)
    : Array.from({ length: state.describe?.dof || 6 }, (_, index) => `joint_${index + 1}`);
  state.jointReadoutKey = JSON.stringify(names);
  for (const name of names) {
    const line = document.createElement('div');
    line.className = 'jv';
    const label = document.createElement('span');
    label.textContent = name;
    const value = document.createElement('b');
    value.textContent = '—';
    line.append(label, value);
    container.appendChild(line);
    state.jointReadoutValues.push(value);
  }
}

function selectJoint(index) {
  if (!state.q.length && !state.jointRows.length) return;
  const count = state.jointRows.length || state.q.length;
  if (!count) return;
  const next = clamp(index, 0, count - 1);
  if (next !== state.selectedJoint) state.velocity.joint = 0;
  state.selectedJoint = next;
  const selectedName = $('joint-selected-name');
  if (selectedName) selectedName.textContent = state.jointRows[state.selectedJoint]?.name || `joint_${state.selectedJoint + 1}`;
  for (let i = 0; i < state.jointRows.length; i += 1) {
    state.jointRows[i].row.classList.toggle('selected', i === state.selectedJoint);
  }
}

function setupFromDescribe() {
  const description = state.describe || {};
  const robotLine = $('robot-line');
  if (robotLine) {
    const parts = [description.robot_id || description.robot || 'robot', description.robot,
      description.backend, `${description.dof || 0} 轴`].filter(Boolean);
    robotLine.textContent = parts.join(' · ');
  }
  const controlSite = $('control-site-text');
  if (controlSite) controlSite.textContent = description.control_site || '未提供';
  const poseTargets = description.servo ? !!description.servo.pose_targets : true;
  if (!poseTargets) {
    state.mode = 'joint';
  }
  const cartesianButton = $('btn-mode-cartesian');
  if (cartesianButton) {
    cartesianButton.disabled = !poseTargets;
    cartesianButton.title = poseTargets ? '' : '此机器人后端不支持流式位姿目标（IK 不能在伺服流中运行）';
  }
  const names = Array.isArray(description.joint_names) && description.joint_names.length
    ? description.joint_names
    : Array.from({ length: description.dof || 6 }, (_, index) => `joint_${index + 1}`);
  const jointsKey = JSON.stringify(names);
  if (state.jointRowsKey !== jointsKey) {
    buildJointRows();
    buildJointReadout();
  }
  selectJoint(state.selectedJoint);
  ensureCameras(description.cameras);
  updateModeUi();
}

function updateModeUi() {
  const cartesian = state.mode === 'cartesian';
  $('btn-mode-cartesian')?.classList.toggle('on', cartesian);
  $('btn-mode-joint')?.classList.toggle('on', !cartesian);
  if ($('cartesian-controls')) $('cartesian-controls').hidden = !cartesian;
  if ($('joint-controls')) $('joint-controls').hidden = cartesian;
  if ($('btn-frame-world')) $('btn-frame-world').classList.toggle('on', state.frame === 'world');
  if ($('btn-frame-tool')) $('btn-frame-tool').classList.toggle('on', state.frame === 'tool');
}

/* ---------------------------------------------------------- state display */
function updateReadouts() {
  const pose = state.pose;
  const setText = (id, text) => { const element = $(id); if (element) element.textContent = text; };
  if (pose) {
    const mm = (value) => (value * 1000).toFixed(0);
    const [roll, pitch, yaw] = poseRpyDegrees(pose);
    setText('readout-pos', `X ${mm(pose[3])}  Y ${mm(pose[7])}  Z ${mm(pose[11])}`);
    setText('readout-rpy', `${roll.toFixed(1)}  ${pitch.toFixed(1)}  ${yaw.toFixed(1)}`);
    setText('ee-xyz', `${(pose[3] * 1000).toFixed(1)}, ${(pose[7] * 1000).toFixed(1)}, ${(pose[11] * 1000).toFixed(1)}`);
    setText('ee-rpy', `${roll.toFixed(2)}, ${pitch.toFixed(2)}, ${yaw.toFixed(2)}`);
    setText('ee-axis', `${pose[2].toFixed(3)}, ${pose[6].toFixed(3)}, ${pose[10].toFixed(3)}`);
  } else {
    for (const id of ['readout-pos', 'readout-rpy', 'ee-xyz', 'ee-rpy', 'ee-axis']) setText(id, '—');
  }
  const opening = clamp(state.gripperOpening, 0, 1);
  if (state.gripperWidth !== null && state.gripperWidth !== undefined) {
    const suffix = state.gripperMeasured ? '' : '（命令）';
    setText('readout-grip', `${(state.gripperWidth * 1000).toFixed(1)} mm${suffix}`);
  } else {
    setText('readout-grip', '—');
  }
  setText('readout-open', `${Math.round(opening * 100)}%`);
  const bar = $('grip-bar');
  if (bar) bar.style.width = `${(opening * 100).toFixed(1)}%`;
  updateServoReadout();
  for (let index = 0; index < state.jointReadoutValues.length; index += 1) {
    const value = state.q[index];
    const text = Number.isFinite(value) ? value.toFixed(3) : '—';
    state.jointReadoutValues[index].textContent = text;
    if (state.jointRows[index]) state.jointRows[index].value.textContent = Number.isFinite(value) ? `${value.toFixed(3)} rad` : '—';
  }
}

function updateServoReadout() {
  const response = state.servoResponse;
  const readout = $('readout-servo');
  const stateText = $('servo-state-text');
  const tracking = $('tracking-text');
  if (!state.armed) {
    if (readout) readout.textContent = '未启动';
    if (stateText) stateText.textContent = state.homing ? '正在回 Home…' : '伺服未启动';
    if (tracking) tracking.textContent = '';
    return;
  }
  let text = '伺服运行';
  if (response?.holding) text = '保持中';
  if (readout) readout.textContent = text;
  if (stateText) stateText.textContent = state.homing ? '正在回 Home…' : `伺服已使能（${state.mode === 'joint' ? '关节' : '位姿'}）`;
  if (tracking) {
    const error = response && Number(response.tracking_rad);
    tracking.textContent = Number.isFinite(error) ? `跟踪误差 ${(error * 1000).toFixed(1)} mrad` : '';
  }
}

function updateUi() {
  const execute = !!state.status?.execute;
  const blocked = state.status?.blocked;
  const armFault = state.status?.arm_fault;
  const gripperFault = state.status?.gripper_fault;
  const description = state.describe;
  setChip('chip-conn', state.connected ? '已连接' : '未连接', state.connected ? 'ok' : 'bad');
  setChip('chip-exec', execute ? '可运动' : '只读', execute ? 'ok' : 'warn');
  setChip('chip-servo', state.armed ? '伺服已使能' : '伺服关闭', state.armed ? 'ok' : '');
  setChip('chip-mode', state.mode === 'joint' ? '关节模式' : '位姿模式', '');
  const armButton = $('btn-arm');
  const disarmButton = $('btn-disarm');
  if (armButton) {
    armButton.disabled = !state.connected || !execute || !!blocked || !!armFault || state.armed || state.arming || state.homing;
    armButton.textContent = state.arming ? '启动中…' : (state.armed ? '伺服已使能' : '使能伺服');
  }
  if (disarmButton) disarmButton.disabled = !state.armed && !state.servoResponse;
  const gripperButtons = ['btn-gripper-open', 'btn-gripper-close'];
  const hasGripper = !!description?.gripper;
  for (const id of gripperButtons) {
    const button = $(id);
    if (button) button.disabled = !state.connected || !hasGripper || !execute || state.homing;
  }
  const recoverButton = $('btn-recover');
  if (recoverButton) {
    recoverButton.disabled = !state.connected || !execute || state.homing || state.recovering;
    recoverButton.classList.toggle('primary', !!blocked || !!armFault);
  }
  const resetButton = $('btn-gripper-reset');
  if (resetButton) {
    resetButton.hidden = description?.gripper?.resettable === false;
    resetButton.disabled = !state.connected || !hasGripper || !execute || state.homing || state.recovering;
    resetButton.classList.toggle('primary', !!gripperFault);
  }
  const homeButton = $('btn-home');
  if (homeButton) homeButton.disabled = !state.connected || !description?.home_joints_rad || !execute || state.homing;
  const stopButton = $('btn-stop');
  if (stopButton) stopButton.disabled = !state.connected && !state.armed;
  const holdControls = ['btn-z-up', 'btn-z-down', 'btn-roll-ccw', 'btn-roll-cw'];
  for (const id of holdControls) {
    const button = $(id);
    if (button) button.disabled = !state.armed || !execute || state.mode !== 'cartesian';
  }
  for (const button of document.querySelectorAll('.step-btn')) {
    button.disabled = !state.connected || !execute || !!blocked || state.homing || state.stepping;
  }
  const detect = $('btn-detect');
  if (detect && !state.detecting) detect.disabled = !state.connected;
  const padControls = [
    'btn-move-up', 'btn-move-down', 'btn-move-left', 'btn-move-right',
    'btn-rot-up', 'btn-rot-down', 'btn-rot-left', 'btn-rot-right',
  ];
  for (const id of padControls) {
    const button = $(id);
    if (button) button.disabled = !state.armed || !execute || state.mode !== 'cartesian';
  }
  for (const jointRow of state.jointRows) {
    const disabled = !state.armed || !execute || state.mode !== 'joint';
    jointRow.minus.disabled = disabled;
    jointRow.plus.disabled = disabled;
  }
  if (blocked) {
    setBanner(`工作站已锁定：${blocked}。${armFault ? `${armFault}。` : ''}请在现场检查机械臂，确认安全后点「恢复控制」。`, 'bad');
  } else if (state.connected && !execute) {
    setBanner('工作站以只读模式启动（未加 --execute）：可以查看画面和状态，不能运动。', 'info');
  } else if (!state.connected) {
    setBanner('尚未连接工作站。请确认地址、网络和令牌。', 'warn');
  } else if (armFault) {
    setBanner(`机械臂不能运动：${armFault}。处理完后点「恢复控制」，不用重启服务。`, 'bad');
  } else if (gripperFault) {
    setBanner(`${gripperFault}。可点「复位夹爪」（手指会完整开合，夹着的物体会掉落）。`, 'warn');
  } else if (Object.keys(state.status?.camera_faults || {}).length) {
    const names = Object.keys(state.status.camera_faults).join('、');
    setBanner(`相机掉线：${names}。检查 USB 线，插好后会自动恢复（机械臂静止时）。`, 'warn');
  } else if (state.status?.contact?.blocked_direction) {
    setBanner('刚才碰到东西，已自动停下。请反方向退开 1 cm 以上；继续朝同一方向的指令会被拒绝。', 'warn');
  } else if (state.armed && Number(state.status?.contact?.ratio) >= 0.5) {
    setBanner(`正在受力：${state.status.contact.joint} 已到停止线的 ${Math.round(state.status.contact.ratio * 100)}%。`, 'warn');
  } else if (state.protectiveStop || state.fault) {
    setBanner(`机械臂报告${state.protectiveStop ? '保护停止' : '故障'}，不能运动。请现场检查。`, 'bad');
  } else if (description && description.servo && description.servo.pose_targets === false && state.mode === 'cartesian') {
    setBanner('此机器人后端不支持流式位姿目标，已切换到关节点动模式。', 'warn');
  } else {
    setBanner('', 'info');
  }
  if (!state.connected) {
    $('chip-deadman')?.classList.remove('active');
  }
  updateReadouts();
}

/* ------------------------------------------------------- station state */
function applyStationState(stationState) {
  if (!stationState) return;
  if (Array.isArray(stationState.q)) state.q = stationState.q.map(Number);
  const pose = stationState.T_world_control !== undefined ? flattenPose(stationState.T_world_control) : null;
  if (pose) state.pose = pose;
  if (Number.isFinite(Number(stationState.gripper))) state.gripperOpening = Number(stationState.gripper);
  if (stationState.gripper_width !== null && stationState.gripper_width !== undefined
      && Number.isFinite(Number(stationState.gripper_width))) {
    state.gripperWidth = Number(stationState.gripper_width);
  } else {
    state.gripperWidth = null;
  }
  state.gripperMeasured = !!stationState.gripper_measured;
  state.protectiveStop = !!stationState.protective_stop;
  state.fault = stationState.fault ?? null;
  if (!state.armed && !state.hadMotion && !state.deadmanActive) {
    if (state.pose) state.goal = state.pose.slice();
    if (state.q.length) state.qGoal = state.q.slice();
  }
  updateReadouts();
}

function applyStationStatus(status) {
  if (status) state.status = status;
  const blocked = state.status?.blocked;
  if ((blocked || state.status?.execute === false) && state.armed) {
    forceLocalDisarm(true);
    if (blocked) setMessage(`工作站已锁定：${blocked}`, 'bad');
  }
  updateUi();
}

async function readStationOnce() {
  const stationState = await callRpc('station.read', [], {}, { timeoutMs: 4000 });
  state.lastStateAt = performance.now();
  applyStationState(stationState);
  return stationState;
}

async function pollState(force = false) {
  if ((!state.connected && !force) || state.stateBusy) return;
  if (!state.token) return;
  if (document.visibilityState !== 'visible' && !force) return;
  state.stateBusy = true;
  try {
    const now = Date.now();
    const wantsStatus = force || now - state.lastStatusAt > 900;
    const [stationState, status] = await Promise.all([
      callRpc('station.read', [], {}, { timeoutMs: 4000 }),
      wantsStatus ? callRpc('station.status', [], {}, { timeoutMs: 4000 }) : Promise.resolve(null),
    ]);
    state.lastStateAt = performance.now();
    if (status) {
      state.lastStatusAt = now;
      state.status = status;
    }
    applyStationState(stationState);
    if (!state.connected) {
      state.connected = true;
      setMessage('已重新连接工作站', 'ok');
    }
    applyStationStatus(state.status);
  } catch (error) {
    if (error instanceof AuthFailure) {
      handleAuthFailure(error);
    } else if (error.type === 'NetworkError' || error.type === 'TimeoutError') {
      markDisconnected(error.message);
    } else {
      handleRpcError(error);
    }
  } finally {
    state.stateBusy = false;
  }
}

function refreshStateSoon() {
  if (state.refreshPending) return;
  state.refreshPending = true;
  setTimeout(() => {
    state.refreshPending = false;
    if (state.connected) void pollState();
  }, 60);
}

/* ------------------------------------------------------------ connection */
function openTokenModal(errorText = '') {
  state.tokenModalOpen = true;
  const modal = $('token-modal');
  if (!modal) return;
  modal.hidden = false;
  const error = $('token-error');
  if (error) error.textContent = errorText || '';
  const inputElement = $('token-input');
  if (inputElement) {
    inputElement.value = '';
    setTimeout(() => inputElement.focus(), 30);
  }
}

function closeTokenModal() {
  state.tokenModalOpen = false;
  const modal = $('token-modal');
  if (modal) modal.hidden = true;
  const inputElement = $('token-input');
  if (inputElement) inputElement.value = '';
}

function scheduleReconnect() {
  if (state.reconnectTimer || !state.token) return;
  state.reconnectTimer = setTimeout(() => {
    state.reconnectTimer = null;
    if (!state.connected && state.token && !state.tokenModalOpen) void connect({ reconnect: true });
  }, 2500);
}

function markDisconnected(reason) {
  if (!state.connected && !state.armed) return;
  state.connected = false;
  stopCameraLoops();
  forceLocalDisarm(false);
  setBanner(`与工作站的连接中断：${reason || '网络错误'}。正在重试…`, 'warn');
  setMessage('连接中断，等待重连', 'warn');
  updateUi();
  scheduleReconnect();
}

function handleAuthFailure(error) {
  state.connected = false;
  stopCameraLoops();
  forceLocalDisarm(false);
  updateUi();
  if (!state.tokenModalOpen) openTokenModal(error?.message || '令牌缺失或无效');
}

async function connect(options = {}) {
  if (state.connecting) return;
  if (!state.token) {
    openTokenModal('');
    return;
  }
  state.connecting = true;
  try {
    const [description, status] = await Promise.all([
      callRpc('station.describe', [], {}, { timeoutMs: 8000 }),
      callRpc('station.status', [], {}, { timeoutMs: 8000 }),
    ]);
    state.describe = description;
    state.status = status;
    state.connected = true;
    state.lastStatusAt = Date.now();
    try {
      state.jointLimits = await callRpc('station.joint_limits', [], {}, { timeoutMs: 4000 });
    } catch (error) {
      state.jointLimits = null;
    }
    if (state.reconnectTimer) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    setupFromDescribe();
    await pollState(true);
    startLoops();
    closeTokenModal();
    setMessage(`已连接 ${description.robot_id || description.robot || 'station'}`, 'ok');
    if (!options.reconnect) setBanner('', 'info');
  } catch (error) {
    state.connected = false;
    if (error instanceof AuthFailure) {
      updateUi();
      openTokenModal(error.message);
    } else {
      updateUi();
      setBanner(`无法连接工作站：${error.message || error}`, 'warn');
      scheduleReconnect();
    }
  } finally {
    state.connecting = false;
    updateUi();
  }
}

function startLoops() {
  if (state.stateTimer === null) {
    state.stateTimer = setInterval(() => { void pollState(); }, 120);
  }
  if (state.controlTimer === null) {
    state.controlTimer = setInterval(() => { void controlTick(); }, 25);
  }
  startCameraLoops();
}

/* --------------------------------------------------------------- motion */
function zeroMotionState() {
  state.hadMotion = false;
  state.velocity = zeroVelocity();
}

function forceLocalDisarm(callServer = false) {
  const wasArmed = state.armed;
  state.armGeneration += 1;
  state.arming = false;
  state.armed = false;
  state.deadmanActive = false;
  zeroMotionState();
  state.goalGripper = null;
  state.servoResponse = null;
  clearInputs();
  const chip = $('chip-deadman');
  if (chip) chip.classList.remove('active');
  if (callServer && wasArmed && state.connected) {
    void callRpc('station.servo_stop', [], {}, { timeoutMs: 5000 }).catch(() => {});
  }
}

function anchorGoalToMeasured() {
  if (state.pose) state.goal = state.pose.slice();
  if (state.q.length) state.qGoal = state.q.slice();
}

function desiredVelocity(sample) {
  const settings = speedSettings();
  if (state.mode === 'joint') {
    return {
      vx: 0, vy: 0, vz: 0, roll: 0, pitch: 0, yaw: 0,
      joint: sample.jointAxis * settings.jointRate,
    };
  }
  return {
    vx: sample.vx * settings.linearSpeed,
    vy: sample.vy * settings.linearSpeed,
    vz: sample.vz * settings.linearSpeed,
    roll: sample.roll * settings.angularSpeed,
    pitch: sample.pitch * settings.angularSpeed,
    yaw: sample.yaw * settings.angularSpeed,
    joint: 0,
  };
}

function updateVelocity(desired, active, dt) {
  const settings = speedSettings();
  const factor = active ? 1 : 2;
  const linearStep = settings.linearAccel * factor * dt;
  const angularStep = settings.angularAccel * factor * dt;
  const jointStep = settings.jointAccel * factor * dt;
  const velocity = state.velocity;
  velocity.vx = approach(velocity.vx, desired.vx, linearStep);
  velocity.vy = approach(velocity.vy, desired.vy, linearStep);
  velocity.vz = approach(velocity.vz, desired.vz, linearStep);
  velocity.roll = approach(velocity.roll, desired.roll, angularStep);
  velocity.pitch = approach(velocity.pitch, desired.pitch, angularStep);
  velocity.yaw = approach(velocity.yaw, desired.yaw, angularStep);
  velocity.joint = approach(velocity.joint, desired.joint, jointStep);
}

function hasResidualVelocity() {
  const v = state.velocity;
  return Math.abs(v.vx) + Math.abs(v.vy) + Math.abs(v.vz)
    + Math.abs(v.roll) + Math.abs(v.pitch) + Math.abs(v.yaw) + Math.abs(v.joint) > 1e-4;
}

function applyCartesianVelocity(dt) {
  const frame = state.frame;
  const velocity = state.velocity;
  let delta = [velocity.vx * dt, velocity.vy * dt, velocity.vz * dt];
  if (frame === 'tool') delta = applyPoseRotation(state.goal, delta);
  state.goal = translatePose(state.goal, delta);
  const rotation = [velocity.roll * dt, velocity.pitch * dt, velocity.yaw * dt];
  if (Math.abs(rotation[0]) + Math.abs(rotation[1]) + Math.abs(rotation[2]) > 1e-12) {
    state.goal = rotatePose(state.goal, rotation, frame);
  }
}

function applyJointVelocity(dt) {
  const index = state.selectedJoint;
  if (index < 0 || index >= state.qGoal.length) return;
  let target = Number(state.qGoal[index]) + state.velocity.joint * dt;
  const limits = state.jointLimits;
  if (limits && Array.isArray(limits.lower) && Array.isArray(limits.upper)
      && limits.lower.length === state.qGoal.length) {
    const lowerHardware = Number(limits.lower[index]);
    const upperHardware = Number(limits.upper[index]);
    const margin = Number(limits.margin_rad || 0);
    const lower = lowerHardware + margin;
    const upper = upperHardware - margin;
    if (lower < upper) target = clamp(target, lower, upper);
    else target = clamp(target, lowerHardware, upperHardware);
  }
  state.qGoal[index] = target;
}

async function sendServoTarget(gripper) {
  const kwargs = {};
  if (state.mode === 'cartesian') {
    if (!state.goal) throw new RpcFailure('没有控制点位姿目标', 'StateError');
    kwargs.T_world_control = poseToRows(state.goal);
  } else {
    if (!state.qGoal || !state.qGoal.length) throw new RpcFailure('没有关节目标', 'StateError');
    kwargs.joints = state.qGoal.slice();
  }
  if (gripper !== null && gripper !== undefined && Number.isFinite(Number(gripper))) {
    kwargs.gripper = Number(gripper);
  }
  const response = await callRpc('station.servo_target', [], kwargs, { timeoutMs: 3500 });
  if (!state.armed) return response;
  state.servoResponse = response;
  if (response && response.active === false) {
    throw new RpcFailure('伺服会话已结束', 'Rejected');
  }
  if (response) {
    if (Array.isArray(response.q)) state.q = response.q.map(Number);
    if (typeof response.gripper_width_m === 'number') {
      state.gripperWidth = response.gripper_width_m;
      state.gripperMeasured = true;
    }
    updateServoReadout();
    for (let index = 0; index < state.jointReadoutValues.length; index += 1) {
      const value = state.q[index];
      if (Number.isFinite(value)) {
        state.jointReadoutValues[index].textContent = value.toFixed(3);
        if (state.jointRows[index]) state.jointRows[index].value.textContent = `${value.toFixed(3)} rad`;
      }
    }
  }
  return response;
}

function handleRpcError(error) {
  if (error instanceof AuthFailure) {
    handleAuthFailure(error);
    return;
  }
  const raw = error?.message || String(error);
  const message = /servo session ended: contact_detected/.test(raw)
    ? '碰到东西，伺服已自动停下。重新使能后请先反方向退开。'
    : /contact_in_path/.test(raw) ? '这个方向刚碰到东西，请先反方向退开 1 cm 以上。' : raw;
  const now = performance.now();
  if (message !== state.lastErrorText || now - state.lastErrorAt > 800) {
    setMessage(message, error?.type === 'Rejected' ? 'warn' : 'bad');
    state.lastErrorText = message;
    state.lastErrorAt = now;
  }
  if (error?.type === 'NetworkError' || error?.type === 'TimeoutError') {
    markDisconnected(message);
    return;
  }
  if (error?.type === 'Rejected') {
    zeroMotionState();
    anchorGoalToMeasured();
    if (/servo session|servo session ended|blocked/i.test(raw)) {
      forceLocalDisarm(true);
    } else {
      state.refuseUntil = now + 600;
    }
    updateUi();
  }
}

function handleControlError(error) {
  zeroMotionState();
  handleRpcError(error);
}

async function controlTick() {
  if (!state.connected || state.controlBusy || state.homing) return;
  if (document.visibilityState !== 'visible') return;
  if (!state.armed) return;
  if (!state.status?.execute || state.status?.blocked) return;
  if (performance.now() < state.refuseUntil) return;
  const sample = sampleInput();
  const active = sample.deadman && inputHasMotion(sample);
  state.deadmanActive = sample.deadman;
  state.lastMotionInput = sample;
  if (!active && !state.hadMotion) {
    state.velocity = zeroVelocity();
    const pendingGripper = state.goalGripper;
    if (pendingGripper === null) return;
    state.controlBusy = true;
    try {
      if (performance.now() - state.lastStateAt > 120) {
        try {
          await readStationOnce();
        } catch (error) { /* keep the cached state */ }
      }
      if ((state.mode === 'cartesian' && !state.goal)
          || (state.mode === 'joint' && (!state.qGoal || !state.qGoal.length))) {
        anchorGoalToMeasured();
      }
      await sendServoTarget(pendingGripper);
      if (state.goalGripper === pendingGripper) state.goalGripper = null;
    } catch (error) {
      handleControlError(error);
    } finally {
      state.controlBusy = false;
    }
    return;
  }
  state.controlBusy = true;
  try {
    if (!state.hadMotion) {
      if (performance.now() - state.lastStateAt > 250) {
        try {
          await readStationOnce();
        } catch (error) { /* keep the cached state */ }
      }
      if ((state.mode === 'cartesian' && !state.goal)
          || (state.mode === 'joint' && (!state.qGoal || !state.qGoal.length))) {
        anchorGoalToMeasured();
      }
      state.velocity = zeroVelocity();
      state.hadMotion = true;
      state.lastControlAt = performance.now();
    }
    const now = performance.now();
    const dt = Math.min(0.08, Math.max(0.004, (now - state.lastControlAt) / 1000));
    state.lastControlAt = now;
    const desired = active ? desiredVelocity(sample) : zeroVelocity();
    updateVelocity(desired, active, dt);
    if (!active && !hasResidualVelocity()) {
      state.velocity = zeroVelocity();
    }
    if (state.mode === 'cartesian') {
      if (!state.goal) throw new RpcFailure('没有控制点位姿目标', 'StateError');
      applyCartesianVelocity(dt);
    } else {
      if (!state.qGoal || !state.qGoal.length) throw new RpcFailure('没有关节目标', 'StateError');
      applyJointVelocity(dt);
    }
    const pendingGripper = state.goalGripper;
    await sendServoTarget(pendingGripper);
    if (state.goalGripper === pendingGripper) state.goalGripper = null;
    if (!active && !hasResidualVelocity()) {
      state.hadMotion = false;
    }
  } catch (error) {
    handleControlError(error);
  } finally {
    state.controlBusy = false;
  }
}

async function armServo() {
  if (!state.connected || state.armed || state.arming || state.homing) return;
  if (!state.status?.execute) {
    setMessage('工作站为只读模式，不能使能伺服', 'warn');
    return;
  }
  if (state.status?.blocked) {
    setMessage(`工作站已锁定：${state.status.blocked}`, 'bad');
    return;
  }
  if (state.mode === 'cartesian' && state.describe?.servo && state.describe.servo.pose_targets === false) {
    await setMode('joint');
    setMessage('此机器人不支持流式位姿目标，已切换到关节点动', 'warn');
  }
  state.arming = true;
  const generation = ++state.armGeneration;
  updateUi();
  try {
    clearInputs();
    await pollState(true);
    if (!state.pose && state.mode === 'cartesian') {
      setMessage('无法读取控制点位姿，不能使能伺服', 'bad');
      return;
    }
    const settings = speedSettings();
    setMessage('正在启动伺服…', '');
    const report = await callRpc('station.servo_start', [], {
      rate_hz: 100.0,
      max_speed_rad_s: settings.maxJointSpeed,
      max_accel_rad_s2: settings.maxJointAccel,
      hold_timeout_s: 0.3,
      response: 'planned',
    }, { timeoutMs: 10000 });
    if (generation !== state.armGeneration || !state.connected || !state.status?.execute
        || state.status?.blocked) {
      void callRpc('station.servo_stop', [], {}, { timeoutMs: 5000 }).catch(() => {});
      return;
    }
    state.armed = true;
    state.servoResponse = report;
    state.goal = state.pose ? state.pose.slice() : null;
    state.qGoal = state.q.length ? state.q.slice() : null;
    zeroMotionState();
    state.deadmanActive = false;
    state.goalGripper = null;
    state.requireRelease = true;
    const limit = Number(report?.max_speed_rad_s);
    const accel = Number(report?.max_accel_rad_s2);
    setMessage(`伺服已启动（关节限速 ${Number.isFinite(limit) ? limit.toFixed(2) : '—'} rad/s，`
      + `加速度 ${Number.isFinite(accel) ? accel.toFixed(2) : '—'} rad/s²）。按住 Deadman 并输入方向开始运动。`, 'ok');
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.arming = false;
    updateUi();
  }
}

async function disarmServo(quiet = false) {
  const wasArmed = state.armed || !!state.servoResponse;
  state.armGeneration += 1;
  state.arming = false;
  state.armed = false;
  state.deadmanActive = false;
  zeroMotionState();
  state.goalGripper = null;
  state.servoResponse = null;
  clearInputs({ preserveMotion: false });
  updateUi();
  if (!wasArmed || !state.connected) return;
  try {
    const result = await callRpc('station.servo_stop', [], {}, { timeoutMs: 8000 });
    if (!quiet) {
      if (result && result.blocked) setMessage(`已解除伺服；工作站已锁定：${result.blocked}`, 'warn');
      else setMessage('已解除伺服', 'ok');
    }
    if (result && result.blocked) {
      state.status = { ...state.status, blocked: result.blocked };
    }
  } catch (error) {
    if (!quiet) handleRpcError(error);
  }
  updateUi();
  refreshStateSoon();
}

async function stopAll() {
  const wasConnected = state.connected;
  state.armGeneration += 1;
  forceLocalDisarm(false);
  clearInputs();
  updateUi();
  if (!wasConnected) return;
  let stopResult = null;
  let stopError = null;
  try {
    stopResult = await callRpc('station.stop', [], {}, { timeoutMs: 6000 });
  } catch (error) {
    stopError = error;
  }
  try {
    await callRpc('station.servo_stop', [], {}, { timeoutMs: 6000 });
  } catch (error) {
    if (!stopError) stopError = error;
  }
  if (stopError instanceof AuthFailure) {
    handleAuthFailure(stopError);
    return;
  }
  if (stopResult && stopResult.status === 'confirmed_idle') {
    setMessage('已停止（软件停止，不是物理急停）', 'ok');
  } else if (stopResult) {
    const detail = stopResult.error ? `（${stopResult.error}）` : '';
    setMessage(`已发出停止；工作站状态：${stopResult.status}${detail}`, 'warn');
  } else {
    setMessage(`停止请求失败：${stopError?.message || '未知错误'}`, 'bad');
  }
  try {
    const status = await callRpc('station.status', [], {}, { timeoutMs: 4000 });
    state.lastStatusAt = Date.now();
    applyStationStatus(status);
  } catch (error) {
    handleRpcError(error);
  }
  refreshStateSoon();
}

function toggleGripper() {
  if (!state.connected || state.homing) return;
  const info = state.describe?.gripper;
  if (!info) return;
  let normalized = state.gripperOpening;
  if (state.gripperWidth !== null && Number.isFinite(state.gripperWidth)) {
    const span = Math.max(1e-6, Number(info.max_width_m) - Number(info.min_width_m));
    normalized = (state.gripperWidth - Number(info.min_width_m)) / span;
  }
  void setGripper(normalized > 0.5 ? 0.0 : 1.0);
}

async function setGripper(opening) {
  if (!state.connected || state.homing) return;
  opening = opening >= 0.5 ? 1.0 : 0.0;
  if (!state.describe?.gripper) {
    setMessage('此工作站没有夹爪', 'warn');
    return;
  }
  try {
    if (state.armed) {
      state.goalGripper = opening;
      void controlTick();
    } else {
      const receipt = await callRpc('station.hold', [], { gripper: opening, wait: false }, { timeoutMs: 8000 });
      if (!receipt || !receipt.accepted) {
        throw new RpcFailure((receipt && receipt.reason) || '夹爪命令被拒绝', 'Rejected');
      }
      setMessage(opening >= 0.5 ? '夹爪：张开' : '夹爪：闭合', 'ok');
    }
  } catch (error) {
    handleRpcError(error);
  }
  refreshStateSoon();
}

async function recoverStation() {
  if (!state.connected || state.recovering) return;
  if (!window.confirm('恢复控制会重新加载机械臂控制程序并解除锁定，不会移动机械臂。\n\n'
      + '请先在现场处理原因，并在示教器上解除保护停止。确认继续？')) return;
  state.recovering = true;
  forceLocalDisarm(false);
  updateUi();
  setMessage('正在恢复控制…', '');
  try {
    await callRpc('station.recover', [], {}, { timeoutMs: 40000 });
    setMessage('已恢复控制。如果夹爪还压着物体，请先抬起再继续', 'ok');
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.recovering = false;
    try { await pollState(true); } catch (error) { /* reported elsewhere */ }
    updateUi();
  }
}

async function resetGripper() {
  if (!state.connected || state.recovering) return;
  if (!window.confirm('复位夹爪时手指会完整张开、闭合一次，夹着的物体会掉落。\n\n'
      + '确认手已离开夹爪、物体已托住或可以掉落？')) return;
  await disarmServo(true);
  state.recovering = true;
  updateUi();
  setMessage('正在复位夹爪…', '');
  try {
    await callRpc('station.reset_gripper', [], {}, { timeoutMs: 40000 });
    setMessage('夹爪已复位', 'ok');
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.recovering = false;
    try { await pollState(true); } catch (error) { /* reported elsewhere */ }
    updateUi();
  }
}

async function setMode(mode) {
  if (state.mode === mode) return;
  if (mode === 'cartesian' && state.describe?.servo && state.describe.servo.pose_targets === false) {
    setMessage('此机器人后端不支持流式位姿目标，只能使用关节点动', 'warn');
    return;
  }
  if (state.armed) await disarmServo(true);
  state.mode = mode;
  zeroMotionState();
  anchorGoalToMeasured();
  updateModeUi();
  updateUi();
}

function setFrame(frame) {
  state.frame = frame === 'tool' ? 'tool' : 'world';
  updateModeUi();
}

async function goHome() {
  if (!state.connected || state.homing) return;
  if (!state.describe?.home_joints_rad) {
    setMessage('工作站未配置 home 位姿（agent.home_joints_rad）', 'warn');
    return;
  }
  if (!state.status?.execute) {
    setMessage('工作站为只读模式，不能回 Home', 'warn');
    return;
  }
  clearInputs({ preserveMotion: false });
  if (!window.confirm('回到 Home 会先解除伺服并移动机械臂。确认工作区无人、急停在手边？')) return;
  await disarmServo(true);
  state.homing = true;
  updateUi();
  setMessage('正在回 Home…', '');
  try {
    const receipt = await callRpc('station.home', [], { gripper: 1.0 }, { timeoutMs: 130000 });
    if (!receipt || !receipt.accepted) {
      throw new RpcFailure((receipt && receipt.reason) || 'home 被拒绝', 'Rejected');
    }
    if (receipt.outcome !== 'completed') {
      throw new RpcFailure(`home ${receipt.outcome}: ${receipt.reason || ''}`, 'Homing');
    }
    setMessage('已回到 Home', 'ok');
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.homing = false;
    try { await pollState(true); } catch (error) { /* reported elsewhere */ }
    updateUi();
  }
}

function releaseArmedOnUnload() {
  if (!state.armed || !state.token) return;
  state.armed = false;
  try {
    fetch('/call', {
      method: 'POST',
      keepalive: true,
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ method: 'station.servo_stop', args: [], kwargs: {}, session_id: null }),
    }).catch(() => {});
  } catch (error) { /* best effort */ }
}

/* -------------------------------------------------------- advanced tools */
function setAdvancedOpen(open) {
  const panel = $('advanced');
  const button = $('btn-advanced');
  if (panel) panel.hidden = !open;
  if (button) {
    button.setAttribute('aria-expanded', open ? 'true' : 'false');
    button.classList.toggle('on', open);
  }
  try { localStorage.setItem('console.advanced', open ? '1' : '0'); } catch (error) { /* private mode */ }
}

const MARK_COLORS = ['#e8590c', '#2a9d64', '#7c5ce6', '#c92a2a', '#1c7ed6', '#d6336c'];

function clearMarks() {
  for (const entry of cameraView.entries) entry.marks = [];
  const result = $('detect-result');
  if (result) result.replaceChildren();
}

function detectionObjects() {
  const text = ($('detect-query')?.value || '').trim();
  if (!text) return null;
  const objects = {};
  for (const part of text.split(/[,，;；]/)) {
    const query = part.trim();
    if (query) objects[query] = { query };
  }
  return Object.keys(objects).length ? objects : null;
}

function renderDetections(result) {
  const container = $('detect-result');
  if (!container) return;
  container.replaceChildren();
  const objects = result?.objects || {};
  const names = Object.keys(objects);
  const head = document.createElement('div');
  head.className = 'detect-head';
  const seen = names.filter((name) => objects[name].seen).length;
  head.textContent = `${result.camera} · 识别到 ${seen}/${names.length}`;
  container.appendChild(head);
  names.forEach((name, index) => {
    const item = objects[name];
    const row = document.createElement('div');
    row.className = `detect-row ${item.seen ? 'seen' : 'missing'}`;
    const dot = document.createElement('i');
    dot.style.background = item.seen ? MARK_COLORS[index % MARK_COLORS.length] : '#c4c9d1';
    const label = document.createElement('b');
    label.textContent = name;
    const value = document.createElement('span');
    value.className = 'mono';
    if (item.seen) {
      const p = item.top_center_world_m;
      let text = `${(p[0] * 1000).toFixed(0)}, ${(p[1] * 1000).toFixed(0)}, ${(p[2] * 1000).toFixed(0)} mm`;
      if (item.footprint) {
        text += ` · ${(item.footprint.short_m * 1000).toFixed(0)}×${(item.footprint.long_m * 1000).toFixed(0)}`;
      }
      value.textContent = text;
    } else {
      value.textContent = item.reason ? `未识别（${item.reason}）` : '未识别';
    }
    row.append(dot, label, value);
    container.appendChild(row);
  });
}

async function runDetection() {
  if (!state.connected || state.detecting) return;
  state.detecting = true;
  const button = $('btn-detect');
  if (button) {
    button.disabled = true;
    button.classList.add('busy');
  }
  setMessage('正在识别物体（SAM3）…', '');
  try {
    const objects = detectionObjects();
    const result = await callRpc('task.inventory', [], objects ? { objects } : {}, { timeoutMs: 90000 });
    renderDetections(result);
    const entry = cameraView.entries.find((item) => item.camera.name === result.camera);
    for (const item of cameraView.entries) item.marks = [];
    if (entry) {
      await fetchCameraModel(entry);
      entry.marks = Object.entries(result.objects || {})
        .map(([name, item], index) => ({ name, item, index }))
        .filter(({ item }) => item.seen && Array.isArray(item.top_center_world_m))
        .map(({ name, item, index }) => ({
          world: item.top_center_world_m, label: name, color: MARK_COLORS[index % MARK_COLORS.length],
        }));
      if (entry.marks.length && !(entry.model && entry.model.T_world_optical)) {
        setMessage(`已识别，但相机 ${entry.camera.name} 未标定外参，无法在画面上标注`, 'warn');
        return;
      }
    }
    setMessage('识别完成', 'ok');
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.detecting = false;
    if (button) {
      button.disabled = !state.connected;
      button.classList.remove('busy');
    }
  }
}

function toggleDepthAll() {
  const target = state.depthAll ? 'rgb' : 'side';
  const capable = cameraView.entries.filter((entry) => entry.model && entry.model.depth);
  for (const entry of capable) {
    entry.userView = true;
    setTileView(entry, target);
  }
  if (target === 'side' && !capable.length) setMessage('没有可用深度的相机', 'warn');
}

function toggleEeMarker() {
  state.eeMarker = !state.eeMarker;
  const button = $('btn-ee-marker');
  if (button) {
    button.setAttribute('aria-pressed', state.eeMarker ? 'true' : 'false');
    button.classList.toggle('on', state.eeMarker);
  }
  if (state.eeMarker) {
    for (const entry of cameraView.entries) void fetchCameraModel(entry);
    const known = cameraView.entries.some((entry) => entry.model && entry.model.T_world_optical);
    if (!known) setMessage('相机未标定外参时无法在画面上标出末端', 'warn');
  }
}

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.appendChild(area);
  area.select();
  try { document.execCommand('copy'); } finally { area.remove(); }
}

async function copyPose() {
  const pose = state.pose;
  if (!pose) {
    setMessage('还没有末端位姿', 'warn');
    return;
  }
  const [roll, pitch, yaw] = poseRpyDegrees(pose);
  const payload = {
    position_m: [pose[3], pose[7], pose[11]].map((value) => Number(value.toFixed(5))),
    rpy_deg: [roll, pitch, yaw].map((value) => Number(value.toFixed(3))),
    T_world_control: poseToRows(pose).map((row) => row.map((value) => Number(value.toFixed(6)))),
    q: state.q.map((value) => Number(value.toFixed(5))),
  };
  try {
    await copyText(JSON.stringify(payload));
    setMessage('末端位姿已复制（JSON）', 'ok');
  } catch (error) {
    setMessage(`复制失败：${error.message || error}`, 'bad');
  }
}

async function stepMove(direction) {
  if (!state.connected || state.stepping || state.homing) return;
  if (!state.status?.execute) {
    setMessage('工作站为只读模式，不能运动', 'warn');
    return;
  }
  state.stepping = true;
  updateUi();
  try {
    if (state.armed) await disarmServo(true);
    const delta = direction.map((value) => value * state.stepM);
    setMessage(`步进 ${(state.stepM * 100).toFixed(0)} cm…`, '');
    const receipt = await callRpc('station.nudge', [], { delta_m: delta, frame: state.frame }, { timeoutMs: 60000 });
    if (!receipt || !receipt.accepted) {
      throw new RpcFailure((receipt && receipt.reason) || '步进被拒绝', 'Rejected');
    }
    if (receipt.outcome !== 'completed') {
      setMessage(`步进结果：${receipt.outcome}${receipt.reason ? `（${receipt.reason}）` : ''}`, 'warn');
    } else {
      setMessage('步进完成', 'ok');
    }
  } catch (error) {
    handleRpcError(error);
  } finally {
    state.stepping = false;
    refreshStateSoon();
    updateUi();
  }
}

function bindAdvanced() {
  let open = false;
  try { open = localStorage.getItem('console.advanced') === '1'; } catch (error) { open = false; }
  setAdvancedOpen(open);
  $('btn-advanced')?.addEventListener('click', () => setAdvancedOpen($('advanced')?.hidden ?? true));
  $('btn-detect')?.addEventListener('click', () => { void runDetection(); });
  $('btn-depth')?.addEventListener('click', toggleDepthAll);
  $('btn-clear-marks')?.addEventListener('click', clearMarks);
  $('btn-ee-marker')?.addEventListener('click', toggleEeMarker);
  $('btn-copy-pose')?.addEventListener('click', () => { void copyPose(); });
  $('detect-query')?.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      void runDetection();
    }
  });
  for (const button of document.querySelectorAll('#step-size [data-step]')) {
    button.addEventListener('click', () => {
      state.stepM = Number(button.dataset.step);
      for (const other of document.querySelectorAll('#step-size [data-step]')) {
        other.classList.toggle('on', other === button);
      }
    });
  }
  for (const button of document.querySelectorAll('.step-btn')) {
    button.addEventListener('click', () => {
      void stepMove(button.dataset.dir.split(',').map(Number));
    });
  }
}

/* ------------------------------------------------------------- bindings */
function bindKeyboard() {
  window.addEventListener('keydown', (event) => {
    if (isTypingTarget(event.target)) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.code === 'Space' || event.code.startsWith('Arrow')) event.preventDefault();
    if (event.repeat) return;
    if (event.code === 'Escape') {
      event.preventDefault();
      void stopAll();
      return;
    }
    input.keys.add(event.code);
    if (event.code === 'KeyG') {
      event.preventDefault();
      toggleGripper();
    }
    if (/^Digit[1-9]$/.test(event.code) && state.mode === 'joint') {
      const index = Number(event.code.slice(5)) - 1;
      if (index < Math.max(state.q.length, state.jointRows.length)) selectJoint(index);
    }
  });
  window.addEventListener('keyup', (event) => {
    input.keys.delete(event.code);
  });
  window.addEventListener('blur', () => {
    clearInputs();
  });
}

function bindUi() {
  $('btn-token')?.addEventListener('click', () => openTokenModal(''));
  $('btn-stop')?.addEventListener('click', () => { void stopAll(); });
  $('btn-arm')?.addEventListener('click', () => { void armServo(); });
  $('btn-disarm')?.addEventListener('click', () => { void disarmServo(); });
  $('btn-home')?.addEventListener('click', () => { void goHome(); });
  $('btn-gripper-open')?.addEventListener('click', () => { void setGripper(1.0); });
  $('btn-gripper-close')?.addEventListener('click', () => { void setGripper(0.0); });
  $('btn-recover')?.addEventListener('click', () => { void recoverStation(); });
  $('btn-gripper-reset')?.addEventListener('click', () => { void resetGripper(); });
  $('btn-refresh')?.addEventListener('click', () => {
    state.lastStatusAt = 0;
    void pollState(true).then(() => updateUi()).catch((error) => handleRpcError(error));
  });
  $('btn-mode-cartesian')?.addEventListener('click', () => { void setMode('cartesian'); });
  $('btn-mode-joint')?.addEventListener('click', () => { void setMode('joint'); });
  $('btn-frame-world')?.addEventListener('click', () => setFrame('world'));
  $('btn-frame-tool')?.addEventListener('click', () => setFrame('tool'));
  setupSpeedTrack();
  bindAdvanced();

  setupDirectionalPad('move', 'move');
  setupDirectionalPad('rot', 'rot');
  bindHoldButton($('btn-z-up'), (active) => { input.virtual.zUp = active; });
  bindHoldButton($('btn-z-down'), (active) => { input.virtual.zDown = active; });
  bindHoldButton($('btn-roll-ccw'), (active) => { input.virtual.rollNeg = active; });
  bindHoldButton($('btn-roll-cw'), (active) => { input.virtual.rollPos = active; });
  updateSpeedLabel();

  document.addEventListener('click', (event) => {
    const button = event.target.closest && event.target.closest('button');
    if (button && event.detail > 0) button.blur();
  });

  $('token-form')?.addEventListener('submit', (event) => {
    event.preventDefault();
    const value = ($('token-input')?.value || '').trim();
    if (!value) {
      const error = $('token-error');
      if (error) error.textContent = '请输入令牌';
      return;
    }
    state.token = value;
    try { sessionStorage.setItem('station.token', value); } catch (error) { /* private mode */ }
    state.connected = false;
    closeTokenModal();
    void connect();
  });
  $('token-clear')?.addEventListener('click', () => {
    state.token = '';
    try { sessionStorage.removeItem('station.token'); } catch (error) { /* ignore */ }
    const inputElement = $('token-input');
    if (inputElement) inputElement.value = '';
    const error = $('token-error');
    if (error) error.textContent = '已清除，请输入令牌后连接';
  });
  $('token-close')?.addEventListener('click', () => {
    if (state.connected) closeTokenModal();
    else {
      const error = $('token-error');
      if (error) error.textContent = '需要令牌才能连接工作站';
    }
  });

  window.addEventListener('gamepadconnected', (event) => {
    setPadConnection(true, event.gamepad?.id || '');
  });
  window.addEventListener('gamepaddisconnected', () => {
    setPadConnection(false, '');
  });
  window.addEventListener('pagehide', releaseArmedOnUnload);
  window.addEventListener('beforeunload', releaseArmedOnUnload);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      zeroMotionState();
      clearInputs({ preserveMotion: false });
    } else if (state.connected) {
      refreshStateSoon();
    }
  });
}

function renderLoop() {
  pollGamepad();
  const sample = sampleInput();
  const chip = $('chip-deadman');
  if (chip) chip.classList.toggle('active', !!(sample.deadman && state.armed));
  requestAnimationFrame(renderLoop);
}

function init() {
  bindUi();
  bindKeyboard();
  try {
    state.token = sessionStorage.getItem('station.token') || '';
  } catch (error) {
    state.token = '';
  }
  if (state.token) {
    void connect();
  } else {
    updateUi();
    openTokenModal('');
  }
  requestAnimationFrame(renderLoop);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
