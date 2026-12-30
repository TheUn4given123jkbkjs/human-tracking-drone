(function () {
'use strict';

const GCS = window.GCS;
const {$, state, t, fetchWithTimeout} = GCS;

let streamErrorCount = 0;
let streamFallbackMode = false;
let streamReconnectTimer = null;
let savedRtspUrl = '';

const PREFS_KEY = 'gcs_pi5_prefs';
const VALID_SOURCES = ['rtsp', 'file', 'camera', 'g3'];
const URL_HOST_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)([^\/?#\s@]+@)?(\[[0-9a-fA-F:]+\]|[^\/:?#\s@]+)(:\d+)?([\/?#].*)?$/;
const VALID_HOST_RE = /^(\[[0-9a-fA-F:]+\]|[^\/:?#\s@]+)$/;
const PROBE_STATUS_I18N = {
  ok: 'probeOk',
  port_closed: 'probePortClosed',
  timeout: 'probeTimeout',
  dns_error: 'probeDnsError',
  invalid_url: 'probeInvalidUrl'
};

function extractHostFromUrl(url) {
  if (typeof url !== 'string') return '';
  const m = URL_HOST_RE.exec(url.trim());
  return m ? m[3] : '';
}

function replaceUrlHost(url, host) {
  const cleanHost = typeof host === 'string' ? host.trim() : '';
  const cur = typeof url === 'string' ? url.trim() : '';
  if (!cleanHost || !VALID_HOST_RE.test(cleanHost)) return cur;
  if (!cur || cur === '0') return 'rtsp://' + cleanHost + ':8554/live';
  const m = URL_HOST_RE.exec(cur);
  if (!m) return 'rtsp://' + cleanHost + ':8554/live';
  return m[1] + (m[2] || '') + cleanHost + (m[4] || '') + (m[5] || '');
}

function saveConnectionPrefs() {
  const srcEl = $('sourceType');
  const inpEl = $('sourceInput');
  const hostEl = $('c2Host');
  const portEl = $('c2Port');
  const sourceType = srcEl && VALID_SOURCES.includes(srcEl.value) ? srcEl.value : 'rtsp';
  const rawInp = inpEl ? inpEl.value.trim() : '';
  if (sourceType !== 'camera' && extractHostFromUrl(rawInp)) savedRtspUrl = rawInp;
  const c2Host = hostEl ? hostEl.value.trim() : '';
  const portNum = portEl ? Number(portEl.value) : 14555;
  const payload = {
    sourceType,
    rtspUrl: savedRtspUrl || (extractHostFromUrl(rawInp) ? rawInp : ''),
    c2Host: VALID_HOST_RE.test(c2Host) ? c2Host : '',
    c2Port: Number.isInteger(portNum) && portNum >= 1 && portNum <= 65535 ? portNum : 14555
  };
  try { localStorage.setItem(PREFS_KEY, JSON.stringify(payload)); } catch {}
  return payload;
}

function loadConnectionPrefs() {
  let raw = null;
  try { raw = localStorage.getItem(PREFS_KEY); } catch { return null; }
  if (!raw) return null;
  let data;
  try { data = JSON.parse(raw); } catch { return null; }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null;

  const validSource = typeof data.sourceType === 'string' && VALID_SOURCES.includes(data.sourceType) ? data.sourceType : null;
  const validRtsp = typeof data.rtspUrl === 'string' && data.rtspUrl.length <= 512 && extractHostFromUrl(data.rtspUrl) ? data.rtspUrl.trim() : null;
  const validHost = typeof data.c2Host === 'string' && data.c2Host.length <= 253 && VALID_HOST_RE.test(data.c2Host.trim()) ? data.c2Host.trim() : null;
  const portVal = Number(data.c2Port);
  const validPort = Number.isInteger(portVal) && portVal >= 1 && portVal <= 65535 ? portVal : null;

  if (validHost && $('c2Host')) $('c2Host').value = validHost;
  if (validPort && $('c2Port')) $('c2Port').value = String(validPort);
  if (validRtsp) {
    savedRtspUrl = validRtsp;
    if ($('sourceInput')) $('sourceInput').value = validRtsp;
  } else if (validHost && $('sourceInput')) {
    savedRtspUrl = replaceUrlHost($('sourceInput').value, validHost);
    $('sourceInput').value = savedRtspUrl;
  }
  if (validSource && $('sourceType')) $('sourceType').value = validSource;
  syncSourceInputs();
  return {sourceType: validSource, rtspUrl: validRtsp, c2Host: validHost, c2Port: validPort};
}

function sourceChipText() {
  const src = $('sourceType').value;
  if (src === 'g3') return 'DJI GOGGLES 3';
  if (src === 'file') return 'VIDEO AI';
  if (src === 'rtsp') return 'WI-FI RTSP';
  return 'WEBCAM AI';
}

function syncSourceInputs() {
  const src = $('sourceType').value;
  const showFile = src === 'file';
  const showInput = src === 'rtsp' || src === 'camera';
  $('sourceExtraRow').hidden = !showFile && !showInput;
  $('videoSelectWrap').hidden = !showFile;
  $('sourceInputWrap').hidden = !showInput;
  $('g3HintText').hidden = src !== 'g3';
  if ($('testStreamBtn')) $('testStreamBtn').hidden = src !== 'rtsp';
  if (src !== 'rtsp' && $('streamProbeMsg')) {
    $('streamProbeMsg').hidden = true;
    $('streamProbeMsg').textContent = '';
  }
  if (src === 'camera') {
    const curVal = $('sourceInput').value.trim();
    if (extractHostFromUrl(curVal)) savedRtspUrl = curVal;
    $('sourceInputLabel').textContent = t('camIdLabel');
    $('sourceInput').placeholder = '0';
    if (!curVal || curVal.startsWith('rtsp') || curVal.startsWith('http')) {
      $('sourceInput').value = '0';
    }
  } else if (src === 'rtsp') {
    $('sourceInputLabel').textContent = t('rtspUrlLabel');
    const host = $('c2Host').value.trim() || '192.168.4.1';
    $('sourceInput').placeholder = 'rtsp://' + host + ':8554/live';
    const curVal = $('sourceInput').value.trim();
    if (!curVal || curVal === '0') {
      $('sourceInput').value = savedRtspUrl || ('rtsp://' + host + ':8554/live');
    } else if (extractHostFromUrl(curVal)) {
      savedRtspUrl = curVal;
    }
  }
  const titleMap = {g3: t('g3Title'), file: t('srcFile'), camera: t('srcCam'), rtsp: t('srcRtsp')};
  $('videoEmptyTitle').textContent = titleMap[src] || t('srcRtsp');
  if (state.mode === 'live') $('cameraMode').textContent = sourceChipText();
}

function syncRtspHostFromDrone(host) {
  const cleanHost = typeof host === 'string' ? host.trim() : '';
  if (!cleanHost || !VALID_HOST_RE.test(cleanHost)) return;
  const srcType = $('sourceType') ? $('sourceType').value : 'rtsp';
  const baseUrl = srcType === 'camera'
    ? savedRtspUrl
    : ($('sourceInput') ? $('sourceInput').value.trim() : savedRtspUrl);
  const nextUrl = replaceUrlHost(baseUrl, cleanHost);
  savedRtspUrl = nextUrl;
  if (srcType !== 'camera' && $('sourceInput')) {
    if ($('sourceInput').value.trim() !== nextUrl) {
      $('sourceInput').value = nextUrl;
    }
    if (srcType === 'rtsp') {
      $('sourceInput').placeholder = 'rtsp://' + cleanHost + ':8554/live';
    }
  }
}

async function probeStream() {
  const msgEl = $('streamProbeMsg');
  const btn = $('testStreamBtn');
  if (!msgEl) return;
  msgEl.hidden = false;
  if (location.protocol === 'file:') {
    msgEl.style.color = 'var(--amber)';
    msgEl.textContent = t('probeNeedServer');
    return;
  }
  const url = $('sourceInput') ? $('sourceInput').value.trim() : '';
  if (!url) {
    msgEl.style.color = 'var(--amber)';
    msgEl.textContent = t('probeInvalidUrl');
    return;
  }
  if (btn) btn.disabled = true;
  msgEl.style.color = 'var(--muted)';
  msgEl.textContent = t('probingStream');
  try {
    const res = await fetchWithTimeout('/api/stream/probe', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({url, timeout: 3.0})
    }, 7000);
    const data = await res.json();
    const status = data && data.status ? String(data.status) : (data && data.ok ? 'ok' : 'timeout');
    const baseMsg = t(PROBE_STATUS_I18N[status] || 'probeTimeout');
    const endpoint = data && data.host ? (data.host + (data.port ? ':' + data.port : '')) : '';
    const latency = (data && typeof data.latency_ms === 'number' && Number.isFinite(data.latency_ms))
      ? Math.round(data.latency_ms) + ' ms'
      : '';
    const meta = [endpoint, latency].filter(Boolean).join(' · ');
    msgEl.style.color = status === 'ok' ? 'var(--teal)' : 'var(--amber)';
    msgEl.textContent = meta ? (baseMsg + ' (' + meta + ')') : baseMsg;
  } catch {
    msgEl.style.color = 'var(--amber)';
    msgEl.textContent = t('probeTimeout');
  } finally {
    if (btn) btn.disabled = false;
  }
}

const MODEL_I18N = {yolo26n_seg_uav_v2: 'mdlSegUavV2', yolo26n_seg_uav: 'mdlSegUav', yolo26n_seg: 'mdlSegCoco', yolo26n_merged: 'mdlBoxUav'};

function syncModelOptionLabels() {
  const sel = $('modelSelect');
  if (!sel) return;
  for (const opt of sel.options) {
    const key = MODEL_I18N[opt.value];
    opt.textContent = key ? t(key) : opt.value;
  }
}

async function loadOptions() {
  if (location.protocol === 'file:') return;
  try {
    const [mRes, vRes] = await Promise.all([fetch('/api/models'), fetch('/api/videos')]);
    if (mRes.ok) {
      const mData = await mRes.json();
      const sel = $('modelSelect');
      sel.replaceChildren();
      for (const m of (mData.models || ['yolo26n_seg_uav_v2', 'yolo26n_seg_uav', 'yolo26n_seg', 'yolo26n_merged'])) {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = MODEL_I18N[m] ? t(MODEL_I18N[m]) : m;
        if (m === mData.default) opt.selected = true;
        sel.append(opt);
      }
      const rsel = $('reidArchSelect');
      if (rsel && Array.isArray(mData.reid_arches) && mData.reid_arches.length) {
        rsel.replaceChildren();
        for (const arch of mData.reid_arches) {
          const opt = document.createElement('option');
          opt.value = arch;
          opt.textContent = arch === 'osnet_ain_x1_0' ? 'osnet_ain_x1_0 (Mask + High Acc)' : 'osnet_x0_25 (Ultra Light)';
          if (arch === mData.default_reid_arch) opt.selected = true;
          rsel.append(opt);
        }
      }
    }
    if (vRes.ok) {
      const vData = await vRes.json();
      const vsel = $('videoSelect');
      vsel.replaceChildren();
      for (const v of (vData.videos || [])) {
        const vPath = typeof v === 'string' ? v : v.path;
        const vName = typeof v === 'string' ? v.split('/').pop() : v.name;
        const opt = document.createElement('option');
        opt.value = vPath; opt.textContent = vName;
        vsel.append(opt);
      }
    }
  } catch {}
  syncSourceInputs();
}

function updateCamera() {
  syncModelOptionLabels();
  const hasFrame = state.mode === 'live' && state.streamActive && ['live', 'hold', 'waiting', 'minimized'].includes(state.cameraState);
  $('video').hidden = !hasFrame;
  $('video').classList.toggle('clickable', state.mode === 'live' && state.cameraState === 'live' && state.streamActive);
  $('videoEmpty').hidden = state.mode !== 'live' || hasFrame;
  const busy = ['starting', 'waiting', 'live', 'hold'].includes(state.cameraState);
  $('startCamera').hidden = busy;
  $('stopCamera').hidden = !busy && state.cameraState !== 'minimized';
  $('videoMessage').textContent = state.cameraState === 'live' ? t('waiting') : t(state.cameraState);
  const fpsTag = state.liveFps > 0 ? ' · ' + state.liveFps.toFixed(1) + ' FPS' : '';
  const ds = state.droneStatus;
  const lockTag = ds.locked_target_id !== null ? ' · LOCK #' + ds.locked_target_id : '';
  $('captureState').textContent = (state.cameraState === 'live' || state.cameraState === 'hold')
    ? t('people') + ' · ' + state.peopleCount + fpsTag + lockTag
    : t(state.cameraState);

  const noteEl = $('cameraNoteText');
  if (ds.connected) {
    const rtt = ds.rtt_ms !== null ? ' · ' + ds.rtt_ms + ' ms' : '';
    const off = ds.center_offset
      ? ' · Δ(' + (ds.center_offset.dx >= 0 ? '+' : '') + ds.center_offset.dx + ',' + (ds.center_offset.dy >= 0 ? '+' : '') + ds.center_offset.dy + ')'
      : '';
    noteEl.textContent = 'C2 ' + String(ds.mode || '').toUpperCase() + rtt + off + ' · ' + t('clickToLockHint');
  } else {
    noteEl.textContent = t('cameraNote');
  }
}

function buildSourcePayload() {
  const sourceType = $('sourceType').value;
  let source = 'g3';
  if (sourceType === 'file') source = $('videoSelect').value || '';
  else if (sourceType === 'camera') source = $('sourceInput').value.trim() || '0';
  else if (sourceType === 'rtsp') source = $('sourceInput').value.trim();
  return {
    source_type: sourceType,
    source,
    model: $('modelSelect').value || 'yolo26n_seg_uav_v2',
    reid_arch: ($('reidArchSelect') && $('reidArchSelect').value) || 'osnet_ain_x1_0',
    use_memory: $('useMemory').checked,
    record: $('recordVideo').checked
  };
}

function attachMjpegStream(generation) {
  state.streamActive = true;
  streamFallbackMode = false;
  $('video').src = '/api/stream?g=' + generation + '&t=' + Date.now();
}

$('video').addEventListener('load', () => {
  if (state.streamActive) streamErrorCount = 0;
});

$('video').addEventListener('error', () => {
  if (!state.streamActive || state.mode !== 'live') return;
  if (!['live', 'hold', 'minimized'].includes(state.cameraState)) return;
  streamErrorCount += 1;
  const gen = state.cameraGeneration;
  if (streamErrorCount >= 3) { streamFallbackMode = true; return; }
  if (streamReconnectTimer) clearTimeout(streamReconnectTimer);
  streamReconnectTimer = setTimeout(() => {
    if (gen !== state.cameraGeneration || state.mode !== 'live' || !state.streamActive) return;
    const img = $('video');
    img.src = '';
    img.src = '/api/stream?g=' + gen + '&r=' + streamErrorCount + '&t=' + Date.now();
  }, 500 * streamErrorCount);
});

async function pollCameraLoop(generation) {
  let pollErrors = 0;
  while (generation === state.cameraGeneration && state.mode === 'live') {
    try {
      const res = await fetchWithTimeout('/api/camera', {}, 2500);
      if (!res.ok) throw Error('poll');
      const packet = await res.json();
      pollErrors = 0;
      if (generation !== state.cameraGeneration) return;
      state.cameraState = packet.state || 'idle';
      state.peopleCount = packet.people || 0;
      state.liveFps = packet.fps || 0;
      if (packet.drone) {
        state.droneStatus = packet.drone;
        if (packet.drone.drone_gps && GCS.ingestDroneGps) GCS.ingestDroneGps(packet.drone.drone_gps);
        if (GCS.renderDroneStatus) GCS.renderDroneStatus();
      }
      if (['live', 'hold', 'minimized'].includes(state.cameraState)) {
        if (!state.streamActive) attachMjpegStream(generation);
        else if (streamFallbackMode) $('video').src = '/api/frame?t=' + Date.now();
      }
      updateCamera();
      if (!['starting', 'live', 'hold', 'waiting', 'minimized', 'closed', 'missing'].includes(state.cameraState)) return;
      await new Promise(resolve => setTimeout(resolve, 400));
    } catch {
      if (generation !== state.cameraGeneration) return;
      pollErrors += 1;
      if (pollErrors >= 12) { state.cameraState = 'error'; updateCamera(); return; }
      await new Promise(resolve => setTimeout(resolve, Math.min(1500, 250 * pollErrors)));
    }
  }
}

async function startCamera() {
  const generation = ++state.cameraGeneration;
  if (location.protocol === 'file:') { state.cameraState = 'localOnly'; updateCamera(); return; }
  state.cameraState = 'starting';
  state.streamActive = false;
  streamErrorCount = 0;
  streamFallbackMode = false;
  updateCamera();
  try {
    const response = await fetchWithTimeout('/api/camera/start', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(buildSourcePayload())
    }, 6000);
    if (!response.ok) throw Error('start');
    await pollCameraLoop(generation);
  } catch {
    if (generation === state.cameraGeneration) { state.cameraState = 'error'; updateCamera(); }
  }
}

function stopCamera() {
  const running = state.cameraState !== 'idle';
  state.cameraGeneration++;
  state.cameraState = 'idle';
  state.peopleCount = 0;
  state.liveFps = 0;
  state.streamActive = false;
  streamFallbackMode = false;
  streamErrorCount = 0;
  if (streamReconnectTimer) { clearTimeout(streamReconnectTimer); streamReconnectTimer = null; }
  const img = $('video');
  img.src = '';
  img.removeAttribute('src');
  if (running && location.protocol !== 'file:') {
    fetch('/api/camera/stop', {method: 'POST', keepalive: true}).catch(() => {});
  }
  if (state.mode === 'live') updateCamera();
}

function computeClickNormCoords(ev, img) {
  const rect = img.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const natW = img.naturalWidth || rect.width, natH = img.naturalHeight || rect.height;
  const boxRatio = rect.width / rect.height, imgRatio = natW / natH;
  const fit = img.dataset.fit || 'contain';
  let drawW = rect.width, drawH = rect.height, offX = 0, offY = 0;
  if (fit === 'contain') {
    if (imgRatio > boxRatio) { drawH = rect.width / imgRatio; offY = (rect.height - drawH) / 2; }
    else { drawW = rect.height * imgRatio; offX = (rect.width - drawW) / 2; }
  } else if (fit === 'cover') {
    if (imgRatio > boxRatio) { drawW = rect.height * imgRatio; offX = (rect.width - drawW) / 2; }
    else { drawH = rect.width / imgRatio; offY = (rect.height - drawH) / 2; }
  }
  const normX = (ev.clientX - rect.left - offX) / drawW;
  const normY = (ev.clientY - rect.top - offY) / drawH;
  return (normX < 0 || normX > 1 || normY < 0 || normY > 1) ? null : {normX, normY};
}

$('video').addEventListener('click', async ev => {
  if (state.mode !== 'live' || state.cameraState !== 'live') return;
  if (!state.droneStatus.connected) {
    $('notice').textContent = t('c2NeedConnect');
    if (GCS.openDroneConnModal) GCS.openDroneConnModal();
    return;
  }
  const coords = computeClickNormCoords(ev, $('video'));
  if (!coords) return;
  try {
    const r = await fetch('/api/target/click', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({norm_x: coords.normX, norm_y: coords.normY})
    });
    const data = await r.json();
    if (data.drone) state.droneStatus = data.drone;
    if (data.ok && data.ack) {
      const msg = '[' + data.ack.status + '] ' + data.ack.message;
      $('c2AckMsg').textContent = msg; $('notice').textContent = msg;
    } else if (data.message) {
      $('c2AckMsg').textContent = data.message; $('notice').textContent = data.message;
    }
    if (GCS.renderDroneStatus) GCS.renderDroneStatus();
    updateCamera();
  } catch {}
});

function applyVideoFit(val, persist = true) {
  const modeVal = ['contain', 'cover', 'fill'].includes(val) ? val : 'contain';
  $('video').dataset.fit = modeVal;
  $('videoFit').value = modeVal;
  if (persist) { try { localStorage.setItem('gcs_video_fit', modeVal); } catch {} }
}

function openVideoAiModal() {
  syncModelOptionLabels();
  syncSourceInputs();
  $('videoAiDialog').showModal();
}

try { applyVideoFit(localStorage.getItem('gcs_video_fit') || 'contain', false); }
catch { applyVideoFit('contain', false); }

function onSourceInputEdit() {
  if ($('sourceType').value !== 'rtsp') return;
  const val = $('sourceInput').value.trim();
  const host = extractHostFromUrl(val);
  if (host) {
    savedRtspUrl = val;
    if ($('c2Host') && $('c2Host').value.trim() !== host) {
      $('c2Host').value = host;
    }
  }
  if ($('streamProbeMsg')) $('streamProbeMsg').hidden = true;
  saveConnectionPrefs();
}

$('videoFit').onchange = ev => applyVideoFit(ev.target.value, true);
$('videoAiBtn').onclick = openVideoAiModal;
$('closeVideoAiDialog').onclick = () => $('videoAiDialog').close();
$('videoAiForm').onsubmit = ev => { ev.preventDefault(); $('videoAiDialog').close(); syncSourceInputs(); saveConnectionPrefs(); startCamera(); };
$('sourceType').onchange = () => { syncSourceInputs(); saveConnectionPrefs(); };
$('sourceInput').addEventListener('input', onSourceInputEdit);
$('sourceInput').addEventListener('change', onSourceInputEdit);
if ($('testStreamBtn')) $('testStreamBtn').onclick = probeStream;
$('startCamera').onclick = startCamera;
$('stopCamera').onclick = stopCamera;

Object.assign(GCS, {
  extractHostFromUrl, replaceUrlHost, saveConnectionPrefs, loadConnectionPrefs,
  sourceChipText, syncSourceInputs, syncRtspHostFromDrone, probeStream, loadOptions,
  updateCamera, startCamera, stopCamera, openVideoAiModal, applyVideoFit
});
})();
