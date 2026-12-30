(function () {
'use strict';

const GCS = window.GCS;
const {$, state, basemaps, t, language, canvas} = GCS;
const {dot, polyline} = canvas;
const {clamp} = geometry;

function refresh() {
  const demo = state.mode === 'demo';
  $('context').textContent = t(demo ? 'scenario' : 'liveContext');
  $('heading').textContent = t(demo ? 'heading' : 'planning');
  $('panels').dataset.mode = state.mode;
  $('mapMode').textContent = t('scenario');
  $('mapMode').hidden = !demo;
  $('basemap').hidden = demo;
  $('basemap').value = state.basemap;
  $('cameraTitle').textContent = t(demo ? 'droneCamera' : 'liveCamera');
  $('cameraMode').textContent = demo ? t('sampleView') : GCS.sourceChipText();
  for (const id of ['play', 'demoLegend', 'timeline', 'preview', 'missionStatus']) $(id).hidden = !demo;
  for (const id of ['tools', 'zoom', 'locate', 'droneConnBtn', 'videoAiBtn', 'mapSettings', 'liveInfo', 'cameraStatus', 'splitHandle', 'videoFit']) $(id).hidden = demo;
  const provider = basemaps[state.basemap];
  $('attribution').hidden = demo || !provider || !state.centered;
  if (provider) {
    $('attribution').href = provider.link;
    $('attribution').textContent = provider.credit;
  }
  const hasFrame = !demo && state.streamActive && ['live', 'hold', 'waiting', 'minimized'].includes(state.cameraState);
  $('video').hidden = !hasFrame;
  $('videoEmpty').hidden = demo || hasFrame;
  $('demoTab').setAttribute('aria-pressed', String(demo));
  $('liveTab').setAttribute('aria-pressed', String(!demo));
  $('fullscreen').textContent = t(document.fullscreenElement ? 'exitFullscreen' : 'fullscreen');
  $('mapInstruction').textContent = demo ? '' : !state.centered ? t('mapEmpty') :
    t({pan: 'hintPan', waypoints: 'hintWaypoints', area: 'hintArea'}[state.tool]);
  if (demo) {
    GCS.drawDemo();
  } else {
    GCS.drawLive();
    GCS.updateGeo();
    GCS.updateCamera();
    GCS.renderDroneStatus();
  }
}

function setMode(next) {
  if (state.mode === next) return;
  if (next === 'demo' && ['starting', 'live', 'hold', 'minimized'].includes(state.cameraState)) {
    if (!window.confirm(t('confirmStopLive'))) return;
  }
  state.mode = next;
  state.playing = false;
  state.gesture = null;
  if (next === 'demo') {
    GCS.stopLocation();
    GCS.stopCamera();
    GCS.clearTiles();
  }
  refresh();
}

// Coalesce mọi sự kiện resize qua đúng 1 requestAnimationFrame/khung hình (triệt tiêu vẽ 3×/pixel khi kéo #splitHandle)
let resizeRaf = 0;
function scheduleResizeRedraw() {
  if (resizeRaf) return;
  resizeRaf = requestAnimationFrame(() => {
    resizeRaf = 0;
    if (state.mode === 'demo') GCS.drawDemo();
    else GCS.drawLive();
  });
}

const DEFAULT_SPLIT = 62;
let liveSplit = DEFAULT_SPLIT;
function applySplit(pct, persist = true) {
  liveSplit = clamp(Number(pct) || DEFAULT_SPLIT, 22, 78);
  $('panels').style.setProperty('--split', liveSplit.toFixed(2) + '%');
  $('splitHandle').setAttribute('aria-valuenow', String(Math.round(liveSplit)));
  if (persist) {
    try { localStorage.setItem('gcs_live_split', liveSplit.toFixed(2)); } catch {}
  }
  if (state.mode === 'live') scheduleResizeRedraw();
}

try {
  const savedSplit = Number(localStorage.getItem('gcs_live_split'));
  if (Number.isFinite(savedSplit) && savedSplit >= 22 && savedSplit <= 78) liveSplit = savedSplit;
} catch {}
applySplit(liveSplit, false);

let splitDrag = null;
const splitHandle = $('splitHandle');
splitHandle.addEventListener('pointerdown', ev => {
  if (state.mode !== 'live' || ev.button !== 0) return;
  ev.preventDefault();
  splitDrag = ev.pointerId;
  splitHandle.setPointerCapture(ev.pointerId);
  splitHandle.classList.add('active');
  document.body.classList.add('resizing');
});
splitHandle.addEventListener('pointermove', ev => {
  if (splitDrag !== ev.pointerId) return;
  const rect = $('panels').getBoundingClientRect();
  if (rect.width <= 0) return;
  applySplit(((ev.clientX - rect.left) / rect.width) * 100, false);
});
const endSplitDrag = ev => {
  if (splitDrag !== ev.pointerId) return;
  splitDrag = null;
  splitHandle.classList.remove('active');
  document.body.classList.remove('resizing');
  applySplit(liveSplit, true);
};
splitHandle.addEventListener('pointerup', endSplitDrag);
splitHandle.addEventListener('pointercancel', endSplitDrag);
splitHandle.addEventListener('dblclick', () => applySplit(DEFAULT_SPLIT, true));
splitHandle.addEventListener('keydown', ev => {
  if (state.mode !== 'live') return;
  if (ev.key === 'ArrowLeft') { ev.preventDefault(); applySplit(liveSplit - 3, true); }
  else if (ev.key === 'ArrowRight') { ev.preventDefault(); applySplit(liveSplit + 3, true); }
  else if (ev.key === 'Home') { ev.preventDefault(); applySplit(DEFAULT_SPLIT, true); }
});

$('demoTab').onclick = () => setMode('demo');
$('liveTab').onclick = () => setMode('live');
$('vi').onclick = () => language('vi');
$('en').onclick = () => language('en');
$('cs').onclick = () => language('cs');
$('fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.addEventListener('fullscreenchange', refresh);

window.addEventListener('beforeunload', ev => {
  if (['live', 'hold', 'minimized'].includes(state.cameraState) && $('recordVideo') && $('recordVideo').checked) {
    ev.preventDefault();
    ev.returnValue = '';
  }
});
window.addEventListener('pagehide', () => {
  GCS.stopLocation();
  if (!($('recordVideo') && $('recordVideo').checked && ['live', 'hold', 'minimized'].includes(state.cameraState))) {
    GCS.stopCamera();
  }
});

if (location.protocol !== 'file:') {
  const pulse = () => fetch('/api/pulse').catch(() => {});
  pulse();
  setInterval(pulse, 15000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) pulse(); });
}

const ro = new ResizeObserver(scheduleResizeRedraw);
ro.observe($('mapStage'));
ro.observe($('preview').parentElement);

let recentlyStale = false;
setInterval(() => {
  if (state.mode !== 'live') return;
  GCS.updateGeo();
  if (!['live', 'hold', 'waiting', 'minimized'].includes(state.cameraState)) GCS.pollDroneStatus();
  if (recentlyStale !== GCS.isStale()) { recentlyStale = GCS.isStale(); GCS.drawLive(); }
}, 1000);

const brand = $('brand').getContext('2d');
brand.fillStyle = '#16354b'; brand.beginPath(); brand.roundRect(0, 0, 80, 80, 16); brand.fill();
polyline(brand, [[21, 32], [34, 36], [46, 36], [59, 32]], '#fff', 4);
dot(brand, 21, 32, 4, '#fff'); dot(brand, 59, 32, 4, '#fff'); dot(brand, 40, 40, 6, '#fff');
polyline(brand, [[20, 56], [31, 53], [40, 56], [49, 53], [60, 56]], '#73d4c9', 3);

Object.assign(GCS, {refresh, setMode, applySplit});

GCS.focusMap({lat: 10.7769, lon: 106.7009}, 16);
state.manual = true;
GCS.loadConnectionPrefs();
GCS.loadOptions();
GCS.syncC2Inputs();
language('vi');
GCS.syncSourceInputs();
GCS.locate();
})();
