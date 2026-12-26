(function () {
'use strict';

const GCS = window.GCS;
const {$, state, basemaps, t, canvas} = GCS;
const {drawing, dot, polyline, label} = canvas;
const {LIMIT, clamp, wrap, wrappedDelta, project, unproject, metresPerPixel, distance, scanRows} = geometry;

const map = $('map');
const tileNodes = new Map();

const droneTrack = {
  hasFix: false,
  lat: 0, lon: 0, vLat: 0, vLon: 0, heading: 0, alt: 0,
  visLat: 0, visLon: 0, visHeading: 0,
  lastRxMs: 0, lastSourceTs: 0, trail: [], animId: 0, lastAnimMs: 0
};

const worldSize = () => 256 * 2 ** state.zoom;
const shortestAngleDelta = (fromDeg, toDeg) => ((toDeg - fromDeg + 540) % 360) - 180;
const isStale = () => !!state.position && (Date.now() - state.position.timestamp > 60000 || Boolean(state.geoState));
const valid = pt => !!pt && Number.isFinite(pt.lat) && Number.isFinite(pt.lon) && Math.abs(pt.lat) <= LIMIT && Math.abs(pt.lon) <= 180;

function screen(point) {
  const size = worldSize();
  return [map.clientWidth / 2 + wrappedDelta(point.x - state.center.x) * size, map.clientHeight / 2 + (point.y - state.center.y) * size];
}

function world(x, y) {
  const size = worldSize();
  return {x: wrap(state.center.x + (x - map.clientWidth / 2) / size), y: clamp(state.center.y + (y - map.clientHeight / 2) / size, 0, 1)};
}

function ensureDroneAnim() {
  if (!droneTrack.animId && state.mode === 'live' && droneTrack.hasFix) {
    droneTrack.lastAnimMs = performance.now();
    droneTrack.animId = requestAnimationFrame(stepDroneVisual);
  }
}

function ingestDroneGps(gps) {
  if (!gps || !Number.isFinite(gps.lat) || !Number.isFinite(gps.lon)) return;
  if (Math.abs(gps.lat) > LIMIT || Math.abs(gps.lon) > 180) return;
  const srcTs = Number(gps.ts) || Date.now() / 1000;
  if (droneTrack.hasFix && srcTs <= droneTrack.lastSourceTs) return;

  const nowMs = performance.now();
  if (!droneTrack.hasFix) {
    droneTrack.hasFix = true;
    droneTrack.lat = droneTrack.visLat = gps.lat;
    droneTrack.lon = droneTrack.visLon = gps.lon;
    droneTrack.vLat = 0; droneTrack.vLon = 0;
    droneTrack.heading = droneTrack.visHeading = Number(gps.heading) || 0;
    droneTrack.alt = Number(gps.alt) || 0;
    droneTrack.lastRxMs = nowMs; droneTrack.lastSourceTs = srcTs;
    droneTrack.trail = [{lat: gps.lat, lon: gps.lon}];
    ensureDroneAnim();
    return;
  }

  const dt = clamp((nowMs - droneTrack.lastRxMs) / 1000, 0.05, 5.0);
  const predLat = droneTrack.lat + droneTrack.vLat * dt;
  const predLon = droneTrack.lon + droneTrack.vLon * dt;
  const resLat = gps.lat - predLat, resLon = gps.lon - predLon;
  const jumpM = Math.hypot(resLat * 111320, resLon * 111320 * Math.cos(gps.lat * Math.PI / 180));
  if (jumpM > Math.max(90 * dt, 120)) return;

  const alpha = 0.58, beta = 0.24;
  droneTrack.lat = predLat + alpha * resLat;
  droneTrack.lon = predLon + alpha * resLon;
  droneTrack.vLat = clamp(droneTrack.vLat + (beta * resLat) / dt, -0.001, 0.001);
  droneTrack.vLon = clamp(droneTrack.vLon + (beta * resLon) / dt, -0.001, 0.001);
  if (Number.isFinite(gps.heading)) droneTrack.heading = gps.heading;
  else if (Math.hypot(droneTrack.vLat, droneTrack.vLon) > 1e-6) {
    droneTrack.heading = (Math.atan2(droneTrack.vLon, droneTrack.vLat) * 180 / Math.PI + 360) % 360;
  }
  droneTrack.alt = Number(gps.alt) || droneTrack.alt;
  droneTrack.lastRxMs = nowMs; droneTrack.lastSourceTs = srcTs;
  const lastPt = droneTrack.trail.at(-1);
  if (!lastPt || Math.hypot(droneTrack.lat - lastPt.lat, droneTrack.lon - lastPt.lon) > 1.5e-5) {
    droneTrack.trail.push({lat: droneTrack.lat, lon: droneTrack.lon});
    if (droneTrack.trail.length > 45) droneTrack.trail.shift();
  }
  ensureDroneAnim();
}

function stepDroneVisual(nowMs) {
  droneTrack.animId = 0;
  if (state.mode !== 'live' || !droneTrack.hasFix) return;
  const dt = droneTrack.lastAnimMs ? clamp((nowMs - droneTrack.lastAnimMs) / 1000, 0.004, 0.1) : 0.016;
  droneTrack.lastAnimMs = nowMs;

  const ageSec = Math.max(0, (nowMs - droneTrack.lastRxMs) / 1000);
  const dampedDt = (1 - Math.exp(-0.85 * Math.min(ageSec, 3.0))) / 0.85;
  const targetLat = droneTrack.lat + droneTrack.vLat * dampedDt;
  const targetLon = droneTrack.lon + droneTrack.vLon * dampedDt;

  const smooth = 1 - Math.exp(-9.5 * dt);
  droneTrack.visLat += (targetLat - droneTrack.visLat) * smooth;
  droneTrack.visLon += (targetLon - droneTrack.visLon) * smooth;
  droneTrack.visHeading = (droneTrack.visHeading + shortestAngleDelta(droneTrack.visHeading, droneTrack.heading) * smooth + 360) % 360;

  drawLiveCanvas();

  const distRem = Math.hypot(targetLat - droneTrack.visLat, targetLon - droneTrack.visLon);
  const speedMag = Math.hypot(droneTrack.vLat, droneTrack.vLon);
  if ((ageSec < 3.2 && speedMag > 1e-7) || distRem > 1e-7) {
    droneTrack.animId = requestAnimationFrame(stepDroneVisual);
  }
}

function clearTiles() {
  $('tiles').replaceChildren();
  tileNodes.clear();
  state.tilesKey = '';
}

function renderTiles() {
  const provider = basemaps[state.basemap];
  if (!provider || !state.centered) {
    if (tileNodes.size) clearTiles();
    return;
  }
  const tileZoom = Math.min(state.zoom, provider.zoom);
  const tileSize = 256 * 2 ** (state.zoom - tileZoom);
  const size = worldSize(), count = 2 ** tileZoom;
  const left = state.center.x * size - map.clientWidth / 2, top = state.center.y * size - map.clientHeight / 2;
  const now = [state.basemap, state.zoom, left, top, map.clientWidth, map.clientHeight].join('/');
  if (now === state.tilesKey) return;
  state.tilesKey = now;
  const wanted = new Set();
  for (let y = Math.max(0, Math.floor(top / tileSize)); y < Math.min(count, (top + map.clientHeight) / tileSize); y++) {
    for (let x = Math.floor(left / tileSize); x < (left + map.clientWidth) / tileSize; x++) {
      const key = [state.basemap, tileZoom, x, y].join('/');
      wanted.add(key);
      let tile = tileNodes.get(key);
      if (!tile) {
        tile = document.createElement('img'); tile.alt = ''; tile.draggable = false; tile.decoding = 'async';
        tile.addEventListener('error', () => {
          tile.hidden = true;
          if (!state.onlineReported && state.mode === 'live' && basemaps[state.basemap] === provider && tile.isConnected) {
            $('notice').textContent = t('tilesUnavailable');
            state.onlineReported = true;
            state.basemap = 'grid';
            if ($('basemap')) $('basemap').value = 'grid';
            clearTiles();
            drawLive();
          }
        }, {once: true});
        tile.src = provider.tile(tileZoom, (x % count + count) % count, y);
        tileNodes.set(key, tile); $('tiles').append(tile);
      }
      tile.style.width = tile.style.height = tileSize + 'px';
      tile.style.transform = 'translate(' + Math.round(tileSize * x - left) + 'px,' + Math.round(tileSize * y - top) + 'px)';
    }
  }
  for (const [key, tile] of tileNodes) if (!wanted.has(key)) { tile.remove(); tileNodes.delete(key); }
}

function drawDroneMarker(ctx, w, h) {
  if (!droneTrack.hasFix) return;
  if (droneTrack.trail.length >= 2) {
    polyline(ctx, droneTrack.trail.map(p => screen(project(p.lat, p.lon))), '#f5b82e70', 2.5, [4, 4]);
  }
  const [dx, dy] = screen(project(droneTrack.visLat, droneTrack.visLon));
  const ageSec = (performance.now() - droneTrack.lastRxMs) / 1000;
  const isHeld = ageSec >= 3.0 || state.droneStatus.link_state === 'LOST';
  dot(ctx, dx, dy, 17, isHeld ? '#b38b3224' : '#f5b82e34');
  dot(ctx, dx, dy, 9, isHeld ? '#c9972c' : '#f5b82e', '#fff', 2.5);
  ctx.save(); ctx.translate(dx, dy); ctx.rotate((droneTrack.visHeading * Math.PI) / 180);
  ctx.fillStyle = '#1b1400'; ctx.beginPath();
  ctx.moveTo(0, -5); ctx.lineTo(4, 4); ctx.lineTo(0, 2); ctx.lineTo(-4, 4); ctx.closePath(); ctx.fill();
  ctx.restore();
  if (dx >= 0 && dx < w && dy >= 0 && dy < h) {
    const altTag = droneTrack.alt > 0 ? ' · ' + Math.round(droneTrack.alt) + 'm' : '';
    const tag = isHeld ? (t('droneHold') + ' · ' + Math.round(ageSec) + 's') : (t('droneMarker') + altTag);
    label(ctx, tag, Math.max(4, Math.min(w - 165, dx + 13)), dy - 26, isHeld ? '#f3e7c9' : '#fff5d6', '#6b4700');
  }
}

function drawLiveCanvas() {
  const {ctx, width: w, height: h} = drawing(map);
  if (!basemaps[state.basemap] || !state.centered) {
    const gap = 58;
    ctx.strokeStyle = '#253743'; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = (-state.center.x * worldSize() + w / 2) % gap; x < w; x += gap) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
    for (let y = (-state.center.y * worldSize() + h / 2) % gap; y < h; y += gap) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
    ctx.stroke();
  }
  if (!state.centered) return;
  label(ctx, '↑ N', w - 101, 11, '#101e2b', '#dae9f0');
  const rect = state.gesture?.type === 'area' ? [state.gesture.from, state.gesture.to] : state.survey;
  if (rect) {
    const [a, b] = rect.map(screen);
    const rx = Math.min(a[0], b[0]), ry = Math.min(a[1], b[1]), rw = Math.abs(a[0] - b[0]), rh = Math.abs(a[1] - b[1]);
    ctx.fillStyle = '#08887825'; ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeStyle = '#0e766c'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 5]); ctx.strokeRect(rx, ry, rw, rh); ctx.setLineDash([]);
  }
  polyline(ctx, state.route.map(screen), '#102724', 6, [8, 5]);
  polyline(ctx, state.route.map(screen), '#6ef2cb', 3, [8, 5]);
  state.route.forEach((point, i) => {
    const [x, y] = screen(point);
    dot(ctx, x, y, 9, '#174d45', '#8df6da');
    ctx.font = '600 10px Segoe UI, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#fff';
    ctx.fillText(String(i + 1), x, y);
  });
  if (state.position) {
    const [x, y] = screen(project(state.position.lat, state.position.lon)), stale = isStale();
    const mpp = metresPerPixel(state.position.lat, worldSize());
    if (Number.isFinite(state.position.accuracy) && mpp > 0) {
      dot(ctx, x, y, Math.min(Math.max(w, h) * 2, state.position.accuracy / mpp), stale ? '#8a7a5a16' : '#167bc520', stale ? '#8a7a5a8c' : '#167bc580', 1);
    }
    dot(ctx, x, y, 7, stale ? '#8e754a' : '#0974c5', '#fff', 2.5);
    if (x >= 0 && x < w && y >= 0 && y < h) label(ctx, t(stale ? 'old' : 'accuracy'), Math.max(4, Math.min(w - 160, x + 11)), y + 11);
  }
  drawDroneMarker(ctx, w, h);
  const mpp = metresPerPixel(unproject(state.center).lat, worldSize());
  const power = 10 ** Math.floor(Math.log10(82 * mpp));
  const metres = [5, 2, 1].map(n => n * power).find(n => n <= 82 * mpp) ?? power;
  const base = h - 21, length = metres / mpp;
  polyline(ctx, [[14, base - 4], [14, base], [14 + length, base], [14 + length, base - 4]], '#d7f5ef', 2);
  label(ctx, metres >= 1000 ? metres / 1000 + ' km' : metres + ' m', 12, base - 29, '#10212e', '#eef9f8');
}

function syncMapControls() {
  $('zoomRange').value = state.zoom;
  $('zoomValue').textContent = state.zoom;
  $('undo').disabled = !state.undo.length;
  $('save').disabled = state.route.length < 1;
}

function drawLive() {
  renderTiles();
  drawLiveCanvas();
  syncMapControls();
}

function updateGeo() {
  const point = state.position ?? (state.centered && state.manual ? unproject(state.center) : null);
  $('coordinates').textContent = point ? point.lat.toFixed(6) + '°, ' + point.lon.toFixed(6) + '°' : '—';
  const stale = isStale();
  const precision = state.position && Number.isFinite(state.position.accuracy) ? ' · ±' + Math.round(state.position.accuracy) + ' m' : '';
  const age = stale ? ' · ' + Math.max(0, Math.round((Date.now() - state.position.timestamp) / 1000)) + ' s' : '';
  $('gpsState').textContent = state.position ? t(stale ? 'old' : 'accuracy') + precision + age : t(state.geoState || (state.manual ? 'manual' : 'unlocated'));
  $('gpsState').dataset.stale = String(stale || Boolean(state.geoState && state.geoState !== 'locating'));
  const total = state.route.reduce((sum, pt, i) => i ? sum + distance(state.route[i - 1], pt) : sum, 0);
  $('routeStats').textContent = state.route.length ? (total >= 1000 ? (total / 1000).toFixed(2) + ' km' : Math.round(total) + ' m') : '';
}

function focusMap(point, fallbackZoom = 17) {
  Object.assign(state.center, project(point.lat, point.lon));
  state.centered = true;
  state.zoom = fallbackZoom;
}

function stopLocation() {
  state.geoGeneration++;
  if (state.watchId !== null) navigator.geolocation.clearWatch(state.watchId);
  state.watchId = null;
  if (state.geoState === 'locating') state.geoState = '';
}

function locate() {
  stopLocation();
  if (!navigator.geolocation) { state.geoState = 'unavailable'; updateGeo(); return; }
  state.geoState = 'locating'; updateGeo();
  const generation = state.geoGeneration;
  let first = true;
  state.watchId = navigator.geolocation.watchPosition(({coords, timestamp}) => {
    if (generation !== state.geoGeneration) return;
    const {latitude: lat, longitude: lon, accuracy} = coords;
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > LIMIT || Math.abs(lon) > 180) {
      state.geoState = 'limit'; updateGeo(); return;
    }
    if (state.position && Number.isFinite(state.position.accuracy) && state.position.accuracy < 80 && Number.isFinite(accuracy) && accuracy > 350) return;
    if (state.position && !first) {
      const ema = (Number.isFinite(accuracy) && accuracy > 80) ? 0.22 : 0.45;
      state.position = {lat: state.position.lat + (lat - state.position.lat) * ema, lon: state.position.lon + (lon - state.position.lon) * ema, accuracy, timestamp};
    } else {
      state.position = {lat, lon, accuracy, timestamp};
    }
    state.geoState = ''; state.manual = false;
    if (first || !state.centered) {
      const useful = Number.isFinite(accuracy) ? Math.max(accuracy, 30) : 30;
      const chosen = clamp(Math.floor(Math.log2(2 * Math.PI * 6378137 * Math.cos(lat * Math.PI / 180) * 80 / (256 * useful))), 8, state.basemap === 'satellite' ? 15 : 17);
      focusMap(state.position, chosen); first = false;
      if (GCS.refresh) GCS.refresh();
    } else {
      drawLive(); updateGeo();
    }
  }, error => {
    if (generation !== state.geoGeneration) return;
    state.geoState = {1: 'denied', 2: 'unavailable', 3: 'timeout'}[error.code] || 'unavailable';
    if (GCS.refresh) GCS.refresh();
  }, {enableHighAccuracy: true, maximumAge: 0, timeout: 12000});
}

function setToolsMenuOpen(open) {
  const dd = $('toolsDropdown'), btn = $('toolsMenuBtn');
  if (!dd || !btn) return;
  dd.hidden = !open;
  btn.setAttribute('aria-expanded', String(Boolean(open)));
}

function setTool(value) {
  state.tool = value;
  map.parentElement.dataset.tool = value;
  ['pan', 'waypoints', 'area'].forEach(id => $(id).setAttribute('aria-pressed', String(id === state.tool)));
  if ($('toolsMenuBtn')) $('toolsMenuBtn').dataset.activeTool = String(state.tool !== 'pan');
  setToolsMenuOpen(false);
  if (GCS.refresh) GCS.refresh();
}

const snapshot = () => ({route: state.route.map(p => ({...p})), survey: state.survey?.map(p => ({...p})) ?? null});
function remember(s = snapshot()) { state.undo.push(s); if (state.undo.length > 25) state.undo.shift(); }

function zoomBy(amount, x = map.clientWidth / 2, y = map.clientHeight / 2) {
  if (state.mode !== 'live' || !state.centered) return;
  const anchor = world(x, y);
  state.zoom = clamp(state.zoom + amount, 3, 19);
  state.center.x = wrap(anchor.x - (x - map.clientWidth / 2) / worldSize());
  state.center.y = clamp(anchor.y - (y - map.clientHeight / 2) / worldSize(), 0, 1);
  drawLive();
}

const pointer = ev => { const b = map.getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; };

map.addEventListener('pointerdown', ev => {
  if (state.mode !== 'live' || !state.centered || state.gesture || ev.button !== 0) return;
  const [x, y] = pointer(ev);
  const hit = state.tool === 'area' ? -1 : state.route.findIndex(p => { const [px, py] = screen(p); return Math.hypot(px - x, py - y) < 14; });
  state.gesture = {id: ev.pointerId, type: hit >= 0 ? 'move' : state.tool, x, y, from: world(x, y), to: world(x, y), center: {...state.center}, hit, prior: snapshot(), moved: false};
  map.setPointerCapture(ev.pointerId);
});
map.addEventListener('pointermove', ev => {
  if (!state.gesture || state.gesture.id !== ev.pointerId) return;
  const [x, y] = pointer(ev), dx = x - state.gesture.x, dy = y - state.gesture.y;
  state.gesture.moved ||= Math.hypot(dx, dy) > 3;
  if (!state.gesture.moved) return;
  if (state.gesture.type === 'pan') {
    state.center.x = wrap(state.gesture.center.x - dx / worldSize());
    state.center.y = clamp(state.gesture.center.y - dy / worldSize(), 0, 1);
  } else if (state.gesture.type === 'area') state.gesture.to = world(x, y);
  else if (state.gesture.type === 'move') state.route[state.gesture.hit] = world(x, y);
  drawLive();
});
map.addEventListener('pointerup', ev => {
  if (!state.gesture || state.gesture.id !== ev.pointerId) return;
  const item = state.gesture; state.gesture = null;
  if (item.type === 'move' && item.moved) remember(item.prior);
  if (item.type === 'waypoints' && !item.moved && state.route.length < 100) { remember(); state.route.push(world(...pointer(ev))); }
  if (item.type === 'area') {
    const [x, y] = pointer(ev);
    if (Math.abs(x - item.x) >= 12 && Math.abs(y - item.y) >= 12) {
      remember(); state.survey = [item.from, world(x, y)]; state.route = scanRows(...state.survey, 22);
    } else $('notice').textContent = t('tooSmall');
  }
  drawLive(); updateGeo();
});
map.addEventListener('pointercancel', () => {
  if (state.gesture?.type === 'move') state.route = state.gesture.prior.route;
  state.gesture = null;
  if (state.mode === 'live') drawLive();
});
map.addEventListener('wheel', ev => {
  if (state.mode === 'live' && state.centered) { ev.preventDefault(); if (!state.gesture) zoomBy(ev.deltaY < 0 ? 1 : -1, ...pointer(ev)); }
}, {passive: false});
map.addEventListener('keydown', ev => {
  if (!state.centered || state.mode !== 'live') return;
  const delta = {ArrowLeft: [-60, 0], ArrowRight: [60, 0], ArrowUp: [0, -60], ArrowDown: [0, 60]}[ev.key];
  if (delta) { ev.preventDefault(); Object.assign(state.center, world(map.clientWidth / 2 + delta[0], map.clientHeight / 2 + delta[1])); drawLive(); }
  if (ev.key === '+' || ev.key === '-') zoomBy(ev.key === '+' ? 1 : -1);
});

function saveRoute() {
  const data = {version: 1, points: state.route.map(unproject), area: state.survey?.map(unproject) ?? null};
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = 'Drone_Route.json'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

async function loadRoute(file) {
  if (!file) return;
  try {
    if (file.size > 100000) throw Error('size');
    const data = JSON.parse(await file.text());
    if (state.mode !== 'live') return;
    if (data.version !== 1 || !Array.isArray(data.points) || !data.points.length || data.points.length > 100 || !data.points.every(valid) ||
        (data.area !== null && (!Array.isArray(data.area) || data.area.length !== 2 || !data.area.every(valid)))) throw Error('route');
    remember(); state.route = data.points.map(p => project(p.lat, p.lon));
    state.survey = data.area?.map(p => project(p.lat, p.lon)) ?? null;
    focusMap(data.points[0]); state.manual = !state.position;
    $('notice').textContent = t('routeLoaded');
    if (GCS.refresh) GCS.refresh();
  } catch { $('notice').textContent = t('invalidRoute'); }
}

$('locate').onclick = locate;
$('plus').onclick = () => zoomBy(1);
$('minus').onclick = () => zoomBy(-1);
$('zoomRange').oninput = ev => zoomBy(Number(ev.target.value) - state.zoom);
$('basemap').onchange = ev => { state.basemap = ev.target.value; state.onlineReported = false; $('notice').textContent = ''; if (GCS.refresh) GCS.refresh(); };
for (const id of ['pan', 'waypoints', 'area']) $(id).onclick = () => setTool(id);
$('undo').onclick = () => { const prev = state.undo.pop(); if (prev) { state.route = prev.route; state.survey = prev.survey; if (GCS.refresh) GCS.refresh(); } setToolsMenuOpen(false); };
$('save').onclick = () => { saveRoute(); setToolsMenuOpen(false); };
$('load').onchange = ev => { loadRoute(ev.target.files[0]); ev.target.value = ''; setToolsMenuOpen(false); };
if ($('toolsMenuBtn')) {
  $('toolsMenuBtn').onclick = ev => { ev.stopPropagation(); setToolsMenuOpen($('toolsDropdown').hidden); };
  document.addEventListener('click', ev => { if ($('tools') && !$('toolsDropdown').hidden && !$('tools').contains(ev.target)) setToolsMenuOpen(false); });
  document.addEventListener('keydown', ev => { if (ev.key === 'Escape' && $('toolsDropdown') && !$('toolsDropdown').hidden) setToolsMenuOpen(false); });
}
$('mapSettings').onclick = () => { $('lat').value = ''; $('lon').value = ''; $('settingsError').textContent = ''; $('settings').showModal(); };
$('cancelSettings').onclick = () => $('settings').close();
$('settingsForm').onsubmit = ev => {
  ev.preventDefault();
  const lat = $('lat').value, lon = $('lon').value;
  if (lat || lon) {
    const pt = {lat: Number(lat), lon: Number(lon)};
    if (!lat || !lon || !valid(pt)) { $('settingsError').textContent = t('invalidCenter'); return; }
    stopLocation();
    if (!state.position) state.geoState = '';
    focusMap(pt); state.manual = !state.position;
  }
  $('notice').textContent = ''; $('settings').close();
  if (GCS.refresh) GCS.refresh();
};

Object.assign(GCS, {
  droneTrack, ingestDroneGps, clearTiles, renderTiles, drawLiveCanvas, drawLive,
  isStale, updateGeo, focusMap, stopLocation, locate, setTool
});
})();
