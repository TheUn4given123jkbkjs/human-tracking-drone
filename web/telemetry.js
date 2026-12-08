'use strict';
const $ = id => document.getElementById(id);

const TRACK_COLORS = ['#d97736', '#3898d8'];
const SPIKE_COLORS = ['#ef4444', '#a855f7'];
let lastSnap = null;
let isLight = false;
let activeEventFilter = 'ALL';

function resizeCanvas(canvas) {
  const w = canvas.clientWidth || 800;
  const h = canvas.clientHeight || 160;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const pw = Math.max(1, Math.round(w * dpr));
  const ph = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, w, h};
}

function drawPlot(canvas, snap, rawKey, stbKey, yLabel) {
  const {ctx, w, h} = resizeCanvas(canvas);
  const bg = isLight ? '#ffffff' : '#0c1520';
  const gridCol = isLight ? '#e2e8f0' : '#1f3142';
  const textCol = isLight ? '#2c3e50' : '#b7cad9';
  const axisCol = isLight ? '#94a3b8' : '#354e63';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 62, padR = 16, padT = 22, padB = 22;
  const pw = Math.max(20, w - padL - padR);
  const ph = Math.max(20, h - padT - padB);

  ctx.fillStyle = textCol;
  ctx.font = '600 12px Segoe UI, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(yLabel, padL, 4);

  const frames = snap?.frames || [];
  const ids = snap?.selected_ids || [];
  if (!frames.length || !ids.length) {
    ctx.fillStyle = textCol;
    ctx.globalAlpha = 0.65;
    ctx.font = '500 13px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Đang chờ luồng Video AI từ cửa sổ Drone Dashboard…', w / 2, h / 2);
    ctx.globalAlpha = 1;
    return;
  }

  let minY = Infinity, maxY = -Infinity;
  for (const tid of ids) {
    const s = snap.series[String(tid)];
    if (!s) continue;
    for (const arr of [s[rawKey], s[stbKey]]) {
      for (const v of arr) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          if (v < minY) minY = v;
          if (v > maxY) maxY = v;
        }
      }
    }
  }
  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) { minY = 0; maxY = 100; }
  const spanY = Math.max(10, maxY - minY);
  minY -= spanY * 0.12;
  maxY += spanY * 0.12;

  const n = frames.length;
  const xAt = i => padL + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
  const yAt = v => padT + ph - ((v - minY) / (maxY - minY)) * ph;

  const cross = snap.crossovers || [];
  ctx.fillStyle = isLight ? 'rgba(255, 243, 205, 0.7)' : 'rgba(234, 179, 8, 0.14)';
  for (let i = 0; i < n; i++) {
    if (cross[i]) {
      const x0 = xAt(i);
      const stepW = n > 1 ? pw / (n - 1) : 6;
      ctx.fillRect(x0 - stepW / 2, padT, stepW + 1, ph);
    }
  }

  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  ctx.fillStyle = textCol;
  ctx.font = '11px Consolas, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY);
    const yy = yAt(val);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
    ctx.fillText(String(Math.round(val)), padL - 7, yy);
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = Math.min(8, Math.max(2, Math.floor(pw / 110)));
  for (let k = 0; k <= xTicks; k++) {
    const idx = Math.min(n - 1, Math.round((k / xTicks) * (n - 1)));
    const xx = xAt(idx);
    ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + ph); ctx.stroke();
    ctx.fillText('f' + frames[idx], xx, padT + ph + 4);
  }

  ctx.strokeStyle = axisCol;
  ctx.strokeRect(padL, padT, pw, ph);

  ids.forEach((tid, idx) => {
    const s = snap.series[String(tid)];
    if (!s) return;
    const col = TRACK_COLORS[idx % TRACK_COLORS.length];
    const spCol = SPIKE_COLORS[idx % SPIKE_COLORS.length];
    const rawArr = s[rawKey], stbArr = s[stbKey], ffArr = s.ff, occArr = s.occ_ff || [], spArr = s.sp;

    // 1. Raw YOLO (nét đứt)
    ctx.save();
    ctx.strokeStyle = col; ctx.globalAlpha = 0.35; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = rawArr[i];
      if (v === null || v === undefined) { started = false; continue; }
      const xx = xAt(i), yy = yAt(v);
      if (!started) { ctx.moveTo(xx, yy); started = true; } else ctx.lineTo(xx, yy);
    }
    ctx.stroke(); ctx.restore();

    // 2. 1€ Stabilized (nét liền)
    ctx.save();
    ctx.strokeStyle = col; ctx.lineWidth = 2.0;
    ctx.beginPath(); started = false;
    for (let i = 0; i < n; i++) {
      const v = stbArr[i];
      if (v === null || v === undefined) { started = false; continue; }
      const xx = xAt(i), yy = yAt(v);
      if (!started) { ctx.moveTo(xx, yy); started = true; } else ctx.lineTo(xx, yy);
    }
    ctx.stroke(); ctx.restore();

    // 3. Forward-Fill thường (× đỏ/tím) vs Occlusion-Aware Hold (▲ xanh ngọc)
    for (let i = 0; i < n; i++) {
      if (!ffArr[i] || stbArr[i] === null || stbArr[i] === undefined) continue;
      const xx = xAt(i), yy = yAt(stbArr[i]);
      ctx.save();
      if (occArr[i]) {
        ctx.fillStyle = '#2fbf9f';
        ctx.beginPath();
        ctx.moveTo(xx, yy - 4.5); ctx.lineTo(xx + 4, yy + 3.5); ctx.lineTo(xx - 4, yy + 3.5);
        ctx.closePath(); ctx.fill();
      } else {
        ctx.strokeStyle = spCol; ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(xx - 3.5, yy - 3.5); ctx.lineTo(xx + 3.5, yy + 3.5);
        ctx.moveTo(xx + 3.5, yy - 3.5); ctx.lineTo(xx - 3.5, yy + 3.5);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Spike bất thường (◇)
    ctx.save();
    ctx.strokeStyle = spCol; ctx.lineWidth = 1.6;
    for (let i = 0; i < n; i++) {
      if (!spArr[i]) continue;
      const v = (rawArr[i] !== null && rawArr[i] !== undefined) ? rawArr[i] : stbArr[i];
      if (v === null || v === undefined) continue;
      const xx = xAt(i), yy = yAt(v);
      ctx.beginPath();
      ctx.moveTo(xx, yy - 5.5); ctx.lineTo(xx + 5.5, yy);
      ctx.lineTo(xx, yy + 5.5); ctx.lineTo(xx - 5.5, yy);
      ctx.closePath(); ctx.stroke();
    }
    ctx.restore();
  });
}

function drawMultiLine(canvas, frames, lines, yLabel) {
  const {ctx, w, h} = resizeCanvas(canvas);
  const bg = isLight ? '#ffffff' : '#0c1520';
  const gridCol = isLight ? '#e2e8f0' : '#1f3142';
  const textCol = isLight ? '#2c3e50' : '#b7cad9';
  const axisCol = isLight ? '#94a3b8' : '#354e63';
  ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

  const padL = 50, padR = 14, padT = 22, padB = 20;
  const pw = Math.max(20, w - padL - padR);
  const ph = Math.max(20, h - padT - padB);
  ctx.fillStyle = textCol; ctx.font = '600 11px Segoe UI, sans-serif';
  ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText(yLabel, padL, 4);

  const n = frames?.length || 0;
  if (!n) return;

  let maxY = 1;
  for (const ln of lines) {
    for (const v of (ln.data || [])) {
      if (Number.isFinite(v) && v > maxY) maxY = v;
    }
  }
  maxY *= 1.15;
  const xAt = i => padL + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
  const yAt = v => padT + ph - (Math.max(0, v) / maxY) * ph;

  ctx.strokeStyle = gridCol; ctx.lineWidth = 1;
  ctx.fillStyle = textCol; ctx.font = '10px Consolas, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let k = 0; k <= 3; k++) {
    const val = (k / 3) * maxY;
    const yy = yAt(val);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
    ctx.fillText(val >= 10 ? String(Math.round(val)) : val.toFixed(1), padL - 6, yy);
  }
  ctx.strokeStyle = axisCol; ctx.strokeRect(padL, padT, pw, ph);

  for (const ln of lines) {
    const arr = ln.data || [];
    ctx.save();
    ctx.strokeStyle = ln.color; ctx.lineWidth = ln.width || 1.7;
    ctx.beginPath();
    for (let i = 0; i < Math.min(n, arr.length); i++) {
      const xx = xAt(i), yy = yAt(arr[i] || 0);
      if (i === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
    }
    ctx.stroke(); ctx.restore();
  }
}

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderLayersStrip(snap) {
  const L = snap.layers_latest || {};
  const l1 = L.l1_source || {}, l2 = L.l2_pan || {}, l3 = L.l3_yolo || {};
  const l4 = L.l4_memory || {}, l5 = L.l5_stabilizer || {}, l6 = L.l6_c2 || {}, l7 = L.l7_output || {};

  $('l1Val').textContent = (l1.fps ?? snap.fps ?? 0).toFixed(1) + ' FPS';
  $('l1Sub').textContent = (l1.dt_ms ?? 0).toFixed(1) + 'ms · ' + (l1.res || '—');

  $('l2Val').textContent = (l2.mag ?? 0).toFixed(1) + ' px';
  $('l2Sub').textContent = 'dx:' + (l2.dx ?? 0) + ' dy:' + (l2.dy ?? 0) + ' · ' + (l2.ms ?? 0).toFixed(2) + 'ms';

  $('l3Val').textContent = (l3.n_raw ?? 0) + ' raw';
  $('l3Sub').textContent = 'inf:' + (l3.inf_ms ?? 0).toFixed(1) + 'ms · post:' + (l3.post_ms ?? 0).toFixed(1) + 'ms';

  $('l4Val').textContent = (l4.active ?? 0) + ' act / ' + (l4.lost ?? 0) + ' lost';
  $('l4Sub').textContent = 'proto:' + (l4.proto_total ?? 0) + ' · ' + (l4.ms ?? 0).toFixed(2) + 'ms';

  $('l5Val').textContent = 'H:' + (l5.hold ?? 0) + ' · OCC:' + (l5.occ_hold ?? 0);
  $('l5Sub').textContent = 'sp:' + (l5.spikes ?? 0) + ' · ' + (l5.ms ?? 0).toFixed(2) + 'ms';

  $('l6Val').textContent = l6.locked_id ? ('LOCK #' + l6.locked_id) : 'SEARCH';
  $('l6Sub').textContent = l6.fsm || 'SEARCH_ALL_IDS';

  $('l7Val').textContent = (l7.encode_ms ?? 0).toFixed(1) + ' ms';
  $('l7Sub').textContent = (l7.recording ? 'REC q:' + (l7.h264_q ?? 0) : 'Preview only');
}

function renderLayer4Forensics(snap) {
  const evs = snap.session_events || [];
  const total = snap.session_event_total || 0;
  const counts = snap.event_counts || {};
  const remaps = (counts.REMAP_CHANGE || 0) + (counts.ID_PINGPONG || 0);
  $('kRemap').textContent = String(remaps);
  $('kRemap').className = remaps > 0 ? 'bad' : 'good';

  $('l4Title').textContent = 'Tầng 4 · Truy vết Re-ID & Ngân hàng Góc nhìn (Toàn phiên — ' + total + ' sự kiện)';

  // Bản đồ Prototype góc nhìn theo từng track (kèm anchor_frame!)
  const bank = snap.prototype_bank || {};
  const keys = Object.keys(bank).sort((a, b) => Number(a) - Number(b));
  if (!keys.length) {
    $('protoList').innerHTML = '<span style="font-size:.75rem;color:var(--muted)">Chưa có prototype góc nhìn nào được lưu…</span>';
  } else {
    $('protoList').innerHTML = keys.slice(0, 16).map(tid => {
      const info = bank[tid];
      const cls = info.status === 'lost' ? 'proto-card lost' : 'proto-card';
      const chips = (info.prototypes || []).map(p =>
        '<span class="proto-chip" title="mode=' + escHtml(p.mode) + '">f' + escHtml(p.anchor_frame) + '(×' + escHtml(p.count) + ')</span>'
      ).join('');
      return '<div class="' + cls + '"><b>#' + escHtml(tid) + '</b> [' + escHtml(info.count) + '/10]' + chips + '</div>';
    }).join('');
  }

  // Bảng sự kiện (mới nhất lên đầu)
  if (!evs.length) {
    $('evBody').innerHTML = '<tr><td colspan="4" style="color:var(--muted);text-align:center;padding:12px">Chưa có sự kiện phù hợp bộ lọc.</td></tr>';
    return;
  }
  const badgeFor = t => {
    if (t === 'REMAP_CHANGE' || t === 'ID_PINGPONG' || t === 'REID_AMBIGUOUS') return 'b-remap';
    if (t === 'REID_OK') return 'b-reid';
    if (t === 'PROTO_ADD') return 'b-padd';
    if (t === 'PROTO_MERGE' || t === 'TENTATIVE_WAIT') return 'b-pmerge';
    if (t === 'PROTO_REJECT' || t === 'EMA_LOCKED' || t === 'BORDER_CLIP_SKIP') return 'b-prej';
    return 'b-new';
  };
  const rows = [];
  for (let i = evs.length - 1; i >= Math.max(0, evs.length - 120); i--) {
    const e = evs[i];
    const et = String(e.type || 'INFO');
    rows.push(
      '<tr><td>f' + escHtml(e.f) + '</td><td>' + Number(e.t || 0).toFixed(1) + 's</td>' +
      '<td><span class="badge ' + badgeFor(et) + '">' + escHtml(et) + '</span></td>' +
      '<td class="msg">' + escHtml(e.detail || '') + '</td></tr>'
    );
  }
  $('evBody').innerHTML = rows.join('');
}

function renderAll(snap) {
  lastSnap = snap;
  const st = String(snap.state || 'idle').toUpperCase();
  $('liveBadge').textContent = st + (snap.source_type ? ' · ' + snap.source_type.toUpperCase() : '');
  $('liveBadge').className = 'chip' + (snap.state === 'live' ? '' : ' warn');

  $('kCov').textContent = snap.raw_coverage_pct.toFixed(1) + '% → ' + snap.stab_coverage_pct.toFixed(1) + '%';
  $('kFf').textContent = String(snap.ff_events || 0) + ' (OCC:' + (snap.occ_ff_events || 0) + ')';
  $('kSpike').textContent = String(snap.spike_events || 0);
  const jr = Number(snap.jitter_reduction_pct || 0);
  $('kJitter').textContent = (jr >= 0 ? '-' : '+') + Math.abs(jr).toFixed(1) + '%';
  $('kFps').textContent = Number(snap.fps || 0).toFixed(1) + ' · ' + (snap.total_frames || 0) + 'f · ' + (snap.total_tracked_ids || 0) + ' ID';

  const ids = snap.selected_ids || [];
  $('chartTitle').textContent = 'Tầng 5 · BBOX Flagging Check (' + (snap.model || 'yolo26n_merged') + ', N=' + (snap.frames?.length || 0) + ')';

  const recTxt = snap.record_path ? ('Đang ghi: ' + snap.record_path) : ('Video: ' + (snap.videos_dir || 'outputs/videos'));
  $('pathsInfo').textContent = recTxt + '  |  Telemetry: ' + (snap.telemetry_dir || 'outputs/telemetry');

  const legendItems = ids.map((id, i) => {
    const col = TRACK_COLORS[i % TRACK_COLORS.length];
    const tag = id === snap.locked_id ? ('LOCK #' + id) : ('#' + id);
    const s = snap.series[String(id)] || {};
    return '<span><i class="sw" style="background:' + col + '"></i>' + tag + ' (FF:' + (s.ff_count || 0) + ', OCC:' + (s.occ_ff_count || 0) + ', Sp:' + (s.sp_count || 0) + ')</span>';
  });
  legendItems.push('<span style="color:var(--muted)"><i class="sw dash"></i>Raw YOLO</span>');
  legendItems.push('<span style="color:#ef4444">× HOLD</span>');
  legendItems.push('<span style="color:#2fbf9f">▲ OCC-HOLD</span>');
  legendItems.push('<span style="color:#f59e0b">◇ Spike</span>');
  legendItems.push('<span style="color:#eab308">■ Giao thoa</span>');
  $('legend').innerHTML = legendItems.join('');

  renderLayersStrip(snap);
  drawPlot($('plotX'), snap, 'rx', 'sx', 'Tọa độ X tâm bbox (px)');
  drawPlot($('plotY'), snap, 'ry', 'sy', 'Tọa độ Y tâm bbox (px)');
  drawPlot($('plotL'), snap, 'rL', 'sL', 'Độ dài cạnh bbox L = √(w·h) (px)');

  const ls = snap.layer_series || {};
  drawMultiLine($('plotLat'), snap.frames, [
    {data: ls.inf_ms, color: '#e69b3a', width: 1.8},
    {data: ls.track_ms, color: '#a855f7', width: 1.5},
    {data: ls.encode_ms, color: '#3898d8', width: 1.4},
  ], 'Độ trễ xử lý từng tầng (ms)');
  drawMultiLine($('plotPan'), snap.frames, [
    {data: ls.pan_mag, color: '#2fbf9f', width: 1.8},
    {data: ls.lost_cnt, color: '#ef4444', width: 1.4},
  ], 'Biên độ lia camera |Pan| (px) & Số track Lost (đỏ)');

  renderLayer4Forensics(snap);
}

let telemetryInFlight = false;
let telemetryErrCount = 0;
let lastRenderKey = '';

async function pollTelemetry(forceRedraw = false) {
  if (location.protocol === 'file:' || telemetryInFlight) return;
  telemetryInFlight = true;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2500);
  try {
    const lim = $('windowSize').value || '600';
    const r = await fetch(
      '/api/telemetry?limit=' + lim + '&event_limit=150&event_filter=' + encodeURIComponent(activeEventFilter),
      {signal: ctrl.signal}
    );
    if (r.ok) {
      const snap = await r.json();
      telemetryErrCount = 0;
      const key = [
        snap.total_frames,
        snap.state,
        snap.session_event_total,
        activeEventFilter,
        lim,
        isLight ? 'L' : 'D',
        snap.locked_id ?? ''
      ].join('|');
      if (forceRedraw || key !== lastRenderKey) {
        lastRenderKey = key;
        renderAll(snap);
      }
    } else {
      throw new Error('http_' + r.status);
    }
  } catch {
    telemetryErrCount += 1;
    if (telemetryErrCount >= 3 && $('liveBadge')) {
      $('liveBadge').textContent = 'DISCONNECTED';
      $('liveBadge').className = 'badge err';
    }
  } finally {
    clearTimeout(timer);
    telemetryInFlight = false;
  }
}

$('evFilters').addEventListener('click', e => {
  const btn = e.target.closest('.pill');
  if (!btn) return;
  activeEventFilter = btn.dataset.f || 'ALL';
  $('evFilters').querySelectorAll('.pill').forEach(p => p.classList.toggle('active', p === btn));
  pollTelemetry(true);
});

$('themeBtn').onclick = () => {
  isLight = !isLight;
  document.body.classList.toggle('light', isLight);
  $('themeBtn').textContent = isLight ? 'Nền tối' : 'Nền sáng';
  lastRenderKey = '';
  if (lastSnap) renderAll(lastSnap);
};

$('clearBtn').onclick = async () => {
  try {
    await fetch('/api/telemetry/clear', {method: 'POST'});
    $('exportStatus').textContent = 'Đã xóa lịch sử biểu đồ & sự kiện.';
    lastRenderKey = '';
    pollTelemetry(true);
  } catch {}
};

$('exportBtn').onclick = async () => {
  $('exportStatus').textContent = 'Đang xuất PNG + JSON (đủ sự kiện toàn phiên)…';
  try {
    const r = await fetch('/api/telemetry/export', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({save_png: true})
    });
    const data = await r.json();
    if (data.ok) {
      $('exportStatus').textContent = 'Đã lưu vào outputs/telemetry/ (' + (data.png_path ? 'PNG + JSON' : 'JSON') + ')';
    }
  } catch {
    $('exportStatus').textContent = 'Lỗi xuất biểu đồ.';
  }
};

window.addEventListener('resize', () => { if (lastSnap) renderAll(lastSnap); });

if (location.protocol !== 'file:') {
  const pulse = () => fetch('/api/pulse').catch(() => {});
  pulse();
  setInterval(pulse, 15000);
  setInterval(pollTelemetry, 200);
  pollTelemetry();
}
