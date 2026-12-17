(function () {
'use strict';

const GCS = window.GCS;
const {$, state, t, canvas} = GCS;
const {drawing, dot, polyline, grid, label, drone} = canvas;
const {clamp} = geometry;

const plan = [[.19, .77], [.28, .66], [.68, .66], [.68, .54], [.28, .54], [.28, .42], [.68, .42], [.68, .30], [.28, .30]];
const delivery = [[.28, .30], [.51, .36], [.75, .29], [.83, .45]];

function pathPart(points, fraction) {
  const cursor = clamp(fraction, 0, 1) * (points.length - 1);
  const index = Math.floor(cursor), tail = cursor - index;
  if (index >= points.length - 1) return points;
  const a = points[index], b = points[index + 1];
  return points.slice(0, index + 1).concat([[a[0] + (b[0] - a[0]) * tail, a[1] + (b[1] - a[1]) * tail]]);
}

function terrain(ctx, w, h, detail = false) {
  grid(ctx, w, h, detail ? 40 : 52);
  ctx.save(); ctx.scale(w, h);
  ctx.fillStyle = '#344a3c';
  ctx.beginPath(); ctx.moveTo(0, .05); ctx.lineTo(.26, .02); ctx.lineTo(.37, .21); ctx.lineTo(.16, .52); ctx.lineTo(0, .53); ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.moveTo(.63, .77); ctx.lineTo(.87, .69); ctx.lineTo(1, .74); ctx.lineTo(1, 1); ctx.lineTo(.57, 1); ctx.closePath(); ctx.fill();
  ctx.fillStyle = '#315c6a'; ctx.beginPath(); ctx.moveTo(.77, 0);
  ctx.bezierCurveTo(.66, .19, .91, .22, .93, .44); ctx.bezierCurveTo(.96, .64, .57, .83, .60, 1);
  ctx.lineTo(.47, 1); ctx.bezierCurveTo(.43, .79, .83, .62, .82, .44); ctx.bezierCurveTo(.80, .31, .55, .19, .66, 0); ctx.fill();
  ctx.fillStyle = '#3c71808c'; ctx.beginPath(); ctx.moveTo(.72, .12); ctx.lineTo(.87, .24); ctx.lineTo(.98, .38); ctx.lineTo(.91, .56);
  ctx.lineTo(.77, .69); ctx.lineTo(.63, .71); ctx.lineTo(.69, .57); ctx.lineTo(.78, .46); ctx.lineTo(.71, .29); ctx.lineTo(.57, .15); ctx.closePath(); ctx.fill();
  ctx.restore();
  polyline(ctx, [[.04 * w, .86 * h], [.24 * w, .72 * h], [.38 * w, .62 * h], [.53 * w, .57 * h], [.95 * w, .54 * h]], '#83908c', 8);
  polyline(ctx, [[.10 * w, .12 * h], [.37 * w, .34 * h], [.46 * w, .60 * h], [.50 * w, .95 * h]], '#83908c', 6);
  for (const [x, y] of [[.13, .26], [.17, .30], [.22, .35], [.27, .33], [.47, .44], [.51, .46], [.53, .48], [.31, .62], [.34, .65], [.55, .71], [.63, .66], [.77, .34], [.89, .70]]) {
    ctx.fillStyle = '#a99887'; ctx.fillRect(w * x, h * y, 17, 11);
    ctx.strokeStyle = '#5d554e'; ctx.lineWidth = .8; ctx.strokeRect(w * x, h * y, 17, 11);
  }
}

function drawPreview() {
  const {ctx, width: w, height: h} = drawing($('preview'));
  const isDelivery = state.demoTime >= 21;
  if (!isDelivery) {
    terrain(ctx, w, h, true);
    ctx.strokeStyle = '#fffffff0'; ctx.lineWidth = 1; ctx.strokeRect(.07 * w, .10 * h, .86 * w, .80 * h);
    polyline(ctx, [[w * .45, h * .5], [w * .55, h * .5]], '#fff', 1);
    polyline(ctx, [[w * .5, h * .43], [w * .5, h * .57]], '#fff', 1);
    const x = w * .59, y = h * .43;
    dot(ctx, x, y - 8, 5, '#ffb16a');
    polyline(ctx, [[x, y - 2], [x, y + 13]], '#ffb16a', 8);
    if (state.demoTime >= 11) {
      ctx.lineWidth = 2; ctx.strokeStyle = '#bc5e12'; ctx.strokeRect(x - 15, y - 18, 30, 39);
      label(ctx, t('person'), x + 21, y - 18, '#fff3e1', '#7e420e');
    }
  } else {
    grid(ctx, w, h, 36);
    const amount = clamp((state.demoTime - 24) / 4, 0, 1), x = w * .50, y = h * .30;
    ctx.fillStyle = '#718997'; ctx.fillRect(x - 44, y - 23, 88, 16);
    ctx.fillStyle = '#497185'; ctx.fillRect(x - 10, y - 7, 20, 16);
    polyline(ctx, [[x - 9, y + 5], [x - 24 - amount * 13, y + 39], [x - 16 - amount * 16, y + 53]], '#a1b8c5', 5);
    polyline(ctx, [[x + 9, y + 5], [x + 24 + amount * 13, y + 39], [x + 16 + amount * 16, y + 53]], '#a1b8c5', 5);
    const packageY = y + 40 + amount * (h * .50 - 43);
    ctx.fillStyle = '#117a6d'; ctx.fillRect(x - 14, packageY, 28, 20);
    ctx.fillStyle = 'white'; ctx.fillRect(x - 2, packageY + 3, 4, 14); ctx.fillRect(x - 7, packageY + 8, 14, 4);
    polyline(ctx, [[w * .26, h * .86], [w * .74, h * .86]], '#79a1a5', 2, [5, 5]);
    label(ctx, t(amount === 1 ? 'released' : 'gripper'), 12, 12);
  }
}

function drawDemo() {
  const {ctx, width: w, height: h} = drawing($('map'));
  const dt = state.demoTime;
  terrain(ctx, w, h);
  const relative = ([x, y]) => [w * x, h * y];
  const travelled = pathPart(plan, dt / 20);
  ctx.fillStyle = '#2aa38c20'; ctx.fillRect(.25 * w, .23 * h, .47 * w, .49 * h);
  ctx.strokeStyle = '#2c8d7e'; ctx.lineWidth = 1.3; ctx.setLineDash([6, 4]); ctx.strokeRect(.25 * w, .23 * h, .47 * w, .49 * h); ctx.setLineDash([]);
  polyline(ctx, plan.map(relative), '#a3b9cc', 2, [5, 7]);
  polyline(ctx, travelled.map(relative), '#57dcba38', 25);
  polyline(ctx, travelled.map(relative), '#77ebcd', 3.5);
  const relief = dt >= 21 ? pathPart(delivery, (dt - 21) / 7) : [];
  if (relief.length) polyline(ctx, relief.map(relative), '#b0d6fd', 3, [5, 3]);
  dot(ctx, .19 * w, .77 * h, 5, '#527381', '#fff');
  label(ctx, t('launch'), .19 * w - 10, .77 * h + 11);
  if (dt >= 11) {
    dot(ctx, .54 * w, .46 * h, 8, '#c36a20', '#fff', 2);
    label(ctx, t('person'), .54 * w + 12, .46 * h - 9, '#fff3e1', '#7e420e');
  }
  if (dt >= 21) {
    dot(ctx, .83 * w, .45 * h, 9, '#177f71', '#fff', 2);
    label(ctx, t('drop'), .83 * w - 75, .45 * h + 15);
  }
  drone(ctx, ...relative((relief.length ? relief : travelled).at(-1)));
  label(ctx, '↑ N', w - 49, 12);
  drawPreview();
  const phase = dt >= 21 ? 2 : dt >= 11 ? 1 : 0;
  const key = [state.lang, dt >= 30, phase, state.playing, dt === 0].join('/');
  if (key !== state.phaseKey) {
    state.phaseKey = key;
    $('phaseTitle').textContent = t(dt >= 30 ? 'complete' : ['scan', 'detect', 'deliver'][phase]);
    $('phaseBody').textContent = t(['scanText', 'detectText', 'deliverText'][phase]);
    $('statusMark').dataset.phase = phase === 1 ? 'detected' : '';
    document.querySelectorAll('[data-time]').forEach((el, i) => el.setAttribute('aria-pressed', String(i === phase)));
    $('play').textContent = t(state.playing ? 'pause' : dt >= 30 ? 'replay' : dt > 0 ? 'resume' : 'play');
  }
  $('seek').value = dt;
  $('time').textContent = '0:' + String(Math.floor(dt)).padStart(2, '0') + ' / 0:30';
}

function runDemo(now) {
  if (!state.playing || state.mode !== 'demo') return;
  state.demoTime = clamp(state.demoTime + (now - state.tick) / 1000, 0, 30);
  state.tick = now;
  if (state.demoTime >= 30) state.playing = false;
  drawDemo();
  if (state.playing) requestAnimationFrame(runDemo);
}

function setTime(time) {
  state.playing = false;
  state.demoTime = time;
  drawDemo();
}

$('play').onclick = () => {
  if (state.playing) { state.playing = false; drawDemo(); return; }
  if (state.demoTime >= 30) state.demoTime = 0;
  state.playing = true;
  state.tick = performance.now();
  requestAnimationFrame(runDemo);
  drawDemo();
};
$('seek').oninput = ev => setTime(Number(ev.target.value));
document.querySelectorAll('[data-time]').forEach(btn => {
  btn.onclick = () => setTime(Number(btn.dataset.time));
});

Object.assign(GCS, {drawDemo, drawPreview, runDemo, setTime});
})();
