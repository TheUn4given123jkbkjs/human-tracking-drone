(function () {
'use strict';

const GCS = window.GCS;
const {$, state, t, fetchWithTimeout} = GCS;
const {unproject} = geometry;

let dronePollInFlight = false;

function syncC2Inputs(autoScan = false) {
  const isUdp = $('c2Mode').value === 'udp';
  $('scanDrones').hidden = !isUdp;
  $('scanResults').hidden = !isUdp;
  $('manualIpWrap').hidden = !isUdp;
  renderDroneStatus();
  if (isUdp && autoScan && $('droneConnDialog').open) scanDrones();
}

function renderDroneStatus() {
  const st = state.droneStatus || {};
  const badge = $('c2Badge');
  const linkState = st.link_state || 'DISCONNECTED';
  badge.textContent = st.connected ? (st.mode === 'udp' ? 'UDP' : 'MOCK') + ' · ' + linkState : linkState;
  badge.className = 'chip' + (linkState === 'LOST' ? ' danger' : (st.connected ? '' : ' warn'));

  const selectedMode = $('c2Mode').value;
  $('droneConnBtn').setAttribute('aria-pressed', String(!!st.connected));
  $('connectDrone').hidden = (selectedMode === 'udp') || (!!st.connected && st.mode === 'mock');
  $('disconnectDrone').hidden = !st.connected;
  $('pingDrone').hidden = !st.connected;
  $('pingDrone').disabled = !st.connected;
  const hasLock = st.locked_target_id !== null && st.locked_target_id !== undefined;
  $('unlockTarget').hidden = !hasLock;
  $('unlockDialogBtn').hidden = !hasLock;

  $('c2Rtt').textContent = (st.rtt_ms !== null && st.rtt_ms !== undefined) ? st.rtt_ms + ' ms' : '—';
  $('c2TxRx').textContent = (st.tx_count || 0) + '/' + (st.rx_count || 0);
  $('c2Fsm').textContent = st.fsm_state || 'SEARCH_ALL_IDS';
  $('c2Locked').textContent = hasLock ? '#' + st.locked_target_id : '—';
  if (st.center_offset) {
    const dx = st.center_offset.dx >= 0 ? '+' + st.center_offset.dx : String(st.center_offset.dx);
    const dy = st.center_offset.dy >= 0 ? '+' + st.center_offset.dy : String(st.center_offset.dy);
    $('c2Offset').textContent = dx + ', ' + dy;
  } else {
    $('c2Offset').textContent = '—';
  }
  if (st.last_ack && st.last_ack.message) {
    $('c2AckMsg').textContent = '[' + st.last_ack.status + '] ' + st.last_ack.message;
  }

  const mark = $('camMark');
  if (st.fsm_state === 'TARGET_LOCKED') mark.dataset.phase = 'locked';
  else if (st.fsm_state === 'TARGET_LOST_SPIN_SEARCH' || linkState === 'LOST') mark.dataset.phase = 'lost';
  else if (state.peopleCount > 0) mark.dataset.phase = 'detected';
  else mark.dataset.phase = '';
}

async function pollDroneStatus() {
  if (location.protocol === 'file:' || state.mode !== 'live' || dronePollInFlight) return;
  dronePollInFlight = true;
  try {
    const anchor = state.position ?? (state.centered ? unproject(state.center) : null);
    const q = anchor ? ('?lat=' + anchor.lat.toFixed(6) + '&lon=' + anchor.lon.toFixed(6)) : '';
    const r = await fetchWithTimeout('/api/drone/status' + q, {}, 2000);
    if (r.ok) {
      state.droneStatus = await r.json();
      if (state.droneStatus.drone_gps && GCS.ingestDroneGps) GCS.ingestDroneGps(state.droneStatus.drone_gps);
      renderDroneStatus();
      if (GCS.updateCamera) GCS.updateCamera();
    }
  } catch {} finally {
    dronePollInFlight = false;
  }
}

async function connectDrone() {
  if (location.protocol === 'file:') return;
  const payload = {
    mode: $('c2Mode').value,
    host: $('c2Host').value.trim() || '192.168.4.1',
    port: Number($('c2Port').value) || 14555
  };
  $('c2AckMsg').textContent = t('c2Connecting');
  try {
    const r = await fetch('/api/drone/connect', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await r.json();
    if (data.status) state.droneStatus = data.status;
    $('c2AckMsg').textContent = data.message || '';
    renderDroneStatus();
    if (GCS.updateCamera) GCS.updateCamera();
  } catch {
    $('c2AckMsg').textContent = t('c2ConnectFail');
  }
}

async function disconnectDrone() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/drone/disconnect', {method: 'POST'});
    const data = await r.json();
    state.droneStatus = data.status || data;
    $('c2AckMsg').textContent = '';
    renderDroneStatus();
    if (GCS.updateCamera) GCS.updateCamera();
  } catch {}
}

async function pingDrone() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/drone/ping', {method: 'POST'});
    const data = await r.json();
    if (data.status) state.droneStatus = data.status;
    $('c2AckMsg').textContent = data.ok ? ('PONG RTT: ' + data.rtt_ms + ' ms') : (data.message || 'PING timeout');
    renderDroneStatus();
    if (GCS.updateCamera) GCS.updateCamera();
  } catch {}
}

function renderUdpDevices(box, udpList) {
  const udpHead = document.createElement('div');
  udpHead.className = 'scan-group';
  udpHead.textContent = t('scanUdpTitle');
  box.append(udpHead);
  if (!udpList.length) {
    const empty = document.createElement('div');
    empty.className = 'scan-empty';
    empty.textContent = t('scanNoUdp');
    box.append(empty);
    return;
  }
  for (const dev of udpList) {
    const card = document.createElement('div'); card.className = 'scan-card';
    const row = document.createElement('div'); row.className = 'scan-item';
    const meta = document.createElement('div'); meta.className = 'meta';
    const title = document.createElement('strong');
    title.textContent = dev.name + (dev.role ? ' (' + dev.role + ')' : '');
    const sub = document.createElement('small');
    sub.textContent = dev.host + ':' + dev.port + ' · ' + dev.rtt_ms + ' ms';
    meta.append(title, sub);
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'primary'; btn.textContent = t('c2Connect');
    btn.onclick = () => {
      $('c2Mode').value = 'udp';
      $('c2Host').value = dev.host;
      $('c2Port').value = String(dev.port);
      if (GCS.syncRtspHostFromDrone) GCS.syncRtspHostFromDrone(dev.host);
      if (GCS.saveConnectionPrefs) GCS.saveConnectionPrefs();
      syncC2Inputs(false);
      connectDrone();
    };
    row.append(meta, btn); card.append(row); box.append(card);
  }
}

function renderWifiNetworks(box, wifiList, currentSsid, wifiMsg) {
  const wifiHead = document.createElement('div');
  wifiHead.className = 'scan-group';
  wifiHead.textContent = t('scanWifiTitle') + (currentSsid ? ' · ' + currentSsid : '');
  box.append(wifiHead);
  if (!wifiList.length) {
    const empty = document.createElement('div');
    empty.className = 'scan-empty';
    empty.textContent = wifiMsg || t('scanNoWifi');
    box.append(empty);
    return;
  }
  for (const net of wifiList.slice(0, 12)) {
    const card = document.createElement('div'); card.className = 'scan-card';
    const row = document.createElement('div'); row.className = 'scan-item';
    const meta = document.createElement('div'); meta.className = 'meta';
    const title = document.createElement('strong');
    title.textContent = (net.secured ? '🔒 ' : '📶 ') + (net.is_drone_ap ? '[DRONE AP] ' : '') + net.ssid;
    const sub = document.createElement('small');
    const parts = [net.signal + '%'];
    if (net.auth) parts.push(net.auth);
    if (net.connected) parts.push(t('wifiCurrent'));
    else if (net.saved) parts.push(t('wifiSaved'));
    sub.textContent = parts.join(' · ');
    meta.append(title, sub);

    const pwRow = document.createElement('div'); pwRow.className = 'pw-row'; pwRow.hidden = true;
    const pwInput = document.createElement('input');
    pwInput.type = 'password'; pwInput.placeholder = t('wifiPwPlaceholder'); pwInput.autocomplete = 'off';
    const pwGo = document.createElement('button'); pwGo.type = 'button'; pwGo.className = 'primary'; pwGo.textContent = t('c2Connect');
    const pwCancel = document.createElement('button'); pwCancel.type = 'button'; pwCancel.textContent = t('cancel');
    const submitPw = () => joinWifiSsid(net.ssid, pwInput.value, net.auth, pwRow, pwInput);
    pwGo.onclick = submitPw;
    pwCancel.onclick = () => { pwRow.hidden = true; pwInput.value = ''; };
    pwInput.addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); submitPw(); } });
    pwRow.append(pwInput, pwGo, pwCancel);

    const btn = document.createElement('button'); btn.type = 'button';
    if (net.is_drone_ap && !net.connected) btn.className = 'primary';
    btn.textContent = net.connected ? t('wifiCurrent') : t('wifiJoinBtn');
    btn.disabled = !!net.connected;
    btn.onclick = () => {
      if (net.secured && !net.saved) { pwRow.hidden = false; pwInput.focus(); }
      else joinWifiSsid(net.ssid, null, net.auth, pwRow, pwInput);
    };
    row.append(meta, btn); card.append(row, pwRow); box.append(card);
  }
}

async function scanDrones() {
  if (location.protocol === 'file:') return;
  const box = $('scanResults');
  box.hidden = false; box.replaceChildren();
  const loading = document.createElement('div');
  loading.className = 'scan-empty'; loading.textContent = t('scanning');
  box.append(loading);
  $('scanDrones').disabled = true;
  try {
    const port = Number($('c2Port').value) || 14555;
    const r = await fetch('/api/drone/scan', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({port, include_wifi: true, timeout: 1.2})
    });
    const data = await r.json();
    box.replaceChildren();
    renderUdpDevices(box, data.udp_devices || []);
    renderWifiNetworks(box, data.wifi_networks || [], data.current_ssid, data.wifi_message);
  } catch {
    box.replaceChildren();
    const err = document.createElement('div');
    err.className = 'scan-empty'; err.textContent = t('scanFailed');
    box.append(err);
  } finally {
    $('scanDrones').disabled = false;
  }
}

async function joinWifiSsid(ssid, password = null, auth = '', pwRow = null, pwInput = null) {
  $('c2AckMsg').textContent = 'Wi-Fi -> ' + ssid + '…';
  try {
    const payload = {ssid, auth};
    if (password !== null && password !== '') payload.password = password;
    const r = await fetch('/api/drone/wifi/connect', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await r.json();
    $('c2Mode').value = 'udp';
    if (data.suggested_host) {
      $('c2Host').value = data.suggested_host;
      if (GCS.syncRtspHostFromDrone) GCS.syncRtspHostFromDrone(data.suggested_host);
      if (GCS.saveConnectionPrefs) GCS.saveConnectionPrefs();
    }
    $('c2AckMsg').textContent = data.message || '';
    if (data.needs_password && pwRow) { pwRow.hidden = false; if (pwInput) pwInput.focus(); return; }
    if (data.ok) {
      if (pwRow) { pwRow.hidden = true; if (pwInput) pwInput.value = ''; }
      setTimeout(() => { if ($('droneConnDialog').open && $('c2Mode').value === 'udp') scanDrones(); }, 2500);
    }
  } catch {
    $('c2AckMsg').textContent = t('wifiConnectFail');
  }
}

async function unlockTarget() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/target/unlock', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({reason: 'OPERATOR_UNLOCK'})
    });
    const data = await r.json();
    if (data.drone) state.droneStatus = data.drone;
    if (data.ack) $('c2AckMsg').textContent = '[' + data.ack.status + '] ' + data.ack.message;
    renderDroneStatus();
    if (GCS.updateCamera) GCS.updateCamera();
  } catch {}
}

function openDroneConnModal() {
  $('droneConnDialog').showModal();
  syncC2Inputs(true);
}

$('droneConnBtn').onclick = openDroneConnModal;
$('closeDroneConnDialog').onclick = () => $('droneConnDialog').close();
$('c2Mode').onchange = () => syncC2Inputs(true);
$('connectDrone').onclick = connectDrone;
$('connectManualDrone').onclick = () => {
  $('c2Mode').value = 'udp';
  const host = $('c2Host').value.trim();
  if (host && GCS.syncRtspHostFromDrone) GCS.syncRtspHostFromDrone(host);
  if (GCS.saveConnectionPrefs) GCS.saveConnectionPrefs();
  connectDrone();
};
$('c2Host').addEventListener('change', () => {
  const host = $('c2Host').value.trim();
  if (host && GCS.syncRtspHostFromDrone) GCS.syncRtspHostFromDrone(host);
  if (GCS.saveConnectionPrefs) GCS.saveConnectionPrefs();
});
$('c2Port').addEventListener('change', () => {
  if (GCS.saveConnectionPrefs) GCS.saveConnectionPrefs();
});
$('disconnectDrone').onclick = disconnectDrone;
$('scanDrones').onclick = scanDrones;
$('pingDrone').onclick = pingDrone;
$('unlockTarget').onclick = unlockTarget;
$('unlockDialogBtn').onclick = unlockTarget;

Object.assign(GCS, {
  syncC2Inputs, renderDroneStatus, pollDroneStatus, connectDrone,
  disconnectDrone, pingDrone, scanDrones, joinWifiSsid, unlockTarget, openDroneConnModal
});
})();
