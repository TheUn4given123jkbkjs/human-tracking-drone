(function () {
'use strict';

const GCS = (window.GCS = window.GCS || {});
const $ = id => document.getElementById(id);

const copy = {
  vi: {
    mode:'Chế độ', demo:'Mô phỏng', live:'Chế độ trực tiếp', fullscreen:'Toàn màn hình', exitFullscreen:'Thoát toàn màn hình',
    scenario:'Kịch bản mô phỏng', heading:'Cứu hộ vùng ngập lụt', planning:'Lập kế hoạch tìm kiếm', liveContext:'Vị trí trạm mặt đất & luồng AI Drone',
    play:'Chạy mô phỏng', pause:'Tạm dừng', resume:'Tiếp tục', replay:'Chạy lại',
    locate:'Vị trí hiện tại', missionMap:'Bản đồ nhiệm vụ', mapSettings:'Cài đặt bản đồ', droneConnBtn:'Kết nối Drone', videoAiBtn:'Video & AI',
    pan:'Di chuyển', waypoints:'Điểm lộ trình', area:'Vùng tìm kiếm', undo:'Hoàn tác', save:'Lưu tuyến', load:'Tải tuyến', mapTools:'Công cụ bản đồ',
    zoomIn:'Phóng to', zoomOut:'Thu nhỏ', flown:'Đường đã quét', planned:'Tuyến dự kiến', searchArea:'Vùng tìm kiếm',
    seek:'Thời gian mô phỏng', droneCamera:'Góc nhìn từ trên cao', liveCamera:'Video AI trực tiếp', g3Title:'Goggles 3',
    capture:'Kết nối hình ảnh', stopCamera:'Dừng', cameraNote:'Phát hiện người hiển thị trực tiếp. Click vào người để khóa mục tiêu.',
    scan:'Quét vùng tìm kiếm', detect:'Phát hiện người', deliver:'Thả gói cứu trợ',
    scanText:'Drone quét vùng đánh dấu theo các đường bay song song trong mô phỏng.', detectText:'Phi công xác minh đối tượng người vừa phát hiện.',
    deliverText:'Sau khi xác nhận, cơ cấu kẹp thả gói cứu trợ tại vùng chỉ định.', complete:'Hoàn tất mô phỏng',
    person:'Người cần cứu hộ', drop:'Vùng thả cứu trợ', launch:'Điểm cất cánh', sampleView:'Hình ảnh mô phỏng',
    gripper:'Cơ cấu thả', released:'Đã thả gói cứu trợ',
    settingsNote:'Nhập tọa độ tâm bản đồ hoặc giữ nguyên tâm hiện tại.', lat:'Vĩ độ (Lat)', lon:'Kinh độ (Lon)',
    satellite:'Ảnh vệ tinh', basemap:'Nền bản đồ', zoomLevel:'Mức thu phóng',
    onlineNote:'Bản đồ vệ tinh và OSM cần Internet. Lưới tọa độ hoạt động hoàn toàn ngoại tuyến. Bản đồ chỉ lập kế hoạch, không gửi lệnh bay xuống FC.',
    tilesUnavailable:'Không tải được bản đồ trực tuyến. Lưới tọa độ ngoại tuyến vẫn sẵn sàng.',
    cancel:'Đóng', apply:'Áp dụng', invalidCenter:'Vui lòng nhập đầy đủ vĩ độ và kinh độ hợp lệ.',
    grid:'Lưới tọa độ (Offline)', osm:'OpenStreetMap', mapEmpty:'Cho phép định vị máy tính hoặc nhập tâm bản đồ.',
    hintPan:'Kéo để di chuyển bản đồ. Cuộn chuột để thu phóng.', hintWaypoints:'Click để thêm điểm lộ trình. Kéo điểm để chỉnh vị trí.',
    hintArea:'Kéo khung chữ nhật để tự động tạo tuyến quét song song 22 m.', tooSmall:'Vùng quét quá nhỏ, hãy vẽ lớn hơn.',
    unlocated:'Chưa xác định vị trí máy tính', locating:'Đang định vị…', denied:'Trình duyệt từ chối quyền định vị.',
    timeout:'Quá thời gian định vị. Vui lòng thử lại.', unavailable:'Không lấy được GPS. Hãy nhập tọa độ thủ công.',
    limit:'Tọa độ nằm ngoài phạm vi bản đồ.', accuracy:'Trạm mặt đất', old:'Trạm (vị trí cũ)',
    droneMarker:'Drone', droneHold:'Drone (giữ vị trí)', hold:'Đang giữ khung hình (mất gói tạm thời)…',
    manual:'Tâm nhập thủ công', routeLoaded:'Đã tải tuyến bay.', invalidRoute:'Tệp tuyến JSON không hợp lệ.',
    idle:'Bấm Kết nối hình ảnh để chạy luồng video hiện tại, hoặc đổi nguồn trong Video & AI.', starting:'Đang khởi tạo YOLO26…',
    missing:'Chưa tìm thấy cửa sổ Goggle 3 LiveView.', minimized:'Hãy khôi phục cửa sổ G3 đang thu nhỏ (Frame Hold giữ ID).',
    waiting:'Đang chờ khung hình từ nguồn video…', closed:'Luồng thu đã kết thúc. Bấm kết nối lại.',
    dependencies:'Thiếu gói windows-capture trên Windows.', error:'Lỗi luồng thu. Kiểm tra runtime/dashboard.log.',
    localOnly:'Hãy khởi chạy ứng dụng bằng lệnh ./run.', people:'Người trong khung',
    videoAiNote:'Chọn nguồn hình ảnh đầu vào và mô hình nhận diện bám vết YOLO26.',
    droneConnNote:'Quét sóng Wi-Fi của Drone (có hỗ trợ mật khẩu), tìm Drone UDP trong mạng hoặc chạy mô phỏng cục bộ.',
    g3HintNote:'Mở ứng dụng Goggle 3 LiveView và bấm Connect trước khi bật AI.',
    sourceLabel:'Nguồn video', modelLabel:'Mô hình AI', reidArchLabel:'Backbone Re-ID', videoFileLabel:'Tệp video mẫu', rtspUrlLabel:'Địa chỉ luồng RTSP', camIdLabel:'Chỉ số Webcam (0, 1…)',
    srcG3:'DJI Goggles 3', srcFile:'Video mẫu', srcCam:'Webcam', srcRtsp:'Wi-Fi RTSP',
    memBank:'Memory Bank (Re-ID)', recH264:'Ghi H.264',
    c2Mock:'Mô phỏng cục bộ (Mock)', c2Udp:'Wi-Fi / LAN (Quét tự động)',
    c2Connect:'Kết nối', c2Disconnect:'Ngắt', scanBtn:'Quét lại', unlockBtn:'Mở khóa', applyAndStart:'Áp dụng & Bật AI',
    manualIpTitle:'Nhập IP thủ công (Nâng cao)', wifiPwPlaceholder:'Nhập mật khẩu Wi-Fi (8–63 ký tự)…', wifiSaved:'Đã lưu',
    scanning:'Đang quét Drone UDP & sóng Wi-Fi xung quanh…', scanUdpTitle:'Drone UDP trong mạng (LAN / Radmin / Localhost)',
    scanWifiTitle:'Sóng Wi-Fi xung quanh (ESP32 / Drone AP)', scanNoUdp:'Chưa thấy Drone UDP nào phản hồi.',
    scanNoWifi:'Không quét được danh sách Wi-Fi.', wifiJoinBtn:'Kết nối', wifiCurrent:'Đang kết nối',
    c2NeedConnect:'Hãy kết nối Drone trong "Kết nối Drone" trước khi click khóa mục tiêu.',
    clickToLockHint:'Click người trên video để khóa mục tiêu',
    resizeSplit:'Kéo trái/phải để chỉnh tỉ lệ Camera và Bản đồ (nhấp đúp để đặt lại)',
    videoFitAria:'Chế độ co giãn video', fitFill:'Ép vừa khung', fitCover:'Phủ kín (không méo)', fitContain:'Giữ nguyên tỷ lệ (nền đen)',
    confirmStopLive:'Luồng AI đang chạy trực tiếp. Bạn có chắc muốn dừng để chuyển sang Mô phỏng?',
    c2Connecting:'Đang kết nối…', c2ConnectFail:'Yêu cầu kết nối thất bại.',
    scanFailed:'Quét thiết bị thất bại.', wifiConnectFail:'Yêu cầu kết nối Wi-Fi thất bại.',
    mdlSegUavV2:'yolo26n_seg_uav_v2 (Mask Đa góc nhìn v2)', mdlSegUav:'yolo26n_seg_uav (Mask UAV Cao v1)', mdlSegCoco:'yolo26n_seg (Mask Cận cảnh)', mdlBoxUav:'yolo26n_merged (BBox UAV Đối chứng)',
    testStreamBtn:'Test RTSP', probingStream:'Đang kiểm tra kết nối luồng…', probeOk:'Kết nối RTSP sẵn sàng',
    probePortClosed:'Cổng RTSP đang đóng — hãy bật MediaMTX trên Pi 5', probeTimeout:'Hết thời gian chờ kết nối tới thiết bị',
    probeDnsError:'Không tìm thấy địa chỉ máy chủ', probeInvalidUrl:'Địa chỉ luồng không hợp lệ',
    probeNeedServer:'Chỉ kiểm tra được khi chạy qua ./run'
  },
  en: {
    mode:'Mode', demo:'Demo', live:'Live mode', fullscreen:'Full screen', exitFullscreen:'Exit full screen',
    scenario:'Simulated scenario', heading:'Flood response', planning:'Search planning', liveContext:'Computer location and G3 video',
    play:'Start demo', pause:'Pause', resume:'Resume', replay:'Replay demo',
    locate:'Current location', missionMap:'Mission map', mapSettings:'Map settings', droneConnBtn:'Connect Drone', videoAiBtn:'Video & AI',
    pan:'Pan', waypoints:'Waypoints', area:'Survey area', undo:'Undo', save:'Save route', load:'Load route', mapTools:'Map tools',
    zoomIn:'Zoom in', zoomOut:'Zoom out', flown:'Surveyed track', planned:'Planned route', searchArea:'Survey area',
    seek:'Demo time', droneCamera:'Aerial view', liveCamera:'Live camera', g3Title:'Goggles 3',
    capture:'Connect G3 video', stopCamera:'Stop', cameraNote:'Person detections appear on the video. Click a person to lock target.',
    scan:'Survey area', detect:'Person detection', deliver:'Aid delivery',
    scanText:'In this scenario, the drone scans the marked area in parallel passes.', detectText:'An operator verifies the possible detection.',
    deliverText:'After confirmation, the gripper releases the package in the marked zone.', complete:'Demo complete',
    person:'Possible person', drop:'Delivery zone', launch:'Launch', sampleView:'Simulated image',
    gripper:'Gripper', released:'Package delivered',
    settingsNote:'Set the map center by coordinates or keep the current center.', lat:'Latitude', lon:'Longitude',
    satellite:'Satellite', basemap:'Basemap', zoomLevel:'Map zoom',
    onlineNote:'Online basemaps receive the displayed area. The coordinate grid works offline. Map is for planning only (no FC upload).',
    tilesUnavailable:'Basemap unavailable. The coordinate grid is still available.',
    cancel:'Cancel', apply:'Apply', invalidCenter:'Enter both valid coordinates.',
    grid:'Coordinate grid', osm:'OpenStreetMap', mapEmpty:'Allow computer location or enter a map center.',
    hintPan:'Drag to pan. Scroll to zoom.', hintWaypoints:'Click to add a point. Drag points to move them.',
    hintArea:'Drag a rectangle to generate a route with parallel passes.', tooSmall:'Draw a larger area.',
    unlocated:'Computer location unavailable', locating:'Finding location…', denied:'Location permission denied.',
    timeout:'Location timed out. Try again.', unavailable:'Location unavailable. Enter a map center manually.',
    limit:'Location is outside the map range.', accuracy:'Ground station', old:'Station (last known)',
    droneMarker:'Drone', droneHold:'Drone (holding)', hold:'Holding last frame (brief signal drop)…',
    manual:'Manual map center', routeLoaded:'Route loaded.', invalidRoute:'The file does not contain a valid route.',
    idle:'Click Connect video to start the active source, or switch source in Video & AI.', starting:'Starting detection…',
    missing:'The Goggle 3 LiveView window was not found.', minimized:'Restore the minimized G3 window (Frame Hold active).',
    waiting:'Waiting for video frames…', closed:'Capture ended. Connect the video again.',
    dependencies:'Missing windows-capture dependency on Windows.', error:'Capture failed. Check runtime/dashboard.log.',
    localOnly:'Live video requires ./run launcher.', people:'People in view',
    videoAiNote:'Choose the video input source and YOLO26 detection/tracking model.',
    droneConnNote:'Scan nearby Drone Wi-Fi (WPA2 password supported), discover UDP drones on LAN, or run local mock.',
    g3HintNote:'Open Goggle 3 LiveView and select Connect before starting AI.',
    sourceLabel:'Video source', modelLabel:'AI model', reidArchLabel:'Re-ID backbone', videoFileLabel:'Sample video file', rtspUrlLabel:'RTSP stream URL', camIdLabel:'Webcam ID (0, 1…)',
    srcG3:'DJI Goggles 3', srcFile:'Sample video', srcCam:'Webcam', srcRtsp:'Wi-Fi RTSP',
    memBank:'Memory Bank (Re-ID)', recH264:'Record H.264',
    c2Mock:'Local Mock Simulator', c2Udp:'Wi-Fi / LAN (Auto-Scan)',
    c2Connect:'Connect', c2Disconnect:'Disconnect', scanBtn:'Refresh', unlockBtn:'Unlock', applyAndStart:'Apply & Start AI',
    manualIpTitle:'Manual IP (Advanced)', wifiPwPlaceholder:'Enter Wi-Fi password (8–63 chars)…', wifiSaved:'Saved',
    scanning:'Scanning nearby UDP drones & Wi-Fi…', scanUdpTitle:'UDP Drones on network (LAN / Radmin / Localhost)',
    scanWifiTitle:'Nearby Wi-Fi SSIDs (ESP32 / Drone AP)', scanNoUdp:'No UDP drone responded yet.',
    scanNoWifi:'Wi-Fi scan unavailable.', wifiJoinBtn:'Connect', wifiCurrent:'Connected',
    c2NeedConnect:'Connect a drone in "Connect Drone" before clicking to lock a target.',
    clickToLockHint:'Click a person on video to lock target',
    resizeSplit:'Drag left/right to resize Camera and Map (double-click to reset)',
    videoFitAria:'Video fit mode', fitFill:'Stretch to fit', fitCover:'Fill (no distortion)', fitContain:'Fit frame (black bars)',
    confirmStopLive:'Live AI stream is running. Stop it and switch to Demo mode?',
    c2Connecting:'Connecting…', c2ConnectFail:'Connection request failed.',
    scanFailed:'Scan failed.', wifiConnectFail:'Wi-Fi connect request failed.',
    mdlSegUavV2:'yolo26n_seg_uav_v2 (Multi-View UAV Mask v2)', mdlSegUav:'yolo26n_seg_uav (High-Alt UAV Mask v1)', mdlSegCoco:'yolo26n_seg (Close-range Mask)', mdlBoxUav:'yolo26n_merged (UAV BBox Baseline)',
    testStreamBtn:'Test RTSP', probingStream:'Probing stream connection…', probeOk:'RTSP stream reachable',
    probePortClosed:'RTSP port is closed — start MediaMTX on Pi 5', probeTimeout:'Connection probe timed out',
    probeDnsError:'Could not resolve host', probeInvalidUrl:'Invalid stream URL',
    probeNeedServer:'Probe requires the local GCS server (./run)'
  },
  cs: {
    mode:'Režim', demo:'Ukázka', live:'Živý režim', fullscreen:'Celá obrazovka', exitFullscreen:'Ukončit celou obrazovku',
    scenario:'Simulovaný scénář', heading:'Záchrana při povodních', planning:'Plánování průzkumu', liveContext:'Poloha počítače a obraz G3',
    play:'Spustit ukázku', pause:'Pozastavit', resume:'Pokračovat', replay:'Přehrát znovu',
    locate:'Aktuální poloha', missionMap:'Mapa mise', mapSettings:'Nastavení mapy', droneConnBtn:'Připojit dron', videoAiBtn:'Video & AI',
    pan:'Posun', waypoints:'Body trasy', area:'Oblast průzkumu', undo:'Zpět', save:'Uložit trasu', load:'Načíst trasu', mapTools:'Nástroje mapy',
    zoomIn:'Přiblížit', zoomOut:'Oddálit', flown:'Prohledaná trasa', planned:'Plánovaná trasa', searchArea:'Oblast průzkumu',
    seek:'Čas ukázky', droneCamera:'Letecký pohled', liveCamera:'Živý obraz', g3Title:'Goggles 3',
    capture:'Připojit obraz G3', stopCamera:'Zastavit', cameraNote:'Detekce osob se zobrazuje v obrazu. Kliknutím osobu uzamknete.',
    scan:'Průzkum oblasti', detect:'Detekce osoby', deliver:'Předání pomoci',
    scanText:'Dron v ukázce postupně prohledává vyznačenou oblast.', detectText:'Detekci osoby ověřuje operátor.',
    deliverText:'Po potvrzení je balíček uvolněn v určené zóně.', complete:'Ukázka dokončena',
    person:'Možná osoba', drop:'Zóna předání', launch:'Start', sampleView:'Simulovaný obraz',
    gripper:'Uchopovač', released:'Balíček předán',
    settingsNote:'Zadejte souřadnice středu mapy nebo ponechte aktuální střed.', lat:'Zeměpisná šířka', lon:'Zeměpisná délka',
    satellite:'Satelitní mapa', basemap:'Mapový podklad', zoomLevel:'Měřítko mapy',
    onlineNote:'Satelitní a uliční podklad mají přístup k zobrazené oblasti. Souřadnicová síť funguje bez internetu.',
    tilesUnavailable:'Mapový podklad se nepodařilo načíst. Souřadnicová síť zůstává dostupná.',
    cancel:'Zrušit', apply:'Použít', invalidCenter:'Zadejte obě platné souřadnice.',
    grid:'Souřadnicová síť', osm:'OpenStreetMap', mapEmpty:'Povolte polohu počítače nebo zadejte střed mapy.',
    hintPan:'Tažením posunete mapu. Kolečkem změníte měřítko.', hintWaypoints:'Kliknutím přidáte bod. Body lze přetáhnout.',
    hintArea:'Tažením vyznačte obdélník. Vytvoří se trasa s rovnoběžnými úseky.', tooSmall:'Vyznačte větší oblast.',
    unlocated:'Poloha počítače není určena', locating:'Zjišťuji polohu…', denied:'Přístup k poloze byl zakázán.',
    timeout:'Poloha nebyla získána včas. Zkuste to znovu.', unavailable:'Poloha není dostupná. Zadejte střed mapy ručně.',
    limit:'Poloha leží mimo rozsah mapy.', accuracy:'Pozemní stanice', old:'Stanice (poslední známá)',
    droneMarker:'Dron', droneHold:'Dron (drží polohu)', hold:'Držím poslední snímek (výpadek signálu)…',
    manual:'Ručně zadaný střed', routeLoaded:'Trasa načtena.', invalidRoute:'Soubor neobsahuje platnou trasu.',
    idle:'Klikněte pro spuštění aktuálního zdroje videa, nebo změňte zdroj v Video & AI.', starting:'Spouštím detekci…',
    missing:'Okno Goggle 3 LiveView nebylo nalezeno.', minimized:'Obnovte minimalizované okno G3 (Frame Hold aktivní).',
    waiting:'Čekám na obraz ze zdroje…', closed:'Snímání skončilo. Připojte obraz znovu.',
    dependencies:'Chybí balíček windows-capture pro Windows.', error:'Snímání se nezdařilo. Zkontrolujte runtime/dashboard.log.',
    localOnly:'Živý obraz vyžaduje spuštění přes ./run.', people:'Osoby v obrazu',
    videoAiNote:'Vyberte zdroj vstupního videa a AI model YOLO26 pro sledování osob.',
    droneConnNote:'Vyhledejte Wi-Fi dronu (s podporou hesla), najděte UDP drony v síti nebo spusťte místní simulátor.',
    g3HintNote:'Spusťte aplikaci Goggle 3 LiveView a zvolte Connect před spuštěním AI.',
    sourceLabel:'Zdroj videa', modelLabel:'AI model', reidArchLabel:'Re-ID backbone', videoFileLabel:'Ukázkové video', rtspUrlLabel:'Adresa RTSP proudu', camIdLabel:'ID webkamery (0, 1…)',
    srcG3:'DJI Goggles 3', srcFile:'Ukázkové video', srcCam:'Webkamera', srcRtsp:'Wi-Fi RTSP',
    memBank:'Memory Bank (Re-ID)', recH264:'Záznam H.264',
    c2Mock:'Místní simulátor (Mock)', c2Udp:'Wi-Fi / LAN (Automaticky)',
    c2Connect:'Připojit', c2Disconnect:'Odpojit', scanBtn:'Obnovit', unlockBtn:'Odemknout', applyAndStart:'Použít a spustit AI',
    manualIpTitle:'Ruční zadání IP (Pokročilé)', wifiPwPlaceholder:'Zadejte heslo Wi-Fi (8–63 znaků)…', wifiSaved:'Uloženo',
    scanning:'Hledám UDP drony a okolní Wi-Fi…', scanUdpTitle:'UDP drony v síti (LAN / Radmin / Localhost)',
    scanWifiTitle:'Okolní Wi-Fi sítě (ESP32 / Drone AP)', scanNoUdp:'Žádný UDP dron neodpověděl.',
    scanNoWifi:'Seznam Wi-Fi není dostupný.', wifiJoinBtn:'Připojit', wifiCurrent:'Připojeno',
    c2NeedConnect:'Nejprve připojte dron v nabídce „Připojit dron“.',
    clickToLockHint:'Kliknutím na osobu uzamknete cíl',
    resizeSplit:'Tažením upravíte poměr kamery a mapy (dvojklik obnoví)',
    videoFitAria:'Přizpůsobení obrazu', fitFill:'Roztáhnout do rámu', fitCover:'Vyplnit (bez zkreslení)', fitContain:'Zachovat poměr (černé okraje)',
    confirmStopLive:'Živý AI proud běží. Chcete jej zastavit a přepnout do ukázky?',
    c2Connecting:'Připojování…', c2ConnectFail:'Požadavek na připojení selhal.',
    scanFailed:'Vyhledávání selhalo.', wifiConnectFail:'Připojení k Wi-Fi selhalo.',
    mdlSegUavV2:'yolo26n_seg_uav_v2 (Vícepohledová UAV Maska v2)', mdlSegUav:'yolo26n_seg_uav (UAV Maska v1)', mdlSegCoco:'yolo26n_seg (Blízká Maska)', mdlBoxUav:'yolo26n_merged (UAV BBox Základ)',
    testStreamBtn:'Test RTSP', probingStream:'Ověřuji připojení proudu…', probeOk:'RTSP proud je dostupný',
    probePortClosed:'Port RTSP je zavřený — spusťte MediaMTX na Pi 5', probeTimeout:'Vypršel časový limit připojení',
    probeDnsError:'Nelze přeložit adresu hostitele', probeInvalidUrl:'Neplatná adresa proudu',
    probeNeedServer:'Test vyžaduje lokální server (./run)'
  }
};

const state = {
  lang: 'vi', mode: 'live', tool: 'pan',
  center: {x: .5, y: .5}, centered: false, zoom: 16, basemap: 'street', manual: true, onlineReported: false,
  position: null, geoState: '', watchId: null, geoGeneration: 0,
  route: [], survey: null, gesture: null, undo: [], tilesKey: '',
  demoTime: 0, playing: false, tick: 0, phaseKey: '',
  cameraGeneration: 0, cameraState: 'idle', peopleCount: 0, liveFps: 0, streamActive: false,
  droneStatus: {
    connected: false, link_state: 'DISCONNECTED', mode: 'none', fsm_state: 'SEARCH_ALL_IDS',
    locked_target_id: null, rtt_ms: null, tx_count: 0, rx_count: 0, last_ack: null,
    center_offset: null, drone_gps: null
  }
};

const basemaps = {
  satellite: {
    zoom: 14,
    tile: (z, x, y) => 'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/' + z + '/' + y + '/' + x + '.jpg',
    credit: 'EOxCloudless by EOX IT Services GmbH · Contains modified Copernicus Sentinel data 2023',
    link: 'https://cloudless.eox.at/documentation/license'
  },
  street: {
    zoom: 19,
    tile: (z, x, y) => 'https://tile.openstreetmap.org/' + z + '/' + x + '/' + y + '.png',
    credit: '© OpenStreetMap contributors',
    link: 'https://www.openstreetmap.org/copyright'
  }
};

const t = key => copy[state.lang][key] || copy.en[key] || key;

function language(next) {
  state.lang = next;
  document.documentElement.lang = next;
  document.querySelectorAll('[data-i]').forEach(node => { node.textContent = t(node.dataset.i); });
  document.querySelectorAll('[data-aria]').forEach(node => node.setAttribute('aria-label', t(node.dataset.aria)));
  for (const id of ['vi', 'en', 'cs']) $(id).setAttribute('aria-pressed', String(id === state.lang));
  $('notice').textContent = '';
  if (GCS.refresh) GCS.refresh();
}

async function fetchWithTimeout(url, opts = {}, timeoutMs = 2500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, Object.assign({}, opts, {signal: ctrl.signal}));
  } finally {
    clearTimeout(timer);
  }
}

function drawing(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const pixW = Math.max(1, Math.round(width * dpr)), pixH = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== pixW || canvas.height !== pixH) {
    canvas.width = pixW;
    canvas.height = pixH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function dot(ctx, x, y, radius, fill, stroke = null, width = 2) {
  ctx.beginPath(); ctx.arc(x, y, radius, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

function polyline(ctx, points, color, width, dash = []) {
  if (points.length < 2) return;
  ctx.beginPath(); ctx.moveTo(...points[0]);
  for (const p of points.slice(1)) ctx.lineTo(...p);
  ctx.lineWidth = width; ctx.strokeStyle = color; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]);
}

function grid(ctx, w, h, size, offX = 0, offY = 0) {
  ctx.fillStyle = '#1b2d35'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#31444c'; ctx.lineWidth = 1; ctx.beginPath();
  for (let x = offX % size; x < w; x += size) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
  for (let y = offY % size; y < h; y += size) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
  ctx.stroke();
}

function label(ctx, title, x, y, fill = '#fff', ink = '#153b4c') {
  ctx.font = '650 12px Segoe UI, sans-serif';
  const width = ctx.measureText(title).width + 18;
  ctx.fillStyle = fill; ctx.beginPath(); ctx.roundRect(x, y, width, 24, 5); ctx.fill();
  ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(title, x + 9, y + 12);
}

function drone(ctx, x, y) {
  dot(ctx, x, y, 13, '#12354b', '#fff', 2);
  ctx.save(); ctx.translate(x, y); ctx.fillStyle = '#fff';
  ctx.beginPath(); ctx.moveTo(0, -7); ctx.lineTo(5, 5); ctx.lineTo(0, 3); ctx.lineTo(-5, 5); ctx.closePath(); ctx.fill();
  ctx.restore();
}

Object.assign(GCS, {
  $, copy, state, basemaps, t, language, fetchWithTimeout,
  canvas: {drawing, dot, polyline, grid, label, drone}
});
})();
