'use strict';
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
    gripper:'Cơ cấu thả', verify:'Xác nhận', released:'Đã thả gói cứu trợ',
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
    videoFitAria:'Chế độ co giãn video', fitFill:'Ép vừa khung', fitCover:'Phủ kín (không méo)', fitContain:'Giữ tỷ lệ (nền đen)'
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
    gripper:'Gripper', verify:'Verify', released:'Package delivered',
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
    videoFitAria:'Video fit mode', fitFill:'Stretch to fit', fitCover:'Fill (no distortion)', fitContain:'Fit frame (black bars)'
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
    gripper:'Uchopovač', verify:'Ověřit', released:'Balíček předán',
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
    videoFitAria:'Přizpůsobení obrazu', fitFill:'Roztáhnout do rámu', fitCover:'Vyplnit (bez zkreslení)', fitContain:'Zachovat poměr (černé okraje)'
  }
};
const {LIMIT, clamp, wrap, wrappedDelta, project, unproject, metresPerPixel, distance, scanRows} = geometry;
let lang = 'vi', mode = 'live', tool = 'pan';
const t = key => copy[lang][key] || copy.en[key] || key;
const map = $('map'), preview = $('preview');
const center = {x: .5, y: .5};
const basemaps = {
  satellite: { zoom:14, tile:(z,x,y)=>'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/'+z+'/'+y+'/'+x+'.jpg',
    credit:'EOxCloudless by EOX IT Services GmbH · Contains modified Copernicus Sentinel data 2023',
    link:'https://cloudless.eox.at/documentation/license' },
  street: { zoom:19, tile:(z,x,y)=>'https://tile.openstreetmap.org/'+z+'/'+x+'/'+y+'.png',
    credit:'© OpenStreetMap contributors', link:'https://www.openstreetmap.org/copyright' }
};
let centered = false, zoom = 16, basemap = 'street', manual = true, onlineReported = false;
let position = null, geoState = '', watchId = null, geoGeneration = 0;
let route = [], survey = null, gesture = null, undo = [], tilesKey = '';
let demoTime = 0, playing = false, tick = 0, phaseKey = '';
let cameraGeneration = 0, cameraState = 'idle', peopleCount = 0, liveFps = 0, streamActive = false;
let droneStatus = {connected:false, link_state:'DISCONNECTED', mode:'none', fsm_state:'SEARCH_ALL_IDS', locked_target_id:null, rtt_ms:null, tx_count:0, rx_count:0, last_ack:null, center_offset:null, drone_gps:null};
const tileNodes = new Map();

// Bộ lọc 3 tầng cho điểm vàng Drone trên bản đồ (kiểu Meta Messenger / Uber / Grab):
// 1. Alpha-Beta / Kalman 2D lọc nhiễu GPS
// 2. Dead Reckoning dự phóng quán tính có suy giảm vận tốc (< 3s) + Last-Known-Position Hold (>= 3s)
// 3. Nội suy mượt 60 FPS (requestAnimationFrame LERP) chỉ vẽ lại Canvas, không chạm DOM tile
const droneTrack = {
  hasFix: false,
  lat: 0, lon: 0, vLat: 0, vLon: 0, heading: 0, alt: 0,
  visLat: 0, visLon: 0, visHeading: 0,
  lastRxMs: 0, lastSourceTs: 0, trail: [], animId: 0, lastAnimMs: 0
};

function shortestAngleDelta(fromDeg, toDeg) {
  return ((toDeg - fromDeg + 540) % 360) - 180;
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
    droneTrack.lastRxMs = nowMs;
    droneTrack.lastSourceTs = srcTs;
    droneTrack.trail = [{lat: gps.lat, lon: gps.lon}];
    ensureDroneAnim();
    return;
  }

  const dt = clamp((nowMs - droneTrack.lastRxMs) / 1000, 0.05, 5.0);
  const predLat = droneTrack.lat + droneTrack.vLat * dt;
  const predLon = droneTrack.lon + droneTrack.vLon * dt;
  const resLat = gps.lat - predLat;
  const resLon = gps.lon - predLon;

  // Chặn bước nhảy nhiễu phi vật lý (> ~90 m/s)
  const jumpM = Math.hypot(resLat * 111320, resLon * 111320 * Math.cos(gps.lat * Math.PI / 180));
  if (jumpM > Math.max(90 * dt, 120)) return;

  // Alpha-Beta / Kalman 2D update
  const alpha = 0.58, beta = 0.24;
  droneTrack.lat = predLat + alpha * resLat;
  droneTrack.lon = predLon + alpha * resLon;
  droneTrack.vLat = clamp(droneTrack.vLat + (beta * resLat) / dt, -0.001, 0.001);
  droneTrack.vLon = clamp(droneTrack.vLon + (beta * resLon) / dt, -0.001, 0.001);
  if (Number.isFinite(gps.heading)) {
    droneTrack.heading = gps.heading;
  } else if (Math.hypot(droneTrack.vLat, droneTrack.vLon) > 1e-6) {
    droneTrack.heading = (Math.atan2(droneTrack.vLon, droneTrack.vLat) * 180 / Math.PI + 360) % 360;
  }
  droneTrack.alt = Number(gps.alt) || droneTrack.alt;
  droneTrack.lastRxMs = nowMs;
  droneTrack.lastSourceTs = srcTs;
  const lastPt = droneTrack.trail.at(-1);
  if (!lastPt || Math.hypot(droneTrack.lat - lastPt.lat, droneTrack.lon - lastPt.lon) > 1.5e-5) {
    droneTrack.trail.push({lat: droneTrack.lat, lon: droneTrack.lon});
    if (droneTrack.trail.length > 45) droneTrack.trail.shift();
  }
  ensureDroneAnim();
}

function stepDroneVisual(nowMs) {
  droneTrack.animId = 0;
  if (mode !== 'live' || !droneTrack.hasFix) return;
  const dt = droneTrack.lastAnimMs ? clamp((nowMs - droneTrack.lastAnimMs) / 1000, 0.004, 0.1) : 0.016;
  droneTrack.lastAnimMs = nowMs;

  // Tầng 2: Dead Reckoning giảm chấn vận tốc (< 3s) -> Hold vị trí cũ (>= 3s)
  const ageSec = Math.max(0, (nowMs - droneTrack.lastRxMs) / 1000);
  const drTime = Math.min(ageSec, 3.0);
  const k = 0.85;
  const dampedDt = (1 - Math.exp(-k * drTime)) / k;
  const targetLat = droneTrack.lat + droneTrack.vLat * dampedDt;
  const targetLon = droneTrack.lon + droneTrack.vLon * dampedDt;

  // Tầng 3: Nội suy mượt 60 FPS không phụ thuộc tốc độ khung hình
  const smooth = 1 - Math.exp(-9.5 * dt);
  droneTrack.visLat += (targetLat - droneTrack.visLat) * smooth;
  droneTrack.visLon += (targetLon - droneTrack.visLon) * smooth;
  droneTrack.visHeading = (droneTrack.visHeading + shortestAngleDelta(droneTrack.visHeading, droneTrack.heading) * smooth + 360) % 360;

  drawLive();

  const distRem = Math.hypot(targetLat - droneTrack.visLat, targetLon - droneTrack.visLon);
  const speedMag = Math.hypot(droneTrack.vLat, droneTrack.vLon);
  if ((ageSec < 3.2 && speedMag > 1e-7) || distRem > 1e-7) {
    droneTrack.animId = requestAnimationFrame(stepDroneVisual);
  }
}

function ensureDroneAnim() {
  if (!droneTrack.animId && mode === 'live' && droneTrack.hasFix) {
    droneTrack.lastAnimMs = performance.now();
    droneTrack.animId = requestAnimationFrame(stepDroneVisual);
  }
}

function language(next) {
  lang = next;
  document.documentElement.lang = next;
  document.querySelectorAll('[data-i]').forEach(node => { node.textContent = t(node.dataset.i); });
  document.querySelectorAll('[data-aria]').forEach(node => node.setAttribute('aria-label', t(node.dataset.aria)));
  for (const id of ['vi','en','cs']) $(id).setAttribute('aria-pressed', String(id === lang));
  $('notice').textContent = '';
  refresh();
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
  if (src === 'camera') {
    $('sourceInputLabel').textContent = t('camIdLabel');
    $('sourceInput').placeholder = '0';
    if (!$('sourceInput').value || $('sourceInput').value.startsWith('rtsp') || $('sourceInput').value.startsWith('http')) {
      $('sourceInput').value = '0';
    }
  } else if (src === 'rtsp') {
    $('sourceInputLabel').textContent = t('rtspUrlLabel');
    const host = $('c2Host').value.trim() || '192.168.4.1';
    $('sourceInput').placeholder = 'rtsp://' + host + ':8554/live';
    if (!$('sourceInput').value || $('sourceInput').value === '0') {
      $('sourceInput').value = 'rtsp://' + host + ':8554/live';
    }
  }
  const titleMap = {g3: t('g3Title'), file: t('srcFile'), camera: t('srcCam'), rtsp: t('srcRtsp')};
  $('videoEmptyTitle').textContent = titleMap[src] || t('srcRtsp');
  if (mode === 'live') $('cameraMode').textContent = sourceChipText();
}

function syncRtspHostFromDrone(host) {
  if (!host) return;
  const cur = $('sourceInput').value.trim();
  if (!cur || cur === '0' || cur === 'rtsp://192.168.4.1:8554/live' || cur.startsWith('rtsp://')) {
    $('sourceInput').value = 'rtsp://' + host + ':8554/live';
  }
}

function syncC2Inputs(autoScan = false) {
  const isUdp = $('c2Mode').value === 'udp';
  $('scanDrones').hidden = !isUdp;
  $('scanResults').hidden = !isUdp;
  $('manualIpWrap').hidden = !isUdp;
  renderDroneStatus();
  if (isUdp && autoScan && $('droneConnDialog').open) scanDrones();
}

function refresh() {
  const demo = mode === 'demo';
  $('context').textContent = t(demo ? 'scenario' : 'liveContext');
  $('heading').textContent = t(demo ? 'heading' : 'planning');
  $('panels').dataset.mode = mode;
  $('mapMode').textContent = t('scenario');
  $('mapMode').hidden = !demo;
  $('basemap').hidden = demo;
  $('basemap').value = basemap;
  $('cameraTitle').textContent = t(demo ? 'droneCamera' : 'liveCamera');
  $('cameraMode').textContent = demo ? t('sampleView') : sourceChipText();
  for (const id of ['play','demoLegend','timeline','preview','missionStatus']) $(id).hidden = !demo;
  for (const id of ['tools','zoom','locate','droneConnBtn','videoAiBtn','mapSettings','liveInfo','cameraStatus','splitHandle','videoFit']) $(id).hidden = demo;
  const provider = basemaps[basemap];
  $('attribution').hidden = demo || !provider || !centered;
  if (provider) {
    $('attribution').href = provider.link;
    $('attribution').textContent = provider.credit;
  }
  const hasFrame = !demo && streamActive && ['live','hold','waiting','minimized'].includes(cameraState);
  $('video').hidden = !hasFrame;
  $('videoEmpty').hidden = demo || hasFrame;
  $('demoTab').setAttribute('aria-pressed', String(demo));
  $('liveTab').setAttribute('aria-pressed', String(!demo));
  $('fullscreen').textContent = t(document.fullscreenElement ? 'exitFullscreen' : 'fullscreen');
  $('mapInstruction').textContent = demo ? '' : !centered ? t('mapEmpty') :
    t({pan:'hintPan',waypoints:'hintWaypoints',area:'hintArea'}[tool]);
  if (demo) drawDemo();
  else {
    drawLive();
    updateGeo();
    updateCamera();
    renderDroneStatus();
  }
}

function setMode(next) {
  if (mode === next) return;
  if (next === 'demo' && ['starting', 'live', 'hold', 'minimized'].includes(cameraState)) {
    const ok = window.confirm('Luồng AI đang chạy trực tiếp. Bạn có chắc muốn dừng để chuyển sang Mô phỏng?');
    if (!ok) return;
  }
  mode = next;
  playing = false;
  gesture = null;
  if (next === 'demo') {
    stopLocation();
    stopCamera();
    clearTiles();
  }
  refresh();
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
  ctx.beginPath(); ctx.arc(x,y,radius,0,2*Math.PI); ctx.fillStyle = fill; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

function polyline(ctx, points, color, width, dash = []) {
  if (points.length < 2) return;
  ctx.beginPath(); ctx.moveTo(...points[0]);
  for (const p of points.slice(1)) ctx.lineTo(...p);
  ctx.lineWidth = width; ctx.strokeStyle = color; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]);
}

function grid(ctx, w, h, size, offX=0, offY=0) {
  ctx.fillStyle='#1b2d35'; ctx.fillRect(0,0,w,h);
  ctx.strokeStyle='#31444c'; ctx.lineWidth=1; ctx.beginPath();
  for(let x=offX%size; x<w; x+=size) {ctx.moveTo(x,0);ctx.lineTo(x,h);}
  for(let y=offY%size; y<h; y+=size) {ctx.moveTo(0,y);ctx.lineTo(w,y);}
  ctx.stroke();
}

function label(ctx, title, x, y, fill='#fff', ink='#153b4c') {
  ctx.font = '650 12px Segoe UI, sans-serif';
  const width = ctx.measureText(title).width + 18;
  ctx.fillStyle=fill; ctx.beginPath(); ctx.roundRect(x,y,width,24,5); ctx.fill();
  ctx.fillStyle=ink; ctx.textAlign='left'; ctx.textBaseline='middle'; ctx.fillText(title,x+9,y+12);
}

function drone(ctx, x, y) {
  dot(ctx,x,y,13,'#12354b','#fff',2);
  ctx.save(); ctx.translate(x,y); ctx.fillStyle='#fff';
  ctx.beginPath(); ctx.moveTo(0,-7);ctx.lineTo(5,5);ctx.lineTo(0,3);ctx.lineTo(-5,5);ctx.closePath();ctx.fill();ctx.restore();
}

const plan = [[.19,.77],[.28,.66],[.68,.66],[.68,.54],[.28,.54],[.28,.42],[.68,.42],[.68,.30],[.28,.30]];
const delivery = [[.28,.30],[.51,.36],[.75,.29],[.83,.45]];
function pathPart(points, fraction) {
  let cursor=clamp(fraction,0,1)*(points.length-1);
  const index=Math.floor(cursor), tail=cursor-index;
  if(index>=points.length-1) return points;
  const a=points[index],b=points[index+1];
  return points.slice(0,index+1).concat([[a[0]+(b[0]-a[0])*tail,a[1]+(b[1]-a[1])*tail]]);
}

function terrain(ctx,w,h,detail=false) {
  grid(ctx,w,h,detail?40:52);
  ctx.save();ctx.scale(w,h);
  ctx.fillStyle='#344a3c';
  ctx.beginPath();ctx.moveTo(0,.05);ctx.lineTo(.26,.02);ctx.lineTo(.37,.21);ctx.lineTo(.16,.52);ctx.lineTo(0,.53);ctx.closePath();ctx.fill();
  ctx.beginPath();ctx.moveTo(.63,.77);ctx.lineTo(.87,.69);ctx.lineTo(1,.74);ctx.lineTo(1,1);ctx.lineTo(.57,1);ctx.closePath();ctx.fill();
  ctx.fillStyle='#315c6a';ctx.beginPath();ctx.moveTo(.77,0);
  ctx.bezierCurveTo(.66,.19,.91,.22,.93,.44);ctx.bezierCurveTo(.96,.64,.57,.83,.60,1);
  ctx.lineTo(.47,1);ctx.bezierCurveTo(.43,.79,.83,.62,.82,.44);ctx.bezierCurveTo(.80,.31,.55,.19,.66,0);ctx.fill();
  ctx.fillStyle='#3c71808c';ctx.beginPath();ctx.moveTo(.72,.12);ctx.lineTo(.87,.24);ctx.lineTo(.98,.38);ctx.lineTo(.91,.56);
  ctx.lineTo(.77,.69);ctx.lineTo(.63,.71);ctx.lineTo(.69,.57);ctx.lineTo(.78,.46);ctx.lineTo(.71,.29);ctx.lineTo(.57,.15);ctx.closePath();ctx.fill();
  ctx.restore();
  polyline(ctx,[[.04*w,.86*h],[.24*w,.72*h],[.38*w,.62*h],[.53*w,.57*h],[.95*w,.54*h]],'#83908c',8);
  polyline(ctx,[[.10*w,.12*h],[.37*w,.34*h],[.46*w,.60*h],[.50*w,.95*h]],'#83908c',6);
  for(const [x,y] of [[.13,.26],[.17,.30],[.22,.35],[.27,.33],[.47,.44],[.51,.46],[.53,.48],[.31,.62],[.34,.65],[.55,.71],[.63,.66],[.77,.34],[.89,.70]]) {
    ctx.fillStyle='#a99887';ctx.fillRect(w*x,h*y,17,11);ctx.strokeStyle='#5d554e';ctx.lineWidth=.8;ctx.strokeRect(w*x,h*y,17,11);
  }
}

function drawDemo() {
  const {ctx,width:w,height:h}=drawing(map);
  terrain(ctx,w,h);
  const relative=([x,y])=>[w*x,h*y];
  const travelled=pathPart(plan, demoTime/20);
  ctx.fillStyle='#2aa38c20';ctx.fillRect(.25*w,.23*h,.47*w,.49*h);
  ctx.strokeStyle='#2c8d7e';ctx.lineWidth=1.3;ctx.setLineDash([6,4]);ctx.strokeRect(.25*w,.23*h,.47*w,.49*h);ctx.setLineDash([]);
  polyline(ctx,plan.map(relative),'#a3b9cc',2,[5,7]);
  polyline(ctx,travelled.map(relative),'#57dcba38',25);
  polyline(ctx,travelled.map(relative),'#77ebcd',3.5);
  const relief=demoTime>=21?pathPart(delivery,(demoTime-21)/7):[];
  if(relief.length) polyline(ctx,relief.map(relative),'#b0d6fd',3,[5,3]);
  dot(ctx,.19*w,.77*h,5,'#527381','#fff');
  label(ctx,t('launch'),.19*w-10,.77*h+11);
  if(demoTime>=11) {
    dot(ctx,.54*w,.46*h,8,'#c36a20','#fff',2);
    label(ctx,t('person'),.54*w+12,.46*h-9,'#fff3e1','#7e420e');
  }
  if(demoTime>=21) {
    dot(ctx,.83*w,.45*h,9,'#177f71','#fff',2);
    label(ctx,t('drop'),.83*w-75,.45*h+15);
  }
  drone(ctx,...relative((relief.length ? relief : travelled).at(-1)));
  label(ctx,'↑ N',w-49,12);
  drawPreview();
  const phase=demoTime>=21?2:demoTime>=11?1:0;
  const key=[lang,demoTime>=30,phase,playing,demoTime===0].join('/');
  if(key!==phaseKey) {
    phaseKey=key;
    $('phaseTitle').textContent=t(demoTime>=30?'complete':['scan','detect','deliver'][phase]);
    $('phaseBody').textContent=t(['scanText','detectText','deliverText'][phase]);
    $('statusMark').dataset.phase=phase===1?'detected':'';
    document.querySelectorAll('[data-time]').forEach((el,i)=>el.setAttribute('aria-pressed',String(i===phase)));
    $('play').textContent=t(playing?'pause':demoTime>=30?'replay':demoTime>0?'resume':'play');
  }
  $('seek').value=demoTime;
  $('time').textContent='0:'+String(Math.floor(demoTime)).padStart(2,'0')+' / 0:30';
}

function drawPreview() {
  const {ctx,width:w,height:h}=drawing(preview);
  const delivery=demoTime>=21;
  if (!delivery) {
    terrain(ctx,w,h,true);
    ctx.strokeStyle='#fffffff0';ctx.lineWidth=1;ctx.strokeRect(.07*w,.10*h,.86*w,.80*h);
    polyline(ctx,[[w*.45,h*.5],[w*.55,h*.5]],'#fff',1);
    polyline(ctx,[[w*.5,h*.43],[w*.5,h*.57]],'#fff',1);
    const x=w*.59,y=h*.43;
    dot(ctx,x,y-8,5,'#ffb16a');
    polyline(ctx,[[x,y-2],[x,y+13]],'#ffb16a',8);
    if (demoTime>=11) {
      ctx.lineWidth=2;ctx.strokeStyle='#bc5e12';ctx.strokeRect(x-15,y-18,30,39);
      label(ctx,t('person'),x+21,y-18,'#fff3e1','#7e420e');
    }
  } else {
    grid(ctx,w,h,36);
    const amount=clamp((demoTime-24)/4,0,1), x=w*.50, y=h*.30;
    ctx.fillStyle='#718997';ctx.fillRect(x-44,y-23,88,16);
    ctx.fillStyle='#497185';ctx.fillRect(x-10,y-7,20,16);
    polyline(ctx,[[x-9,y+5],[x-24-amount*13,y+39],[x-16-amount*16,y+53]],'#a1b8c5',5);
    polyline(ctx,[[x+9,y+5],[x+24+amount*13,y+39],[x+16+amount*16,y+53]],'#a1b8c5',5);
    const packageY=y+40+amount*(h*.50-43);
    ctx.fillStyle='#117a6d';ctx.fillRect(x-14,packageY,28,20);
    ctx.fillStyle='white';ctx.fillRect(x-2,packageY+3,4,14);ctx.fillRect(x-7,packageY+8,14,4);
    polyline(ctx,[[w*.26,h*.86],[w*.74,h*.86]],'#79a1a5',2,[5,5]);
    label(ctx,t(amount===1?'released':'gripper'),12,12);
  }
}

const worldSize = () => 256 * 2 ** zoom;
function screen(point) {
  const size = worldSize();
  return [map.clientWidth/2 + wrappedDelta(point.x-center.x)*size, map.clientHeight/2 + (point.y-center.y)*size];
}
function world(x,y) {
  const size=worldSize();
  return {x:wrap(center.x+(x-map.clientWidth/2)/size),y:clamp(center.y+(y-map.clientHeight/2)/size,0,1)};
}
function clearTiles() {
  $('tiles').replaceChildren();
  tileNodes.clear();
  tilesKey = '';
}
function renderTiles() {
  const provider = basemaps[basemap];
  if (!provider || !centered) {
    if (tileNodes.size) clearTiles();
    return;
  }
  const tileZoom=Math.min(zoom,provider.zoom);
  const tileSize=256*2**(zoom-tileZoom);
  const size=worldSize(), count=2**tileZoom, left=center.x*size-map.clientWidth/2, top=center.y*size-map.clientHeight/2;
  const now=[basemap,zoom,left,top,map.clientWidth,map.clientHeight].join('/');
  if (now===tilesKey) return;
  tilesKey=now;
  const wanted=new Set();
  for (let y=Math.max(0,Math.floor(top/tileSize));y<Math.min(count,(top+map.clientHeight)/tileSize);y++) {
    for (let x=Math.floor(left/tileSize);x<(left+map.clientWidth)/tileSize;x++) {
      const key=[basemap,tileZoom,x,y].join('/');
      wanted.add(key);
      let tile=tileNodes.get(key);
      if (!tile) {
        tile=document.createElement('img');tile.alt='';tile.draggable=false;tile.decoding='async';
        tile.addEventListener('error',()=>{
          tile.hidden=true;
          if(!onlineReported && mode==='live' && basemaps[basemap]===provider && tile.isConnected) {
            $('notice').textContent=t('tilesUnavailable');
            onlineReported=true;
            // Tự động chuyển sang nền Offline Grid để không spam lỗi mạng khi nối Wi-Fi Drone AP
            basemap='grid';
            if($('basemap')) $('basemap').value='grid';
            clearTiles();
            drawLive();
          }
        },{once:true});
        tile.src=provider.tile(tileZoom,(x%count+count)%count,y);
        tileNodes.set(key,tile);$('tiles').append(tile);
      }
      tile.style.width=tile.style.height=tileSize+'px';
      tile.style.transform='translate('+Math.round(tileSize*x-left)+'px,'+Math.round(tileSize*y-top)+'px)';
    }
  }
  for(const [key,tile] of tileNodes) if(!wanted.has(key)) {tile.remove();tileNodes.delete(key);}
}

function drawLive() {
  renderTiles();
  const {ctx,width:w,height:h}=drawing(map);
  $('zoomRange').value=zoom;
  $('zoomValue').textContent=zoom;
  if(!basemaps[basemap] || !centered) {
    const gap=58;
    ctx.strokeStyle='#253743';ctx.lineWidth=1;ctx.beginPath();
    for(let x=(-center.x*worldSize()+w/2)%gap;x<w;x+=gap) {ctx.moveTo(x,0);ctx.lineTo(x,h);}
    for(let y=(-center.y*worldSize()+h/2)%gap;y<h;y+=gap) {ctx.moveTo(0,y);ctx.lineTo(w,y);}
    ctx.stroke();
  }
  if(!centered) return;
  label(ctx,'↑ N',w-101,11,'#101e2b','#dae9f0');
  const rect = gesture?.type==='area' ? [gesture.from, gesture.to] : survey;
  if(rect) {
    const [a,b]=rect.map(screen);
    const x=Math.min(a[0],b[0]), y=Math.min(a[1],b[1]), width=Math.abs(a[0]-b[0]), height=Math.abs(a[1]-b[1]);
    ctx.fillStyle='#08887825';ctx.fillRect(x,y,width,height);
    ctx.strokeStyle='#0e766c';ctx.lineWidth=1.5;ctx.setLineDash([5,5]);ctx.strokeRect(x,y,width,height);ctx.setLineDash([]);
  }
  polyline(ctx,route.map(screen),'#102724',6,[8,5]);
  polyline(ctx,route.map(screen),'#6ef2cb',3,[8,5]);
  route.forEach((point,i)=>{
    const [x,y]=screen(point);
    dot(ctx,x,y,9,'#174d45','#8df6da');
    ctx.font='600 10px Segoe UI, sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#fff';
    ctx.fillText(String(i+1),x,y);
  });
  if(position) {
    const [x,y]=screen(project(position.lat,position.lon)), stale=isStale();
    const mpp=metresPerPixel(position.lat,worldSize());
    if (Number.isFinite(position.accuracy) && mpp>0) {
      const radius=Math.min(Math.max(w,h)*2,position.accuracy/mpp);
      dot(ctx,x,y,radius,stale?'#8a7a5a16':'#167bc520',stale?'#8a7a5a8c':'#167bc580',1);
    }
    dot(ctx,x,y,7,stale?'#8e754a':'#0974c5','#fff',2.5);
    if(x>=0&&x<w&&y>=0&&y<h) label(ctx,t(stale?'old':'accuracy'),Math.max(4,Math.min(w-160,x+11)),y+11);
  }
  // Điểm màu vàng: Vị trí Drone (lọc Kalman + Dead Reckoning + Hold vị trí cũ + nội suy 60 FPS)
  if(droneTrack.hasFix) {
    if (droneTrack.trail.length >= 2) {
      const trailPts = droneTrack.trail.map(p => screen(project(p.lat, p.lon)));
      polyline(ctx, trailPts, '#f5b82e70', 2.5, [4, 4]);
    }
    const [dx, dy] = screen(project(droneTrack.visLat, droneTrack.visLon));
    const ageSec = (performance.now() - droneTrack.lastRxMs) / 1000;
    const isHeld = ageSec >= 3.0 || droneStatus.link_state === 'LOST';
    dot(ctx, dx, dy, 17, isHeld ? '#b38b3224' : '#f5b82e34');
    dot(ctx, dx, dy, 9, isHeld ? '#c9972c' : '#f5b82e', '#fff', 2.5);
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate((droneTrack.visHeading * Math.PI) / 180);
    ctx.fillStyle = '#1b1400';
    ctx.beginPath();
    ctx.moveTo(0, -5); ctx.lineTo(4, 4); ctx.lineTo(0, 2); ctx.lineTo(-4, 4); ctx.closePath();
    ctx.fill();
    ctx.restore();
    if (dx >= 0 && dx < w && dy >= 0 && dy < h) {
      const altTag = droneTrack.alt > 0 ? ' · ' + Math.round(droneTrack.alt) + 'm' : '';
      const tag = isHeld ? (t('droneHold') + ' · ' + Math.round(ageSec) + 's') : (t('droneMarker') + altTag);
      label(ctx, tag, Math.max(4, Math.min(w - 165, dx + 13)), dy - 26, isHeld ? '#f3e7c9' : '#fff5d6', '#6b4700');
    }
  }
  const mpp=metresPerPixel(unproject(center).lat,worldSize());
  const power=10 ** Math.floor(Math.log10(82*mpp));
  const metres=[5,2,1].map(n=>n*power).find(n=>n<=82*mpp)??power;
  const base=h-21, length=metres/mpp;
  polyline(ctx,[[14,base-4],[14,base],[14+length,base],[14+length,base-4]],'#d7f5ef',2);
  label(ctx,metres>=1000?metres/1000+' km':metres+' m',12,base-29,'#10212e','#eef9f8');
  $('undo').disabled=!undo.length;
  $('save').disabled=route.length<1;
}

function isStale() { return !!position && (Date.now()-position.timestamp>60000 || Boolean(geoState)); }
function updateGeo() {
  const point=position ?? (centered && manual ? unproject(center) : null);
  $('coordinates').textContent=point ? point.lat.toFixed(6)+'°, '+point.lon.toFixed(6)+'°' : '—';
  const stale=isStale();
  const precision=position && Number.isFinite(position.accuracy) ? ' · ±'+Math.round(position.accuracy)+' m' : '';
  const age=stale ? ' · '+Math.max(0,Math.round((Date.now()-position.timestamp)/1000))+' s' : '';
  $('gpsState').textContent=position ? t(stale?'old':'accuracy')+precision+age :
    t(geoState || (manual?'manual':'unlocated'));
  $('gpsState').dataset.stale=String(stale||Boolean(geoState&&geoState!=='locating'));
  const total=route.reduce((sum,point,i)=>i ? sum+distance(route[i-1],point):sum,0);
  $('routeStats').textContent=route.length ? (total>=1000?(total/1000).toFixed(2)+' km':Math.round(total)+' m') : '';
}

function focusMap(point, fallbackZoom=17) {
  Object.assign(center,project(point.lat,point.lon));centered=true;zoom=fallbackZoom;
}
function stopLocation() {
  geoGeneration++;
  if(watchId!==null) navigator.geolocation.clearWatch(watchId);
  watchId=null;
  if(geoState==='locating') geoState='';
}
function locate() {
  stopLocation();
  if (!navigator.geolocation) {geoState='unavailable';updateGeo();return;}
  geoState='locating';updateGeo();
  const generation=geoGeneration;
  let first=true;
  watchId=navigator.geolocation.watchPosition(({coords,timestamp})=>{
    if(generation!==geoGeneration)return;
    const {latitude:lat,longitude:lon,accuracy}=coords;
    if(!Number.isFinite(lat)||!Number.isFinite(lon)||Math.abs(lat)>LIMIT||Math.abs(lon)>180) {
      geoState='limit';updateGeo();return;
    }
    // Lọc EMA nhẹ + chặn bước nhảy GPS Wi-Fi quá kém khi đổi Hotspot để trạm xanh không bị giật
    if (position && Number.isFinite(position.accuracy) && position.accuracy < 80 && Number.isFinite(accuracy) && accuracy > 350) {
      return;
    }
    if (position && !first) {
      const ema = (Number.isFinite(accuracy) && accuracy > 80) ? 0.22 : 0.45;
      position = {
        lat: position.lat + (lat - position.lat) * ema,
        lon: position.lon + (lon - position.lon) * ema,
        accuracy,
        timestamp
      };
    } else {
      position = {lat, lon, accuracy, timestamp};
    }
    geoState='';
    manual=false;
    if(first||!centered) {
      const useful=Number.isFinite(accuracy)?Math.max(accuracy,30):30;
      const chosen=clamp(Math.floor(Math.log2(2*Math.PI*6378137*Math.cos(lat*Math.PI/180)*80/(256*useful))),8,basemap==='satellite'?15:17);
      focusMap(position,chosen);
      first=false;
      refresh();
    } else {
      drawLive();
      updateGeo();
    }
  }, error=>{
    if(generation!==geoGeneration)return;
    geoState={1:'denied',2:'unavailable',3:'timeout'}[error.code]||'unavailable';
    refresh();
  },{enableHighAccuracy:true,maximumAge:0,timeout:12000});
}

function setToolsMenuOpen(open) {
  const dd=$('toolsDropdown'), btn=$('toolsMenuBtn');
  if(!dd||!btn) return;
  dd.hidden=!open;
  btn.setAttribute('aria-expanded',String(Boolean(open)));
}
function setTool(value) {
  tool=value; map.parentElement.dataset.tool=value;
  ['pan','waypoints','area'].forEach(id=>$(id).setAttribute('aria-pressed',String(id===tool)));
  const btn=$('toolsMenuBtn');
  if(btn) btn.dataset.activeTool=String(tool!=='pan');
  setToolsMenuOpen(false);
  refresh();
}
function snapshot() { return {route:route.map(p=>({...p})),survey:survey?.map(p=>({...p}))??null}; }
function remember(s=snapshot()) { undo.push(s);if(undo.length>25)undo.shift(); }
function zoomBy(amount,x=map.clientWidth/2,y=map.clientHeight/2) {
  if(mode!=='live'||!centered) return;
  const anchor=world(x,y);zoom=clamp(zoom+amount,3,19);
  center.x=wrap(anchor.x-(x-map.clientWidth/2)/worldSize());
  center.y=clamp(anchor.y-(y-map.clientHeight/2)/worldSize(),0,1);
  drawLive();
}
function pointer(ev) {
  const bounds=map.getBoundingClientRect();
  return [ev.clientX-bounds.left,ev.clientY-bounds.top];
}
map.addEventListener('pointerdown', ev=>{
  if(mode!=='live'||!centered||gesture||ev.button!==0)return;
  const [x,y]=pointer(ev);
  const hit=tool==='area'?-1:route.findIndex(p=>{const [px,py]=screen(p);return Math.hypot(px-x,py-y)<14;});
  const type=hit>=0?'move':tool;
  gesture={id:ev.pointerId,type,x,y,from:world(x,y),to:world(x,y),center:{...center},hit,prior:snapshot(),moved:false};
  map.setPointerCapture(ev.pointerId);
});
map.addEventListener('pointermove', ev=>{
  if(!gesture||gesture.id!==ev.pointerId)return;
  const [x,y]=pointer(ev),dx=x-gesture.x,dy=y-gesture.y;
  gesture.moved ||= Math.hypot(dx,dy)>3;
  if(!gesture.moved)return;
  if(gesture.type==='pan') {
    center.x=wrap(gesture.center.x-dx/worldSize());center.y=clamp(gesture.center.y-dy/worldSize(),0,1);
  } else if(gesture.type==='area') gesture.to=world(x,y);
  else if(gesture.type==='move') route[gesture.hit]=world(x,y);
  drawLive();
});
map.addEventListener('pointerup', ev=>{
  if(!gesture||gesture.id!==ev.pointerId)return;
  const item=gesture;
  gesture=null;
  if(item.type==='move' && item.moved) remember(item.prior);
  if(item.type==='waypoints' && !item.moved && route.length<100) { remember();route.push(world(...pointer(ev))); }
  if(item.type==='area') {
    const [x,y]=pointer(ev);
    if(Math.abs(x-item.x)>=12&&Math.abs(y-item.y)>=12) {
      remember();survey=[item.from,world(x,y)];route=scanRows(...survey,22);
    } else $('notice').textContent=t('tooSmall');
  }
  drawLive();updateGeo();
});
map.addEventListener('pointercancel',()=>{
  if(gesture?.type==='move') route=gesture.prior.route;
  gesture=null; if(mode==='live')drawLive();
});
map.addEventListener('wheel', ev=>{
  if(mode==='live'&&centered) {ev.preventDefault();if(!gesture)zoomBy(ev.deltaY<0?1:-1,...pointer(ev));}
},{passive:false});
map.addEventListener('keydown', ev=>{
  if(!centered||mode!=='live')return;
  const delta={ArrowLeft:[-60,0],ArrowRight:[60,0],ArrowUp:[0,-60],ArrowDown:[0,60]}[ev.key];
  if(delta) {ev.preventDefault();Object.assign(center,world(map.clientWidth/2+delta[0],map.clientHeight/2+delta[1]));drawLive();}
  if(ev.key==='+'||ev.key==='-') zoomBy(ev.key==='+'?1:-1);
});

function saveRoute() {
  const data={version:1, points:route.map(unproject), area:survey?.map(unproject)??null};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='Drone_Route.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),500);
}
function valid(point) {
  return !!point && Number.isFinite(point.lat)&&Number.isFinite(point.lon)&&Math.abs(point.lat)<=LIMIT&&Math.abs(point.lon)<=180;
}
async function loadRoute(file) {
  if(!file) return;
  try {
    if(file.size>100000) throw Error('size');
    const data=JSON.parse(await file.text());
    if(mode!=='live')return;
    if(data.version!==1||!Array.isArray(data.points)||!data.points.length||data.points.length>100||!data.points.every(valid)||
       (data.area!==null&&(!Array.isArray(data.area)||data.area.length!==2||!data.area.every(valid)))) throw Error('route');
    remember();route=data.points.map(p=>project(p.lat,p.lon));
    survey=data.area?.map(p=>project(p.lat,p.lon))??null;
    focusMap(data.points[0]); manual=!position;
    $('notice').textContent=t('routeLoaded');
    refresh();
  } catch { $('notice').textContent=t('invalidRoute'); }
}

async function loadOptions() {
  if (location.protocol === 'file:') return;
  try {
    const [mRes, vRes] = await Promise.all([fetch('/api/models'), fetch('/api/videos')]);
    if (mRes.ok) {
      const mData = await mRes.json();
      const sel = $('modelSelect');
      sel.replaceChildren();
      for (const m of (mData.models || ['yolo26n_seg', 'yolo26n_merged'])) {
        const opt = document.createElement('option');
        opt.value = m; opt.textContent = m;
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
  // Giữ nguyên khung hình cũ (WebRTC-style Frame Hold) khi rớt gói tạm thời: KHÔNG ẩn #video hay chớp màn hình!
  const hasFrame = mode === 'live' && streamActive && ['live','hold','waiting','minimized'].includes(cameraState);
  $('video').hidden = !hasFrame;
  $('video').classList.toggle('clickable', mode === 'live' && cameraState === 'live' && streamActive);
  $('videoEmpty').hidden = mode !== 'live' || hasFrame;
  const busy = ['starting','waiting','live','hold'].includes(cameraState);
  $('startCamera').hidden = busy;
  $('stopCamera').hidden = !busy && cameraState !== 'minimized';
  $('videoMessage').textContent = cameraState === 'live' ? t('waiting') : t(cameraState);
  const fpsTag = liveFps > 0 ? ' · ' + liveFps.toFixed(1) + ' FPS' : '';
  const lockTag = droneStatus.locked_target_id !== null ? ' · LOCK #' + droneStatus.locked_target_id : '';
  $('captureState').textContent = (cameraState === 'live' || cameraState === 'hold')
    ? t('people') + ' · ' + peopleCount + fpsTag + lockTag
    : t(cameraState);

  const noteEl = $('cameraNoteText');
  if (droneStatus.connected) {
    const rtt = droneStatus.rtt_ms !== null ? ' · ' + droneStatus.rtt_ms + ' ms' : '';
    const off = droneStatus.center_offset
      ? ' · Δ(' + (droneStatus.center_offset.dx >= 0 ? '+' : '') + droneStatus.center_offset.dx + ',' + (droneStatus.center_offset.dy >= 0 ? '+' : '') + droneStatus.center_offset.dy + ')'
      : '';
    noteEl.textContent = 'C2 ' + String(droneStatus.mode || '').toUpperCase() + rtt + off + ' · ' + t('clickToLockHint');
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
    model: $('modelSelect').value || 'yolo26n_seg',
    reid_arch: ($('reidArchSelect') && $('reidArchSelect').value) || 'osnet_ain_x1_0',
    use_memory: $('useMemory').checked,
    record: $('recordVideo').checked
  };
}

let streamErrorCount = 0;
let streamFallbackMode = false;
let streamReconnectTimer = null;
let dronePollInFlight = false;

async function fetchWithTimeout(url, opts = {}, timeoutMs = 2500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, Object.assign({}, opts, {signal: ctrl.signal}));
  } finally {
    clearTimeout(timer);
  }
}

function attachMjpegStream(generation) {
  const img = $('video');
  streamActive = true;
  streamFallbackMode = false;
  img.src = '/api/stream?g=' + generation + '&t=' + Date.now();
}

$('video').addEventListener('load', () => {
  if (streamActive) streamErrorCount = 0;
});

$('video').addEventListener('error', () => {
  if (!streamActive || mode !== 'live') return;
  if (!['live', 'hold', 'minimized'].includes(cameraState)) return;
  streamErrorCount += 1;
  const gen = cameraGeneration;
  if (streamErrorCount >= 3) {
    streamFallbackMode = true;
    return;
  }
  if (streamReconnectTimer) clearTimeout(streamReconnectTimer);
  streamReconnectTimer = setTimeout(() => {
    if (gen !== cameraGeneration || mode !== 'live' || !streamActive) return;
    const img = $('video');
    img.src = '';
    img.src = '/api/stream?g=' + gen + '&r=' + streamErrorCount + '&t=' + Date.now();
  }, 500 * streamErrorCount);
});

async function startCamera() {
  const generation = ++cameraGeneration;
  if (location.protocol === 'file:') { cameraState = 'localOnly'; updateCamera(); return; }
  cameraState = 'starting';
  streamActive = false;
  streamErrorCount = 0;
  streamFallbackMode = false;
  updateCamera();
  try {
    const response = await fetchWithTimeout('/api/camera/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(buildSourcePayload())
    }, 6000);
    if (!response.ok) throw Error('start');
    let pollErrors = 0;
    while (generation === cameraGeneration && mode === 'live') {
      try {
        const res = await fetchWithTimeout('/api/camera', {}, 2500);
        if (!res.ok) throw Error('poll');
        const packet = await res.json();
        pollErrors = 0;
        if (generation !== cameraGeneration) return;
        cameraState = packet.state || 'idle';
        peopleCount = packet.people || 0;
        liveFps = packet.fps || 0;
        if (packet.drone) {
          droneStatus = packet.drone;
          if (droneStatus.drone_gps) ingestDroneGps(droneStatus.drone_gps);
          renderDroneStatus();
        }
        if (['live', 'hold', 'minimized'].includes(cameraState)) {
          if (!streamActive) {
            attachMjpegStream(generation);
          } else if (streamFallbackMode) {
            $('video').src = '/api/frame?t=' + Date.now();
          }
        }
        updateCamera();
        if (!['starting','live','hold','waiting','minimized','closed','missing'].includes(cameraState)) return;
        await new Promise(resolve => setTimeout(resolve, 400));
      } catch {
        if (generation !== cameraGeneration) return;
        pollErrors += 1;
        // Chịu lỗi mạng tạm thời tới 12 nhịp (~10s) thay vì giết phiên live sau 1 glitch
        if (pollErrors >= 12) {
          cameraState = 'error';
          updateCamera();
          return;
        }
        await new Promise(resolve => setTimeout(resolve, Math.min(1500, 250 * pollErrors)));
      }
    }
  } catch {
    if (generation === cameraGeneration) { cameraState = 'error'; updateCamera(); }
  }
}

function stopCamera() {
  const running = cameraState !== 'idle';
  cameraGeneration++;
  cameraState = 'idle';
  peopleCount = 0;
  liveFps = 0;
  streamActive = false;
  streamFallbackMode = false;
  streamErrorCount = 0;
  if (streamReconnectTimer) { clearTimeout(streamReconnectTimer); streamReconnectTimer = null; }
  const img = $('video');
  img.src = '';
  img.removeAttribute('src');
  if (running && location.protocol !== 'file:') {
    fetch('/api/camera/stop', {method: 'POST', keepalive: true}).catch(() => {});
  }
  if (mode === 'live') updateCamera();
}

function renderDroneStatus() {
  const st = droneStatus || {};
  const badge = $('c2Badge');
  const linkState = st.link_state || 'DISCONNECTED';
  const modeLbl = st.connected ? (st.mode === 'udp' ? 'UDP' : 'MOCK') + ' · ' + linkState : linkState;
  badge.textContent = modeLbl;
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
  else if (peopleCount > 0) mark.dataset.phase = 'detected';
  else mark.dataset.phase = '';
}

async function pollDroneStatus() {
  if (location.protocol === 'file:' || mode !== 'live' || dronePollInFlight) return;
  dronePollInFlight = true;
  try {
    const anchor = position ?? (centered ? unproject(center) : null);
    const q = anchor ? ('?lat=' + anchor.lat.toFixed(6) + '&lon=' + anchor.lon.toFixed(6)) : '';
    const r = await fetchWithTimeout('/api/drone/status' + q, {}, 2000);
    if (r.ok) {
      droneStatus = await r.json();
      if (droneStatus.drone_gps) ingestDroneGps(droneStatus.drone_gps);
      renderDroneStatus();
      updateCamera();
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
  $('c2AckMsg').textContent = 'Connecting…';
  try {
    const r = await fetch('/api/drone/connect', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await r.json();
    if (data.status) droneStatus = data.status;
    $('c2AckMsg').textContent = data.message || '';
    renderDroneStatus();
    updateCamera();
  } catch {
    $('c2AckMsg').textContent = 'Connection request failed.';
  }
}

async function disconnectDrone() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/drone/disconnect', {method: 'POST'});
    const data = await r.json();
    if (data.status) droneStatus = data.status;
    $('c2AckMsg').textContent = '';
    renderDroneStatus();
    updateCamera();
  } catch {}
}

async function pingDrone() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/drone/ping', {method: 'POST'});
    const data = await r.json();
    if (data.status) droneStatus = data.status;
    $('c2AckMsg').textContent = data.ok ? ('PONG RTT: ' + data.rtt_ms + ' ms') : (data.message || 'PING timeout');
    renderDroneStatus();
    updateCamera();
  } catch {}
}

async function scanDrones() {
  if (location.protocol === 'file:') return;
  const box = $('scanResults');
  box.hidden = false;
  box.replaceChildren();
  const loading = document.createElement('div');
  loading.className = 'scan-empty';
  loading.textContent = t('scanning');
  box.append(loading);
  $('scanDrones').disabled = true;
  try {
    const port = Number($('c2Port').value) || 14555;
    const r = await fetch('/api/drone/scan', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({port, include_wifi: true, timeout: 1.2})
    });
    const data = await r.json();
    box.replaceChildren();

    const udpHead = document.createElement('div');
    udpHead.className = 'scan-group';
    udpHead.textContent = t('scanUdpTitle');
    box.append(udpHead);

    const udpList = data.udp_devices || [];
    if (!udpList.length) {
      const empty = document.createElement('div');
      empty.className = 'scan-empty';
      empty.textContent = t('scanNoUdp');
      box.append(empty);
    } else {
      for (const dev of udpList) {
        const card = document.createElement('div');
        card.className = 'scan-card';
        const row = document.createElement('div');
        row.className = 'scan-item';
        const meta = document.createElement('div');
        meta.className = 'meta';
        const title = document.createElement('strong');
        title.textContent = dev.name + (dev.role ? ' (' + dev.role + ')' : '');
        const sub = document.createElement('small');
        sub.textContent = dev.host + ':' + dev.port + ' · ' + dev.rtt_ms + ' ms';
        meta.append(title, sub);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'primary';
        btn.textContent = t('c2Connect');
        btn.onclick = () => {
          $('c2Mode').value = 'udp';
          $('c2Host').value = dev.host;
          $('c2Port').value = String(dev.port);
          syncRtspHostFromDrone(dev.host);
          syncC2Inputs(false);
          connectDrone();
        };
        row.append(meta, btn);
        card.append(row);
        box.append(card);
      }
    }

    const wifiHead = document.createElement('div');
    wifiHead.className = 'scan-group';
    wifiHead.textContent = t('scanWifiTitle') + (data.current_ssid ? ' · ' + data.current_ssid : '');
    box.append(wifiHead);

    const wifiList = data.wifi_networks || [];
    if (!wifiList.length) {
      const empty = document.createElement('div');
      empty.className = 'scan-empty';
      empty.textContent = data.wifi_message || t('scanNoWifi');
      box.append(empty);
    } else {
      for (const net of wifiList.slice(0, 12)) {
        const card = document.createElement('div');
        card.className = 'scan-card';
        const row = document.createElement('div');
        row.className = 'scan-item';
        const meta = document.createElement('div');
        meta.className = 'meta';
        const title = document.createElement('strong');
        const lockIcon = net.secured ? '🔒 ' : '📶 ';
        title.textContent = lockIcon + (net.is_drone_ap ? '[DRONE AP] ' : '') + net.ssid;
        const sub = document.createElement('small');
        const parts = [net.signal + '%'];
        if (net.auth) parts.push(net.auth);
        if (net.connected) parts.push(t('wifiCurrent'));
        else if (net.saved) parts.push(t('wifiSaved'));
        sub.textContent = parts.join(' · ');
        meta.append(title, sub);

        const pwRow = document.createElement('div');
        pwRow.className = 'pw-row';
        pwRow.hidden = true;
        const pwInput = document.createElement('input');
        pwInput.type = 'password';
        pwInput.placeholder = t('wifiPwPlaceholder');
        pwInput.autocomplete = 'off';
        const pwGo = document.createElement('button');
        pwGo.type = 'button';
        pwGo.className = 'primary';
        pwGo.textContent = t('c2Connect');
        const pwCancel = document.createElement('button');
        pwCancel.type = 'button';
        pwCancel.textContent = t('cancel');
        const submitPw = () => {
          joinWifiSsid(net.ssid, pwInput.value, net.auth, pwRow, pwInput);
        };
        pwGo.onclick = submitPw;
        pwCancel.onclick = () => { pwRow.hidden = true; pwInput.value = ''; };
        pwInput.addEventListener('keydown', ev => {
          if (ev.key === 'Enter') { ev.preventDefault(); submitPw(); }
        });
        pwRow.append(pwInput, pwGo, pwCancel);

        const btn = document.createElement('button');
        btn.type = 'button';
        if (net.is_drone_ap && !net.connected) btn.className = 'primary';
        btn.textContent = net.connected ? t('wifiCurrent') : t('wifiJoinBtn');
        btn.disabled = !!net.connected;
        btn.onclick = () => {
          if (net.secured && !net.saved) {
            pwRow.hidden = false;
            pwInput.focus();
          } else {
            joinWifiSsid(net.ssid, null, net.auth, pwRow, pwInput);
          }
        };
        row.append(meta, btn);
        card.append(row, pwRow);
        box.append(card);
      }
    }
  } catch {
    box.replaceChildren();
    const err = document.createElement('div');
    err.className = 'scan-empty';
    err.textContent = 'Scan failed.';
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
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await r.json();
    $('c2Mode').value = 'udp';
    if (data.suggested_host) {
      $('c2Host').value = data.suggested_host;
      syncRtspHostFromDrone(data.suggested_host);
    }
    $('c2AckMsg').textContent = data.message || '';
    if (data.needs_password && pwRow) {
      pwRow.hidden = false;
      if (pwInput) pwInput.focus();
      return;
    }
    if (data.ok) {
      if (pwRow) { pwRow.hidden = true; if (pwInput) pwInput.value = ''; }
      setTimeout(() => { if ($('droneConnDialog').open && $('c2Mode').value === 'udp') scanDrones(); }, 2500);
    }
  } catch {
    $('c2AckMsg').textContent = 'Wi-Fi connect request failed.';
  }
}

async function unlockTarget() {
  if (location.protocol === 'file:') return;
  try {
    const r = await fetch('/api/target/unlock', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({reason: 'OPERATOR_UNLOCK'})
    });
    const data = await r.json();
    if (data.drone) droneStatus = data.drone;
    if (data.ack) $('c2AckMsg').textContent = '[' + data.ack.status + '] ' + data.ack.message;
    renderDroneStatus();
    updateCamera();
  } catch {}
}

$('video').addEventListener('click', async ev => {
  if (mode !== 'live' || cameraState !== 'live') return;
  if (!droneStatus.connected) {
    $('notice').textContent = t('c2NeedConnect');
    openDroneConnModal();
    return;
  }
  const img = $('video');
  const rect = img.getBoundingClientRect();
  const natW = img.naturalWidth || rect.width;
  const natH = img.naturalHeight || rect.height;
  const boxRatio = rect.width / rect.height;
  const imgRatio = natW / natH;
  const fit = img.dataset.fit || 'contain';
  let drawW = rect.width, drawH = rect.height, offX = 0, offY = 0;
  if (fit === 'contain') {
    if (imgRatio > boxRatio) {
      drawH = rect.width / imgRatio;
      offY = (rect.height - drawH) / 2;
    } else {
      drawW = rect.height * imgRatio;
      offX = (rect.width - drawW) / 2;
    }
  } else if (fit === 'cover') {
    if (imgRatio > boxRatio) {
      drawW = rect.height * imgRatio;
      offX = (rect.width - drawW) / 2;
    } else {
      drawH = rect.width / imgRatio;
      offY = (rect.height - drawH) / 2;
    }
  }
  const normX = (ev.clientX - rect.left - offX) / drawW;
  const normY = (ev.clientY - rect.top - offY) / drawH;
  if (normX < 0 || normX > 1 || normY < 0 || normY > 1) return;
  try {
    const r = await fetch('/api/target/click', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({norm_x: normX, norm_y: normY})
    });
    const data = await r.json();
    if (data.drone) droneStatus = data.drone;
    if (data.ok && data.ack) {
      $('c2AckMsg').textContent = '[' + data.ack.status + '] ' + data.ack.message;
      $('notice').textContent = '[' + data.ack.status + '] ' + data.ack.message;
    } else if (data.message) {
      $('c2AckMsg').textContent = data.message;
      $('notice').textContent = data.message;
    }
    renderDroneStatus();
    updateCamera();
  } catch {}
});

function runDemo(now) {
  if(!playing||mode!=='demo')return;
  demoTime=clamp(demoTime+(now-tick)/1000,0,30);tick=now;
  if(demoTime>=30) playing=false;
  drawDemo();if(playing)requestAnimationFrame(runDemo);
}
function setTime(time) {playing=false;demoTime=time;drawDemo();}
$('play').onclick=()=>{
  if(playing){playing=false;drawDemo();return;}
  if(demoTime>=30)demoTime=0;
  playing=true;tick=performance.now();requestAnimationFrame(runDemo);drawDemo();
};
$('seek').oninput=ev=>setTime(Number(ev.target.value));
document.querySelectorAll('[data-time]').forEach(button=>button.onclick=()=>setTime(Number(button.dataset.time)));
$('demoTab').onclick=()=>setMode('demo');
$('liveTab').onclick=()=>setMode('live');
$('vi').onclick=()=>language('vi');
$('en').onclick=()=>language('en');
$('cs').onclick=()=>language('cs');
$('fullscreen').onclick=()=>document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.addEventListener('fullscreenchange',refresh);
$('locate').onclick=locate;
$('plus').onclick=()=>zoomBy(1);
$('minus').onclick=()=>zoomBy(-1);
$('zoomRange').oninput=ev=>zoomBy(Number(ev.target.value)-zoom);
$('basemap').onchange=ev=>{
  basemap=ev.target.value;
  onlineReported=false;
  $('notice').textContent='';
  refresh();
};
for(const id of ['pan','waypoints','area']) $(id).onclick=()=>setTool(id);
$('undo').onclick=()=>{const state=undo.pop();if(state){route=state.route;survey=state.survey;refresh();}setToolsMenuOpen(false);};
$('save').onclick=()=>{saveRoute();setToolsMenuOpen(false);};
$('load').onchange=ev=>{loadRoute(ev.target.files[0]);ev.target.value='';setToolsMenuOpen(false);};
if($('toolsMenuBtn')) {
  $('toolsMenuBtn').onclick=ev=>{
    ev.stopPropagation();
    setToolsMenuOpen($('toolsDropdown').hidden);
  };
  document.addEventListener('click',ev=>{
    const wrap=$('tools');
    if(wrap && !$('toolsDropdown').hidden && !wrap.contains(ev.target)) setToolsMenuOpen(false);
  });
  document.addEventListener('keydown',ev=>{
    if(ev.key==='Escape' && $('toolsDropdown') && !$('toolsDropdown').hidden) setToolsMenuOpen(false);
  });
}
$('mapSettings').onclick=()=>{
  $('lat').value='';$('lon').value='';
  $('settingsError').textContent='';
  $('settings').showModal();
};
$('cancelSettings').onclick=()=>$('settings').close();
$('settingsForm').onsubmit=ev=>{
  ev.preventDefault();
  const lat=$('lat').value,lon=$('lon').value;
  if(lat||lon) {
    const point={lat:Number(lat),lon:Number(lon)};
    if(!lat||!lon||!valid(point)){$('settingsError').textContent=t('invalidCenter');return;}
    stopLocation();
    if(!position)geoState='';
    focusMap(point);manual=!position;
  }
  $('notice').textContent='';
  $('settings').close();refresh();
};

const openVideoAiModal = () => {
  syncSourceInputs();
  $('videoAiDialog').showModal();
};
const openDroneConnModal = () => {
  $('droneConnDialog').showModal();
  syncC2Inputs(true);
};
$('videoAiBtn').onclick = openVideoAiModal;
$('droneConnBtn').onclick = openDroneConnModal;
$('closeVideoAiDialog').onclick = () => $('videoAiDialog').close();
$('closeDroneConnDialog').onclick = () => $('droneConnDialog').close();
$('videoAiForm').onsubmit = ev => {
  ev.preventDefault();
  $('videoAiDialog').close();
  syncSourceInputs();
  startCamera();
};

$('sourceType').onchange = syncSourceInputs;
$('c2Mode').onchange = () => syncC2Inputs(true);
$('startCamera').onclick = startCamera;
$('stopCamera').onclick = stopCamera;
$('connectDrone').onclick = connectDrone;
$('connectManualDrone').onclick = () => { $('c2Mode').value = 'udp'; connectDrone(); };
$('disconnectDrone').onclick = disconnectDrone;
$('scanDrones').onclick = scanDrones;
$('pingDrone').onclick = pingDrone;
$('unlockTarget').onclick = unlockTarget;
$('unlockDialogBtn').onclick = unlockTarget;

// Chế độ co giãn video khớp khung (fill / cover / contain), nhớ cấu hình
function applyVideoFit(val, persist = true) {
  const modeVal = ['contain', 'cover', 'fill'].includes(val) ? val : 'contain';
  $('video').dataset.fit = modeVal;
  $('videoFit').value = modeVal;
  if (persist) {
    try { localStorage.setItem('gcs_video_fit', modeVal); } catch {}
  }
}
try {
  applyVideoFit(localStorage.getItem('gcs_video_fit') || 'contain', false);
} catch {
  applyVideoFit('contain', false);
}
$('videoFit').onchange = ev => applyVideoFit(ev.target.value, true);

// Thanh kéo tùy chỉnh tỉ lệ Camera (trái) / Mini-map (phải) trong Chế độ trực tiếp
const DEFAULT_SPLIT = 62;
let liveSplit = DEFAULT_SPLIT;
function applySplit(pct, persist = true) {
  liveSplit = clamp(Number(pct) || DEFAULT_SPLIT, 22, 78);
  $('panels').style.setProperty('--split', liveSplit.toFixed(2) + '%');
  $('splitHandle').setAttribute('aria-valuenow', String(Math.round(liveSplit)));
  if (persist) {
    try { localStorage.setItem('gcs_live_split', liveSplit.toFixed(2)); } catch {}
  }
  if (mode === 'live') drawLive();
}
try {
  const savedSplit = Number(localStorage.getItem('gcs_live_split'));
  if (Number.isFinite(savedSplit) && savedSplit >= 22 && savedSplit <= 78) liveSplit = savedSplit;
} catch {}
applySplit(liveSplit, false);

let splitDrag = null;
const splitHandle = $('splitHandle');
splitHandle.addEventListener('pointerdown', ev => {
  if (mode !== 'live' || ev.button !== 0) return;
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
  const pct = ((ev.clientX - rect.left) / rect.width) * 100;
  applySplit(pct, false);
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
  if (mode !== 'live') return;
  if (ev.key === 'ArrowLeft') { ev.preventDefault(); applySplit(liveSplit - 3, true); }
  else if (ev.key === 'ArrowRight') { ev.preventDefault(); applySplit(liveSplit + 3, true); }
  else if (ev.key === 'Home') { ev.preventDefault(); applySplit(DEFAULT_SPLIT, true); }
});

window.addEventListener('beforeunload', ev => {
  if (['live', 'hold', 'minimized'].includes(cameraState) && $('recordVideo') && $('recordVideo').checked) {
    ev.preventDefault();
    ev.returnValue = '';
  }
});
window.addEventListener('pagehide',()=>{
  stopLocation();
  if (!($('recordVideo') && $('recordVideo').checked && ['live', 'hold', 'minimized'].includes(cameraState))) {
    stopCamera();
  }
});
if(location.protocol!=='file:') {
  const pulse=()=>fetch('/api/pulse').catch(()=>{});
  pulse();setInterval(pulse,15000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)pulse();});
}
new ResizeObserver(refresh).observe($('mapStage'));
new ResizeObserver(refresh).observe(preview.parentElement);
let recentlyStale=false;
setInterval(()=>{
  if(mode!=='live')return;
  updateGeo();
  if(!['live','hold','waiting','minimized'].includes(cameraState)) pollDroneStatus();
  if(recentlyStale!==isStale()) {recentlyStale=isStale();drawLive();}
},1000);
const brand=$('brand').getContext('2d');
brand.fillStyle='#16354b';brand.beginPath();brand.roundRect(0,0,80,80,16);brand.fill();
polyline(brand,[[21,32],[34,36],[46,36],[59,32]],'#fff',4);
dot(brand,21,32,4,'#fff');dot(brand,59,32,4,'#fff');dot(brand,40,40,6,'#fff');
polyline(brand,[[20,56],[31,53],[40,56],[49,53],[60,56]],'#73d4c9',3);
focusMap({lat: 10.7769, lon: 106.7009}, 16);
manual = true;
loadOptions();
syncC2Inputs();
language('vi');
locate();
