#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Hay chay bang quyen root: sudo bash setup_pi5.sh" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="/opt/pi5_uav"
mkdir -p "${INSTALL_DIR}"

install_mediamtx() {
  local local_tar=""
  local candidate
  for candidate in "${SCRIPT_DIR}"/mediamtx_*_linux_arm64.tar.gz; do
    if [[ -f "${candidate}" ]]; then
      local_tar="${candidate}"
    fi
  done

  if [[ -n "${local_tar}" ]]; then
    echo "[*] Phat hien goi offline: ${local_tar}"
    tar -xzf "${local_tar}" -C "${INSTALL_DIR}" mediamtx
  else
    echo "[*] Khong co file offline, dang tai MediaMTX linux_arm64 moi nhat tu GitHub..."
    local url
    url="$(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/bluenviron/mediamtx/releases/latest",
    headers={"User-Agent": "pi5-uav-setup"},
)
with urllib.request.urlopen(req, timeout=20) as resp:
    data = json.loads(resp.read().decode("utf-8"))
for asset in data.get("assets", []):
    name = asset.get("name", "")
    if name.endswith("_linux_arm64.tar.gz"):
        print(asset["browser_download_url"])
        break
PY
)"
    if [[ -z "${url}" ]]; then
      echo "[ERROR] Khong tim thay goi linux_arm64.tar.gz tren GitHub Releases." >&2
      exit 1
    fi
    TMP_TAR="$(mktemp /tmp/mediamtx_arm64.XXXXXX.tar.gz)"
    trap 'rm -f "${TMP_TAR:-}"' EXIT
    curl -fsSL "${url}" -o "${TMP_TAR}"
    tar -xzf "${TMP_TAR}" -C "${INSTALL_DIR}" mediamtx
    rm -f "${TMP_TAR}"
    TMP_TAR=""
  fi
  chmod +x "${INSTALL_DIR}/mediamtx"
}

install_mediamtx

cp "${SCRIPT_DIR}/mediamtx.yml" "${INSTALL_DIR}/mediamtx.yml"
cp "${SCRIPT_DIR}/pi5_uav_agent.py" "${INSTALL_DIR}/pi5_uav_agent.py"
chmod +x "${INSTALL_DIR}/pi5_uav_agent.py"

cat >/etc/systemd/system/pi5-rtsp.service <<'EOF'
[Unit]
Description=Pi5 UAV RTSP Camera Stream (MediaMTX)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/pi5_uav
ExecStart=/opt/pi5_uav/mediamtx /opt/pi5_uav/mediamtx.yml
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

cat >/etc/systemd/system/pi5-uav-agent.service <<'EOF'
[Unit]
Description=Pi5 UAV UDP C2 Agent (Port 14555)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/pi5_uav
ExecStart=/usr/bin/python3 -u /opt/pi5_uav/pi5_uav_agent.py --port 14555 --name Pi5-UAV
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now pi5-rtsp.service pi5-uav-agent.service

PI_IP="$(hostname -I | awk '{print $1}')"
PI_IP="${PI_IP:-<PI5_IP>}"

echo "============================================================"
echo "[OK] Cai dat thanh cong Pi5 UAV RTSP + UDP C2 Agent!"
echo "  IP hien tai : ${PI_IP}"
echo "  RTSP URL    : rtsp://${PI_IP}:8554/live"
echo "  UDP C2 Port : ${PI_IP}:14555"
echo "  Xem log     : journalctl -u pi5-rtsp -u pi5-uav-agent -f"
echo "============================================================"
