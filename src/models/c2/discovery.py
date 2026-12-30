"""
Tầng Model — Dò tìm Tự động Thiết bị Drone qua UDP Broadcast LAN & Quản lý Wi-Fi SSID Windows (`netsh wlan`).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from xml.sax.saxutils import escape as xml_escape

_DRONE_SSID_PATTERN = re.compile(
    r"(uav|drone|esp32|esp[_-]|sar[_-]?|fpv|dji|tello|pixhawk|ardupilot|px4)",
    re.IGNORECASE,
)


def _collect_broadcast_targets() -> List[str]:
    targets = ["127.0.0.1", "255.255.255.255", "192.168.4.255"]
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            parts = ip.split(".")
            if len(parts) == 4 and not ip.startswith("127."):
                subnet_bcast = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
                if subnet_bcast not in targets:
                    targets.append(subnet_bcast)
    except OSError:
        pass
    return targets


def discover_udp_drones(
    port: int = 14555,
    timeout_sec: float = 1.2,
    targets: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Quét tự động thiết bị Drone/ESP32/Pi trong LAN, Radmin VPN và localhost qua gói `DISCOVER_UAV`."""
    port = int(port)
    probe_targets = list(targets) if targets is not None else _collect_broadcast_targets()
    found: Dict[Tuple[str, int], Dict[str, Any]] = {}

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))
        sock.settimeout(0.15)

        t_send = time.perf_counter()
        probe = json.dumps({"type": "DISCOVER_UAV", "ts": time.time(), "version": "1.2"}).encode("utf-8")
        for dst in probe_targets:
            try:
                sock.sendto(probe, (dst, port))
            except OSError:
                continue

        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(4096)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            if str(msg.get("type", "")).upper() not in ("UAV_ANNOUNCE", "PONG"):
                continue
            host = str(msg.get("host") or addr[0])
            dev_port = int(msg.get("port") or addr[1])
            key = (host, dev_port)
            if key in found:
                continue
            found[key] = {
                "kind": "udp",
                "name": str(msg.get("name") or f"UAV-{host}"),
                "role": str(msg.get("role") or "drone"),
                "firmware": str(msg.get("firmware") or ""),
                "host": host,
                "port": dev_port,
                "rtt_ms": round(max(0.0, (time.perf_counter() - t_send) * 1000.0), 2),
                "fsm_state": str(msg.get("fsm_state") or "SEARCH_ALL_IDS"),
            }
    finally:
        sock.close()

    return sorted(found.values(), key=lambda d: (d["rtt_ms"], d["name"]))


def parse_netsh_wlan_networks(output: str) -> List[Dict[str, Any]]:
    """Phân tích đầu ra `netsh wlan show networks mode=bssid` thành danh sách Wi-Fi SSID sạch."""
    networks: Dict[str, Dict[str, Any]] = {}
    current_ssid: Optional[str] = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ssid = re.match(r"^SSID\s+\d+\s*:\s*(.*)$", line, re.IGNORECASE)
        if m_ssid:
            ssid = m_ssid.group(1).strip()
            current_ssid = ssid if ssid else None
            if current_ssid and current_ssid not in networks:
                networks[current_ssid] = {
                    "ssid": current_ssid,
                    "signal": 0,
                    "auth": "",
                    "secured": True,
                    "saved": False,
                    "is_drone_ap": bool(_DRONE_SSID_PATTERN.search(current_ssid)),
                }
            continue
        if not current_ssid:
            continue

        m_auth = re.match(r"^(?:Authentication|Xác thực)\s*:\s*(.+)$", line, re.IGNORECASE)
        if m_auth:
            auth_val = m_auth.group(1).strip()
            networks[current_ssid]["auth"] = auth_val
            networks[current_ssid]["secured"] = not auth_val.lower().startswith("open")
            continue

        m_sig = re.match(r"^(?:Signal|Tín hiệu)\s*:\s*(\d+)\s*%", line, re.IGNORECASE)
        if m_sig:
            sig = int(m_sig.group(1))
            if sig > networks[current_ssid]["signal"]:
                networks[current_ssid]["signal"] = sig

    return sorted(networks.values(), key=lambda n: (not n["is_drone_ap"], -n["signal"], n["ssid"].lower()))


def _parse_current_ssid(output: str) -> str:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m = re.match(r"^SSID\s*:\s*(.+)$", line, re.IGNORECASE)
        if m and not line.upper().startswith("BSSID"):
            return m.group(1).strip()
    return ""


def _parse_saved_profiles(output: str) -> Set[str]:
    profiles: Set[str] = set()
    for raw_line in output.splitlines():
        m = re.match(r"^(?:All User Profile|Current User Profile|Hồ sơ người dùng.*)\s*:\s*(.+)$", raw_line.strip(), re.IGNORECASE)
        if m:
            profiles.add(m.group(1).strip())
    return profiles


def _build_wlan_profile_xml(ssid: str, password: Optional[str] = None) -> str:
    """Tạo XML WLANProfile chuẩn Windows (WPA2-PSK AES hoặc Open)."""
    safe_ssid = xml_escape(ssid)
    hex_ssid = ssid.encode("utf-8").hex().upper()
    if password:
        safe_key = xml_escape(password)
        security_xml = f"""        <security>
            <authEncryption>
                <authentication>WPA2PSK</authentication>
                <encryption>AES</encryption>
                <useOneX>false</useOneX>
            </authEncryption>
            <sharedKey>
                <keyType>passPhrase</keyType>
                <protected>false</protected>
                <keyMaterial>{safe_key}</keyMaterial>
            </sharedKey>
        </security>"""
    else:
        security_xml = """        <security>
            <authEncryption>
                <authentication>open</authentication>
                <encryption>none</encryption>
                <useOneX>false</useOneX>
            </authEncryption>
        </security>"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
    <name>{safe_ssid}</name>
    <SSIDConfig>
        <SSID>
            <hex>{hex_ssid}</hex>
            <name>{safe_ssid}</name>
        </SSID>
    </SSIDConfig>
    <connectionType>ESS</connectionType>
    <connectionMode>manual</connectionMode>
    <MSM>
{security_xml}
    </MSM>
</WLANProfile>
"""


def _run_netsh_wlan(runner: Callable[..., Any], wlan_args: List[str], timeout_sec: float) -> Any:
    return runner(
        ["netsh", "wlan", *wlan_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        shell=False,
    )


def scan_wifi_networks(
    timeout_sec: float = 4.0,
    command_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Quét danh sách Wi-Fi SSID xung quanh trên Windows."""
    if command_runner is None and sys.platform != "win32":
        return {"supported": False, "current_ssid": "", "networks": [], "message": "Chỉ hỗ trợ quét Wi-Fi qua netsh trên Windows."}
    runner = command_runner or subprocess.run
    try:
        res_net = _run_netsh_wlan(runner, ["show", "networks", "mode=bssid"], timeout_sec)
        res_cur = _run_netsh_wlan(runner, ["show", "interfaces"], timeout_sec)
        res_prof = _run_netsh_wlan(runner, ["show", "profiles"], timeout_sec)
        if res_net.returncode != 0:
            return {
                "supported": True, "current_ssid": "", "networks": [],
                "message": (res_net.stderr or res_net.stdout or "Không thể quét card Wi-Fi.").strip(),
            }
        networks = parse_netsh_wlan_networks(res_net.stdout or "")
        current_ssid = _parse_current_ssid(res_cur.stdout or "") if res_cur.returncode == 0 else ""
        saved_profiles = _parse_saved_profiles(res_prof.stdout or "") if res_prof.returncode == 0 else set()
        for item in networks:
            item["connected"] = bool(current_ssid and item["ssid"] == current_ssid)
            item["saved"] = item["ssid"] in saved_profiles
        return {"supported": True, "current_ssid": current_ssid, "networks": networks, "message": ""}
    except Exception as exc:
        return {"supported": False, "current_ssid": "", "networks": [], "message": str(exc)}


def _add_temp_wlan_profile(
    runner: Callable[..., Any], ssid: str, pw: Optional[str], timeout_sec: float
) -> Tuple[bool, str]:
    xml_text = _build_wlan_profile_xml(ssid, password=pw)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", encoding="utf-8", delete=False) as tf:
            tf.write(xml_text)
            tmp_path = tf.name
        res_add = _run_netsh_wlan(runner, ["add", "profile", f"filename={tmp_path}", "user=current"], timeout_sec)
        return (res_add.returncode == 0, (res_add.stdout or res_add.stderr or "").strip())
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def connect_wifi_ssid(
    ssid: str,
    password: Optional[str] = None,
    auth: Optional[str] = None,
    timeout_sec: float = 8.0,
    command_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Kết nối laptop Windows vào một Wi-Fi SSID (hỗ trợ WPA2-PSK lẫn Open)."""
    clean_ssid = str(ssid or "").strip()
    if not clean_ssid or len(clean_ssid) > 64 or any(ch in clean_ssid for ch in ("\r", "\n", "\x00")):
        return {"ok": False, "message": "Tên Wi-Fi SSID không hợp lệ.", "suggested_host": "192.168.4.1"}
    clean_pw = str(password) if password is not None else ""
    if clean_pw and not (8 <= len(clean_pw) <= 63):
        return {
            "ok": False, "needs_password": True, "ssid": clean_ssid, "suggested_host": "192.168.4.1",
            "message": "Mật khẩu Wi-Fi WPA2 cần từ 8 đến 63 ký tự.",
        }
    if command_runner is None and sys.platform != "win32":
        return {"ok": False, "message": "Chức năng bắt Wi-Fi trực tiếp chỉ hỗ trợ trên Windows.", "suggested_host": "192.168.4.1"}

    runner = command_runner or subprocess.run
    try:
        is_open = bool(auth and str(auth).strip().lower().startswith("open"))
        if clean_pw:
            ok_add, add_msg = _add_temp_wlan_profile(runner, clean_ssid, clean_pw, timeout_sec)
            if not ok_add:
                return {
                    "ok": False, "needs_password": True, "ssid": clean_ssid, "suggested_host": "192.168.4.1",
                    "message": f"Không thể lưu hồ sơ Wi-Fi '{clean_ssid}': {add_msg}",
                }

        res = _run_netsh_wlan(runner, ["connect", f"name={clean_ssid}"], timeout_sec)
        if res.returncode != 0 and not clean_pw and is_open:
            ok_add, _ = _add_temp_wlan_profile(runner, clean_ssid, None, timeout_sec)
            if ok_add:
                res = _run_netsh_wlan(runner, ["connect", f"name={clean_ssid}"], timeout_sec)

        if res.returncode == 0:
            return {
                "ok": True, "ssid": clean_ssid, "suggested_host": "192.168.4.1",
                "message": f"Đã kết nối Wi-Fi '{clean_ssid}'. Đang dò Drone UDP…",
            }
        return {
            "ok": False, "needs_password": not is_open, "ssid": clean_ssid, "suggested_host": "192.168.4.1",
            "message": f"Wi-Fi '{clean_ssid}' yêu cầu mật khẩu hoặc chưa lưu trên Windows.",
        }
    except Exception as exc:
        return {"ok": False, "ssid": clean_ssid, "suggested_host": "192.168.4.1", "message": str(exc)}


def scan_drones_and_wifi(port: int = 14555, timeout_sec: float = 1.2, include_wifi: bool = True) -> Dict[str, Any]:
    """Chạy song song quét UDP Broadcast LAN và quét Wi-Fi SSID Windows."""
    udp_box: List[List[Dict[str, Any]]] = [[]]
    wifi_box: List[Dict[str, Any]] = [{"supported": False, "current_ssid": "", "networks": [], "message": ""}]

    t1 = threading.Thread(target=lambda: udp_box.__setitem__(0, discover_udp_drones(port=port, timeout_sec=timeout_sec)), daemon=True)
    t2 = threading.Thread(target=lambda: wifi_box.__setitem__(0, scan_wifi_networks()) if include_wifi else None, daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=timeout_sec + 1.5)
    t2.join(timeout=5.0)
    wifi_res = wifi_box[0]
    return {
        "udp_devices": udp_box[0],
        "wifi_networks": wifi_res.get("networks", []),
        "current_ssid": wifi_res.get("current_ssid", ""),
        "wifi_supported": wifi_res.get("supported", False),
        "wifi_message": wifi_res.get("message", ""),
    }
