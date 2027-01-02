#!/usr/bin/env python3
"""Raspberry Pi 5 UDP C2 Agent matching GCS `discovery.py` and `udp_transport.py`."""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple

FIRMWARE_VERSION = "pi5-agent-1.0"
STATE_SEARCH = "SEARCH_ALL_IDS"
STATE_LOCKED = "TARGET_LOCKED"


def clamp_offset(value: Any) -> float:
    """Validate finite numeric offset and clamp into [-1.0, 1.0] (BIBO safety)."""
    if isinstance(value, bool):
        raise ValueError("Offset cannot be bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric offset: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite offset rejected: {num!r}")
    return max(-1.0, min(1.0, num))


def _parse_target_id(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


class Pi5UAVAgent:
    """Stdlib-only UDP JSON C2 agent for Raspberry Pi 5 companion computer."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 14555,
        name: str = "Pi5-UAV",
        role: str = "drone",
        log_interval_sec: float = 0.5,
    ) -> None:
        self.host, self.port, self.bound_port = str(host), int(port), int(port)
        self.name, self.role, self.firmware = str(name), str(role), FIRMWARE_VERSION
        self._log_interval_sec = max(0.0, float(log_interval_sec))

        self.fsm_state: str = STATE_SEARCH
        self.locked_target_id: Optional[int] = None
        self.last_offset: Optional[Dict[str, Any]] = None
        self.offset_rx_count = self.rx_count = self.tx_count = 0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._rx_thread: Optional[threading.Thread] = None
        self._last_offset_log_mono: float = 0.0

    @property
    def local_port(self) -> int:
        return self.bound_port

    def start(self) -> int:
        with self._lock:
            if self._sock is not None:
                return self.bound_port
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(0.25)
            sock.bind((self.host, self.port))
            self._sock = sock
            self.bound_port = int(sock.getsockname()[1])
            self._stop_event.clear()
            self._rx_thread = threading.Thread(target=self._rx_loop, name="Pi5UAVAgentRx", daemon=True)
            self._rx_thread.start()
            return self.bound_port

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            sock, self._sock = self._sock, None
            rx_thread, self._rx_thread = self._rx_thread, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if rx_thread is not None and rx_thread is not threading.current_thread():
            rx_thread.join(timeout=1.0)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name, "role": self.role, "firmware": self.firmware,
                "host": self.host, "port": self.bound_port,
                "running": self._sock is not None and not self._stop_event.is_set(),
                "fsm_state": self.fsm_state, "locked_target_id": self.locked_target_id,
                "last_offset": dict(self.last_offset) if self.last_offset is not None else None,
                "offset_rx_count": self.offset_rx_count,
                "rx_count": self.rx_count, "tx_count": self.tx_count,
            }

    def _lock_ack(self, cid: str, status: str, tid: int, message: str) -> Dict[str, Any]:
        return {
            "type": "LOCK_ACK", "command_id": cid, "status": status,
            "locked_target_id": tid, "message": message, "timestamp": time.time(),
        }

    def _handle_lock(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(msg.get("command_id", ""))
        tid = _parse_target_id(msg.get("target_id"))
        if tid is None:
            return self._lock_ack(cid, "ACK_REJECTED", -1, f"Invalid target_id: {msg.get('target_id')!r}.")
        self.locked_target_id = tid
        self.fsm_state = STATE_LOCKED
        self.last_offset = None
        return self._lock_ack(cid, "ACK_OK", tid, f"{self.name} locked target ID #{tid}.")

    def _handle_unlock(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        cid, prev_id = str(msg.get("command_id", "")), self.locked_target_id
        self.locked_target_id = None
        self.last_offset = None
        self.fsm_state = STATE_SEARCH
        note = f"{self.name} unlocked ID #{prev_id}." if prev_id is not None else f"{self.name} already unlocked."
        return self._lock_ack(cid, "ACK_OK", -1, note)

    def _handle_offset(self, msg: Dict[str, Any]) -> None:
        tid = _parse_target_id(msg.get("target_id"))
        if self.fsm_state != STATE_LOCKED or self.locked_target_id is None or tid != self.locked_target_id:
            return
        try:
            dx, dy = clamp_offset(msg.get("dx")), clamp_offset(msg.get("dy"))
        except ValueError:
            return
        self.last_offset = {"target_id": tid, "dx": dx, "dy": dy, "timestamp": time.time()}
        self.offset_rx_count += 1
        now_mono = time.monotonic()
        if (now_mono - self._last_offset_log_mono) >= self._log_interval_sec:
            self._last_offset_log_mono = now_mono
            print(f"[OFFSET] id={tid} dx={dx:+.4f} dy={dy:+.4f} count={self.offset_rx_count}", flush=True)

    def handle_packet(self, msg: Any, addr: Optional[Tuple[str, int]] = None) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict):
            return None
        msg_type = str(msg.get("type", "")).upper()
        with self._lock:
            self.rx_count += 1
            if msg_type == "DISCOVER_UAV":
                return {
                    "type": "UAV_ANNOUNCE", "name": self.name, "role": self.role,
                    "firmware": self.firmware, "port": self.bound_port, "fsm_state": self.fsm_state,
                }
            if msg_type == "PING":
                return {
                    "type": "PONG", "seq": msg.get("seq"), "ts": msg.get("ts"),
                    "fsm_state": self.fsm_state, "locked_target_id": self.locked_target_id,
                }
            if msg_type == "LOCK_TARGET":
                return self._handle_lock(msg)
            if msg_type == "UNLOCK_TARGET":
                return self._handle_unlock(msg)
            if msg_type == "TARGET_OFFSET":
                self._handle_offset(msg)
        return None

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            reply = self.handle_packet(msg, addr)
            if reply is None:
                continue
            try:
                sock.sendto(json.dumps(reply).encode("utf-8"), addr)
                with self._lock:
                    self.tx_count += 1
            except OSError:
                continue


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raspberry Pi 5 UDP C2 Agent")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=14555, help="UDP port (default: 14555)")
    parser.add_argument("--name", default="Pi5-UAV", help="UAV announce name")
    parser.add_argument("--role", default="drone", help="UAV role string")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    agent = Pi5UAVAgent(host=args.host, port=args.port, name=args.name, role=args.role)
    stop_signal = threading.Event()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, lambda _s, _f: stop_signal.set())
    bound = agent.start()
    print(f"[Pi5UAVAgent] Listening udp://{args.host}:{bound} name={args.name} role={args.role}", flush=True)
    try:
        while not stop_signal.wait(0.5):
            pass
    finally:
        agent.stop()
        print("[Pi5UAVAgent] Stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
