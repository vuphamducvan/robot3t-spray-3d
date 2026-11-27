"""Shared UDP JSON protocol constants and helpers for Robot3T Server <-> Unity Client."""

from __future__ import annotations

import json
import socket
import threading
import time


DEFAULT_HTTP_HOST = "0.0.0.0"
DEFAULT_HTTP_PORT = 8080
UNITY_CMD_HOST = "127.0.0.1"
UNITY_CMD_PORT = 9090      # Python Server -> Unity Client commands
SERVER_TELEMETRY_PORT = 9091  # Unity Client -> Python Server live telemetry


def send_udp_json(payload: dict, host: str = UNITY_CMD_HOST, port: int = UNITY_CMD_PORT) -> int:
    """Send a single UTF-8 JSON datagram to a UDP endpoint."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        return sock.sendto(data, (host, int(port)))


class UnityTelemetryReceiver:
    """Background UDP listener receiving real-time robot joint/TCP telemetry from Unity."""

    def __init__(self, host: str = "0.0.0.0", port: int = SERVER_TELEMETRY_PORT):
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._last_packet: dict = {}
        self._last_rx_time: float = 0.0
        self._unity_peer: tuple[str, int] | None = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.25)
        self._thread = threading.Thread(target=self._loop, name="UnityTelemetryUDP", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _loop(self):
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                raw, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(raw.decode("utf-8", errors="ignore"))
                if isinstance(msg, dict):
                    with self._lock:
                        self._last_packet = msg
                        self._last_rx_time = time.time()
                        self._unity_peer = addr
            except json.JSONDecodeError:
                continue

    def snapshot(self) -> dict:
        with self._lock:
            age = (time.time() - self._last_rx_time) if self._last_rx_time > 0 else 999.0
            connected = age <= 2.5
            snap = dict(self._last_packet)
            snap["connected"] = connected
            snap["last_seen_age_s"] = round(age, 2) if self._last_rx_time > 0 else None
            if self._unity_peer is not None:
                snap["unity_ip"] = self._unity_peer[0]
            return snap
