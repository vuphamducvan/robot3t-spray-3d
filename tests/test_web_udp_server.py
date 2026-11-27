"""End-to-end tests for Robot3T HTTP Web Server and bidirectional Unity UDP bridge."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from web_server.robot3t_server import start_server
from web_server.udp_protocol import send_udp_json


def _http_get(url: str):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read()


def _http_post_json(url: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_web_server_http_and_bidirectional_udp():
    # Pick ephemeral local UDP ports so tests never collide with a running Unity editor
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", 0))
    fake_unity_cmd_port = rx_sock.getsockname()[1]
    rx_sock.settimeout(2.0)

    tmp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tmp_sock.bind(("127.0.0.1", 0))
    server_tele_port = tmp_sock.getsockname()[1]
    tmp_sock.close()

    httpd, backend = start_server(
        host="127.0.0.1",
        port=0,
        unity_host="127.0.0.1",
        unity_cmd_port=fake_unity_cmd_port,
        telemetry_port=server_tele_port,
        preload_yolo=False,
    )
    http_port = httpd.server_address[1]
    base_url = f"http://127.0.0.1:{http_port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Static HTML Web Studio renders cleanly
        code, html = _http_get(f"{base_url}/")
        assert code == 200
        assert b"ROBOT3T STUDIO" in html

        # 2. Fake Unity Client sends UDP telemetry -> Server receives & exposes in /api/status
        send_udp_json(
            {
                "type": "TELEMETRY",
                "sample_id": "pcl_test",
                "is_playing": True,
                "waypoint": 42,
                "total_waypoints": 200,
                "spray_on": True,
                "gun_tilt_deg": 14.5,
                "tcp_mm": [500.0, 200.0, 120.0],
                "joints_deg": [0, 10, 90, -10, -90, 0],
            },
            host="127.0.0.1",
            port=server_tele_port,
        )
        time.sleep(0.15)
        code, raw = _http_get(f"{base_url}/api/status")
        assert code == 200
        st = json.loads(raw.decode("utf-8"))
        assert st["ok"] is True
        assert st["unity"]["connected"] is True
        assert st["unity"]["waypoint"] == 42
        assert abs(st["unity"]["gun_tilt_deg"] - 14.5) < 1e-3

        # 3. Web UI sends remote UDP command -> Fake Unity Client receives JSON datagram
        code, res = _http_post_json(f"{base_url}/api/unity/command", {"cmd": "PLAY"})
        assert code == 200 and res["ok"] is True
        pkt_bytes, _ = rx_sock.recvfrom(4096)
        pkt = json.loads(pkt_bytes.decode("utf-8"))
        assert pkt["cmd"] == "PLAY"

        # 4. List samples endpoint returns available PLY files
        code, raw = _http_get(f"{base_url}/api/samples")
        assert code == 200
        samples = json.loads(raw.decode("utf-8"))["samples"]
        assert isinstance(samples, list)
    finally:
        httpd.shutdown()
        httpd.server_close()
        backend.shutdown()
        rx_sock.close()
