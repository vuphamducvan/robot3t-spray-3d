"""Dobot CR10A TCP/IP trajectory sender (Dashboard port 29999 + Motion port 30003).

SAFETY FIRST:
- Runs in `--dry-run` mode by default.
- Refuses physical robot execution unless the validation report explicitly sets
  `physical_robot_execution_allowed: true` AND `--arm-physical-robot` is passed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import socket


def load_trace_commands(trace_csv: Path, speed_ratio: int = 30, spray_do_index: int = 1):
    """Build Dobot CR10A ASCII command sequence (JointMovJ + DO spray valve control)."""
    commands = [
        "ClearError()",
        "EnableRobot()",
        f"SpeedFactor({max(1, min(100, int(speed_ratio)))})",
    ]
    prev_spray = None
    with trace_csv.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            spray_on = str(row.get("spray_on", "false")).strip().lower() in {"1", "true", "yes"}
            if spray_on != prev_spray:
                commands.append(f"DOExecute({spray_do_index},{1 if spray_on else 0})")
                prev_spray = spray_on
            joints = [float(row[f"j{k}_deg"]) for k in range(1, 7)]
            commands.append(
                f"JointMovJ({joints[0]:.3f},{joints[1]:.3f},{joints[2]:.3f},"
                f"{joints[3]:.3f},{joints[4]:.3f},{joints[5]:.3f})"
            )
    commands.append(f"DOExecute({spray_do_index},0)")
    commands.append("Sync()")
    return commands


def send_commands_tcp(robot_ip: str, commands, dashboard_port: int = 29999, move_port: int = 30003):
    with socket.create_connection((robot_ip, dashboard_port), timeout=5.0) as dash, \
            socket.create_connection((robot_ip, move_port), timeout=5.0) as move:
        for cmd in commands:
            is_move = cmd.startswith(("JointMovJ", "MovJ", "MovL"))
            sock = move if is_move else dash
            sock.sendall((cmd + "\n").encode("ascii"))
            reply = sock.recv(1024).decode("ascii", errors="ignore").strip()
            print(f"[CR10A] {cmd} -> {reply}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ip", default="192.168.5.1")
    parser.add_argument("--speed-ratio", type=int, default=25)
    parser.add_argument("--spray-do", type=int, default=1)
    parser.add_argument("--arm-physical-robot", action="store_true",
                        help="Actually transmit commands over TCP/IP (requires measured calibration approval)")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    commands = load_trace_commands(args.trace, speed_ratio=args.speed_ratio, spray_do_index=args.spray_do)

    if not args.arm_physical_robot:
        print(f"[DRY-RUN] Generated {len(commands)} Dobot CR10A commands for {args.ip}:")
        for line in commands[:8]:
            print("  ", line)
        if len(commands) > 10:
            print(f"   ... ({len(commands) - 10} more commands) ...")
        for line in commands[-2:]:
            print("  ", line)
        return 0

    if not report.get("physical_robot_execution_allowed", False):
        raise PermissionError(
            "CHẶN AN TOÀN: validation_report có physical_robot_execution_allowed=false "
            "(chưa hoàn tất hiệu chuẩn Hand-Eye & TCP đo thật)."
        )

    send_commands_tcp(args.ip, commands)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
