"""Smoke-test the MCP stdio transport without an MCP client dependency."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.Popen(
        [sys.executable, "-m", "adofai_layout.mcp_server"],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def send(payload: dict) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def recv() -> dict:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("server closed stdout before replying")
        return json.loads(line)

    send(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "smoke", "version": "0.1"},
            },
        }
    )
    init = recv()
    print("initialize:", init.get("result", {}).get("serverInfo", {}))
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = recv()
    print("tools:", [tool["name"] for tool in tools.get("result", {}).get("tools", [])])

    send(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "analyze_chart",
                "arguments": {"path": str(ROOT / "output" / "demo" / "rosette.adofai")},
            },
        }
    )
    result = recv()
    content = result.get("result", {}).get("content", [])
    print("call:", result.get("result", {}).get("isError"), content[0].get("text", "")[:160] if content else "")
    proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
