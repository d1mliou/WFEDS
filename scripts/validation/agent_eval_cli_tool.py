"""The `run_fire_scenario` tool for a headless command-line agent run (MCP, stdio).

The agent evaluation normally drives `WfedsAgent.chat` through LiteLLM
(`agent_eval.py`). When the model is reached through a command-line client
instead, the client must be given the same single tool. This script is that
tool: a minimal MCP server over stdio, started by the client for one run.

Nothing about the tool is re-implemented here:

  * the name, description and parameter schema are `agent.TOOLS` verbatim;
  * a call goes through the real `WfedsAgent._run_tool`, so the real input
    validator and the real `_compact` produce the text the model sees;
  * `run_scenario` is replaced, exactly as `agent_eval.run_one` replaces it, by
    `agent_eval.make_result` on the frozen golden run, so the output is derived
    from the arguments the model sent.

Every call is appended to a JSON-lines log (arguments and the returned text),
which is what the scoring reads; the client's own transcript is a cross-check.

    python scripts/validation/agent_eval_cli_tool.py --case-id A01 \\
        --cases scripts/validation/agent_eval_cases.jsonl --log calls.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_FALLBACK = "2025-06-18"
SERVER_NAME = "wfeds"


def load_case(cases_path, case_id):
    for line in Path(cases_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            case = json.loads(line)
            if case["id"] == case_id:
                return case
    raise SystemExit(f"case {case_id!r} not found in {cases_path}")


def case_pins(case):
    """The pins exactly as `agent_eval.run_one` passes them to the agent."""
    return [tuple(p) for p in (case.get("pins") or [])] or None


def tool_definition():
    """The MCP form of `agent.TOOLS[0]`, unchanged in name, text and schema."""
    from agent import TOOLS
    fn = TOOLS[0]["function"]
    return {"name": fn["name"], "description": fn["description"],
            "inputSchema": fn["parameters"]}


class FrozenTool:
    """One run's tool: the real `_run_tool` over the frozen fixture."""

    def __init__(self, case, fixtures):
        self.case = case
        self.fixtures = fixtures
        self.pins = case_pins(case)

    def call(self, args):
        import run_scenario as rs_mod
        from agent import WfedsAgent
        from agent_eval import make_result

        kind = self.case.get("fixture", "golden")
        original = rs_mod.run_scenario
        rs_mod.run_scenario = lambda **kw: make_result(self.fixtures, kind, **kw)
        try:
            holder = types.SimpleNamespace(_turn_runs=[])
            out, _files, _cards = WfedsAgent._run_tool(holder, dict(args), self.pins, None)
        finally:
            rs_mod.run_scenario = original
        return out


def handle(msg, tool, log_path):
    """One JSON-RPC message in, the response out (None for notifications)."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None
    if method == "initialize":
        version = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_FALLBACK
        result = {"protocolVersion": version, "capabilities": {"tools": {}},
                  "serverInfo": {"name": SERVER_NAME, "version": "1"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [tool_definition()]}
    elif method == "tools/call":
        params = msg.get("params") or {}
        if params.get("name") != tool_definition()["name"]:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32602, "message": f"unknown tool {params.get('name')!r}"}}
        args = params.get("arguments") or {}
        out = tool.call(args)
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "args": args, "output": out}, ensure_ascii=False) + "\n")
        result = {"content": [{"type": "text", "text": out}], "isError": False}
    else:
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args(argv)

    # The protocol owns stdout. Anything the imported pipeline prints goes to stderr.
    proto = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="\n", closefd=False)
    sys.stdout = sys.stderr

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent_eval import build_fixtures            # also puts agent/ and cell2fire/ on the path

    tool = FrozenTool(load_case(a.cases, a.case_id), build_fixtures())
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        response = handle(json.loads(raw.decode("utf-8")), tool, a.log)
        if response is not None:
            proto.write(json.dumps(response, ensure_ascii=False) + "\n")
            proto.flush()


if __name__ == "__main__":
    main()
