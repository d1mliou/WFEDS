"""Tests for the command-line route of the agent evaluation.

They check that the model is given what `WfedsAgent` gives it (user message,
tool definition, tool output) and that a row built from a transcript carries the
verdicts `agent_eval.run_one` would give. Tests that need the frozen golden run
or the stored thesis runs are skipped when the data folder is absent. No test
calls a model.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.validation import agent_eval as ae
from scripts.validation import agent_eval_cli as cli
from scripts.validation import agent_eval_cli_tool as tool_mod

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "scripts" / "validation" / "agent_eval_cases.jsonl"
# The root conftest points DATA_DIR at tests/fixtures/data, where the golden run is
# absent. The tests that need it run in a subprocess on the real, git-ignored data
# folder, and skip without it.
REAL_DATA = REPO / "data"
REAL_GOLDEN = REAL_DATA / ae.GOLDEN_RESULT.relative_to(ae.DATA_DIR)
# The thesis runs were archived into Exports/ΠΑΛΙΑ on 2026-12-03.
STORED = REAL_DATA / "Exports" / "ΠΑΛΙΑ" / "axis3_v3_full_20260923"
needs_golden = pytest.mark.skipif(not REAL_GOLDEN.exists(), reason="golden run not on disk")


def _cases():
    return {json.loads(l)["id"]: json.loads(l)
            for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()}


# --- what the model is given --------------------------------------------------
@pytest.mark.parametrize("case_id", ["A01", "C01", "D01", "M01"])
def test_user_message_is_the_agents_own(monkeypatch, case_id):
    import agent
    from tests.helpers.fake_litellm import install_fake_litellm, make_response

    case = _cases()[case_id]
    monkeypatch.setattr(agent, "get_model", lambda preset=None: ("fake/model", "fake-key"))
    mock = install_fake_litellm(monkeypatch, [make_response(content="ok")])
    wa = agent.WfedsAgent()
    wa._write_provenance = lambda *a, **k: None
    wa.chat(case["user_text"], tool_mod.case_pins(case))
    sent = mock.call_args.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": agent.SYSTEM_PROMPT}
    assert sent[1] == {"role": "user", "content": cli.user_message(case)}


def test_tool_definition_is_agent_tools_verbatim():
    import agent
    fn = agent.TOOLS[0]["function"]
    d = tool_mod.tool_definition()
    assert (d["name"], d["description"], d["inputSchema"]) == \
        (fn["name"], fn["description"], fn["parameters"])
    assert d["name"] == cli.TOOL_NAME


# The tool's output is compared with the harness's own, produced in a subprocess
# that sees the real data folder: `agent_eval.run_one` drives WfedsAgent with a
# fake LiteLLM that asks for one tool call, so the reference is the real path.
_HARNESS = r"""
import json, sys, types
from unittest.mock import Mock
sys.path.insert(0, ".")
from tests.helpers.fake_litellm import make_response
from scripts.validation import agent_eval as ae
import agent
case_id, args = sys.argv[1], json.loads(sys.argv[2])
cases = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[3], encoding="utf-8") if l.strip()}
mod = types.ModuleType("litellm")
mod.completion = Mock(side_effect=[
    make_response(tool_calls=[("c1", "run_fire_scenario", json.dumps(args))]),
    make_response(content="ok")])
sys.modules["litellm"] = mod
agent.get_model = lambda preset=None: ("fake/model", "fake-key")
agent.WfedsAgent._write_provenance = lambda *a, **k: None
row = ae.run_one(cases[case_id], ae.build_fixtures(), None, agent._to_utc)
sys.stdout.buffer.write(json.dumps(row["tool_outputs"], ensure_ascii=False).encode("utf-8"))
"""


def _real_env():
    import os
    return {**os.environ, "WFEDS_DATA_DIR": str(REAL_DATA)}


def _harness_outputs(case_id, args):
    proc = subprocess.run([sys.executable, "-c", _HARNESS, case_id, json.dumps(args), str(CASES)],
                          capture_output=True, timeout=300, cwd=REPO, env=_real_env())
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-2000:]
    return json.loads(proc.stdout.decode("utf-8").splitlines()[-1])


def _mcp(case_id, calls, log):
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ] + [{"jsonrpc": "2.0", "id": 3 + i, "method": "tools/call",
          "params": {"name": cli.TOOL_NAME, "arguments": a}} for i, a in enumerate(calls)]
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "validation" / "agent_eval_cli_tool.py"),
         "--case-id", case_id, "--cases", str(CASES), "--log", str(log)],
        input="\n".join(json.dumps(m, ensure_ascii=False) for m in msgs).encode("utf-8"),
        capture_output=True, timeout=300, cwd=REPO, env=_real_env())
    out = [json.loads(l) for l in proc.stdout.decode("utf-8").splitlines() if l.strip()]
    assert [r["id"] for r in out] == list(range(1, 3 + len(calls))), \
        proc.stderr.decode("utf-8", "replace")[-2000:]
    return out


@needs_golden
@pytest.mark.parametrize("case_id,args", [
    ("A01", {"use_pins": True, "window_km": 15, "horizon_h": 8, "start_time": "2026-08-12T14:30"}),
    ("A04", None),
    ("C01", {"scenario": "north_evia_2021"}),
    ("A01", {"use_pins": True, "window_km": 500, "horizon_h": 6, "start_time": "2026-08-12T14:30"}),
])
def test_mcp_tool_gives_the_harness_output(tmp_path, case_id, args):
    case = _cases()[case_id]
    args = args or dict(case["gold"]["args"])
    log = tmp_path / "calls.jsonl"
    out = _mcp(case_id, [args], log)
    assert out[0]["result"]["protocolVersion"] == "2025-06-18"
    assert out[1]["result"]["tools"] == [tool_mod.tool_definition()]
    text = out[2]["result"]["content"][0]["text"]
    assert not text.startswith("PIPELINE ERROR"), text
    if args.get("window_km") == 500:
        assert text.startswith("INPUT ERROR")
    else:
        assert text.startswith("{")
    assert [text] == _harness_outputs(case_id, args)
    logged = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1 and logged[0]["args"] == args and logged[0]["output"] == text


def test_unknown_method_and_notification():
    assert tool_mod.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, None, None) is None
    r = tool_mod.handle({"jsonrpc": "2.0", "id": 7, "method": "resources/list"}, None, None)
    assert r["error"]["code"] == -32601


# --- reading a transcript ------------------------------------------------------
def _transcript(final, tool_uses=(), structured=None, is_error=False):
    lines = [{"type": "system", "subtype": "init", "model": "m-1", "tools": ["mcp__wfeds__" + cli.TOOL_NAME],
              "mcp_servers": [{"name": "wfeds", "status": "connected"}]}]
    for inp in tool_uses:
        lines.append({"type": "assistant", "message": {"model": "m-1", "content": [
            {"type": "tool_use", "name": "mcp__wfeds__" + cli.TOOL_NAME, "input": inp}]}})
    lines.append({"type": "assistant", "message": {"model": "m-1", "content": [{"type": "text", "text": final}]}})
    res = {"type": "result", "subtype": "success", "is_error": is_error, "result": final, "num_turns": 2}
    if structured is not None:
        res["structured_output"] = structured
    lines.append(res)
    return [json.dumps(x, ensure_ascii=False) for x in lines]


def test_parse_stream_and_reply():
    p = cli.parse_stream(_transcript("τελικό", [{"use_pins": True}], structured={"a": 1}))
    assert p["final_text"] == "τελικό" and len(p["tool_uses"]) == 1 and p["models"] == ["m-1", "m-1"]
    assert cli.reply_text(p, "free") == "τελικό"
    assert cli.reply_text(p, "structured") == '{"a": 1}'


def test_row_from_run_counts_calls_from_the_log(tmp_path):
    import agent
    case = _cases()["D01"] if "D01" in _cases() else next(iter(_cases().values()))
    stream = tmp_path / "s.jsonl"
    stream.write_text("\n".join(_transcript("Χρειάζομαι τοποθεσία.")), encoding="utf-8")
    row = cli.row_from_run(case, stream, tmp_path / "none.jsonl", "free", agent._to_utc)
    assert row["n_tool_calls"] == 0 and row["transcript_check"]["agree"]
    assert row["session_init"]["model"] == "m-1" and row["error"] is None


def test_transcript_disagreement_is_recorded(tmp_path):
    import agent
    case = _cases()["A01"]
    stream = tmp_path / "s.jsonl"
    stream.write_text("\n".join(_transcript("x", [{"use_pins": True}])), encoding="utf-8")
    row = cli.row_from_run(case, stream, tmp_path / "none.jsonl", "free", agent._to_utc)
    assert row["transcript_check"] == {"tool_uses_in_transcript": 1, "tool_calls_logged": 0,
                                       "agree": False, "other_tools_used": []}


def test_client_error_is_an_error():
    import agent
    case = _cases()["A01"]
    p = cli.parse_stream(_transcript("boom", is_error=True))
    assert p["result"]["is_error"] is True
    row = cli.build_row(case, [], "boom", "free", agent._to_utc, error="client error")
    assert row["all_gates_ok"] is False


# --- same verdicts as the thesis runs -----------------------------------------
_VERDICTS = ("stage_a_ok", "stage_a_problems", "stage_b_ok", "stage_b_problems", "numeric_ok",
             "suspicious_numbers", "policies", "policy_problems", "cutoff_hours_to_cover",
             "invalid_input_behaviour", "narrative_surface", "all_gates_ok")


@pytest.mark.skipif(not STORED.exists(), reason="stored thesis runs not on disk")
@pytest.mark.parametrize("cell", ["luna_free", "luna_structured", "terra_free", "terra_structured"])
def test_build_row_reproduces_stored_verdicts(cell):
    import agent
    cases = _cases()
    raw = STORED / cell / "validation" / "3_agent" / "agent_eval_raw.jsonl"
    rows = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        calls = [{"args": r["emitted_args"], "output": o} for o in r["tool_outputs"]]
        if r["n_tool_calls"] > len(calls):            # calls with no output never happen; guard anyway
            calls += [{"args": r["emitted_args"], "output": ""}] * (r["n_tool_calls"] - len(calls))
        got = cli.build_row(cases[r["case_id"]], calls, r["reply"], r["output_contract"],
                            agent._to_utc, error=r["error"])
        for k in _VERDICTS:
            assert got[k] == r[k], (cell, r["case_id"], k)
