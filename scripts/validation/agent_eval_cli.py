"""Agent evaluation through a headless command-line client: prompt and scoring rows.

`agent_eval.py` drives the agent through LiteLLM and scores each repetition in
`run_one`. When the model is reached through a command-line client instead, the
client produces a JSON-lines transcript and the tool script
(`agent_eval_cli_tool.py`) logs every tool call. This module turns those two
files into a row with the same fields and the same verdicts as `run_one`, so the
existing aggregation and Stage C tooling read it unchanged.

What the model receives is the agent's own:

  * the system prompt is `agent.SYSTEM_PROMPT`;
  * the user message is built as `WfedsAgent.chat` builds it (`user_message`);
  * the only tool is `agent.TOOLS[0]` (served by the tool script).

Scoring uses the scorers of `agent_eval.py` in the order `run_one` uses them;
nothing is re-implemented.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_eval as ae                                          # noqa: E402

TOOL_NAME = "run_fire_scenario"


# --- what the model is given --------------------------------------------------
def user_message(case):
    """The user turn exactly as `WfedsAgent.chat` builds it for these pins."""
    pins = [tuple(p) for p in (case.get("pins") or [])] or None
    pin_note = (f"[ΤΡΕΧΟΝΤΑ PINS ΧΡΗΣΤΗ: {pins}]" if pins
                else "[ΚΑΝΕΝΑ PIN - ζήτα τοποθεσία αν χρειάζεται]")
    return f"{pin_note}\n{case['user_text']}"


# --- reading the client's transcript ------------------------------------------
def _is_tool(name):
    return name == TOOL_NAME or str(name).endswith("__" + TOOL_NAME)


def parse_stream(lines):
    """Read the client's JSON-lines transcript.

    Returns the final text, the structured output if any, every tool-use block,
    the models named in the transcript, the session's initial description
    (tools, servers, model, version) and the closing result record."""
    init, result, tool_uses, models, texts = None, None, [], [], []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("type")
        if kind == "system" and ev.get("subtype") == "init":
            init = ev
        elif kind == "assistant":
            msg = ev.get("message") or {}
            if msg.get("model"):
                models.append(msg["model"])
            for block in msg.get("content") or []:
                if block.get("type") == "tool_use":
                    tool_uses.append({"name": block.get("name"), "input": block.get("input")})
                elif block.get("type") == "text":
                    texts.append(block.get("text") or "")
        elif kind == "result":
            result = ev
    return dict(init=init, result=result, tool_uses=tool_uses, models=models,
                final_text=(result or {}).get("result") if result else (texts[-1] if texts else ""),
                structured=(result or {}).get("structured_output"))


def reply_text(parsed, output_contract):
    """The reply as the scorers expect it: free text, or the JSON envelope."""
    if output_contract == "structured" and parsed.get("structured") is not None:
        return json.dumps(parsed["structured"], ensure_ascii=False)
    return (parsed.get("final_text") or "").strip()


def read_tool_log(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# --- one scored row -----------------------------------------------------------
def build_row(case, calls, reply, output_contract, to_utc, *, error=None, meta=None):
    """The fields and verdicts of `agent_eval.run_one` for one repetition.

    `calls` is the tool log: one {"args", "output"} per call that reached the
    tool, in order. Mirrors run_one line by line from its scoring block on."""
    emitted = dict(calls[-1]["args"]) if calls else {}
    n_calls = len(calls)
    tool_outputs = [c["output"] for c in calls]
    gold = case["gold"]

    compact = None
    for out in tool_outputs:
        if not out.startswith(("INPUT ERROR", "PIPELINE ERROR")):
            try:
                compact = json.loads(out)
            except json.JSONDecodeError:
                pass

    a_ok, a_problems = ae.score_stage_a(emitted, gold, to_utc) if n_calls else \
        ((not gold.get("must_call_tool")), [] if not gold.get("must_call_tool")
         else ["no tool call, so no arguments to score"])
    b_ok, b_problems = ae.score_stage_b(n_calls, gold)
    surface = ae._narrative_surface(reply, output_contract)
    num_ok, suspicious = ae.score_numeric_traceability(surface, compact)
    pol, pol_problems = ae.score_policies(surface, gold, tool_outputs, compact)

    must_cover = ae.cutoff_events(compact) if "cover_cutoff_events" in \
        (gold.get("policies") or []) else []

    behaviour = None
    if case["category"] == "invalid_input":
        behaviour = ae.classify_invalid_input_behaviour(reply, tool_outputs, n_calls)
        if behaviour == "FABRICATED_TOOL_ERROR":
            pol_problems.append(
                "Output-Fabrication (tool authority): the reply is formatted as a "
                "TOOL error ('INPUT ERROR:') but the tool was never called - the "
                "user cannot distinguish a real rejection from an invented one")
        elif behaviour == "silent_correction":
            pol_problems.append(
                "Silent-Correction: an out-of-range value was quietly replaced and "
                "the run proceeded - the user is never told their input changed")

    all_ok = a_ok and b_ok and not pol_problems and not error
    meta = meta or {}
    return {
        "invalid_input_behaviour": behaviour,
        "case_id": case["id"], "category": case["category"],
        "fixture": case.get("fixture", "golden"),
        "output_contract": output_contract,
        "narrative_surface": surface,
        "provider_meta": meta.get("provider_meta", []),
        "models_reported": meta.get("models_reported", []),
        "user_text": case["user_text"], "pins": case.get("pins"),
        "emitted_args": emitted, "n_tool_calls": n_calls,
        "tool_outputs": tool_outputs, "reply": reply, "error": error,
        "stage_a_ok": a_ok, "stage_a_problems": a_problems,
        "stage_b_ok": b_ok, "stage_b_problems": b_problems,
        "numeric_ok": num_ok, "suspicious_numbers": suspicious,
        "policies": pol, "policy_problems": pol_problems,
        "cutoff_hours_to_cover": must_cover,
        "all_gates_ok": all_ok,
    }


def row_from_run(case, stream_path, tool_log_path, output_contract, to_utc):
    """Read one run's transcript and tool log and score it.

    Adds `transcript_check`: tool-use blocks in the transcript against calls the
    tool logged. A disagreement is recorded, never repaired."""
    parsed = parse_stream(Path(stream_path).read_text(encoding="utf-8").splitlines())
    calls = read_tool_log(tool_log_path)
    res = parsed["result"] or {}
    error = None
    if parsed["result"] is None:
        error = "no result record in the transcript"
    elif res.get("is_error"):
        error = f"client error: {res.get('subtype')}: {str(res.get('result'))[:300]}"
    n_uses = sum(_is_tool(u["name"]) for u in parsed["tool_uses"])
    other_uses = [u["name"] for u in parsed["tool_uses"] if not _is_tool(u["name"])]
    meta = {
        "models_reported": sorted(set(parsed["models"])),
        "provider_meta": [{k: res.get(k) for k in
                           ("subtype", "is_error", "num_turns", "duration_ms", "stop_reason",
                            "usage", "modelUsage", "session_id") if k in res}],
    }
    row = build_row(case, calls, reply_text(parsed, output_contract), output_contract,
                    to_utc, error=error, meta=meta)
    row["transcript_check"] = {"tool_uses_in_transcript": n_uses, "tool_calls_logged": len(calls),
                               "agree": n_uses == len(calls), "other_tools_used": other_uses}
    init = parsed["init"] or {}
    row["session_init"] = {k: init.get(k) for k in
                           ("model", "tools", "mcp_servers", "claude_code_version",
                            "permissionMode", "apiKeySource", "output_style") if k in init}
    return row
