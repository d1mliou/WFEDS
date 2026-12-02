"""Run the agent evaluation through Claude Code in headless mode.

The second route of the agent evaluation (see the README section "Agent
evaluation: two ways to call the model"). Each repetition is one separate
`claude -p` invocation that is given only what the agent gives the model:

  * `--system-prompt` replaces Claude Code's own. `--prompt v1` (the default) is
    `agent.SYSTEM_PROMPT`, the prompt every model of the thesis ran with;
    `--prompt v2` is `system_prompt_v2.txt`, the same instructions rewritten for
    Claude Opus 5.5. A session folder keeps one prompt version;
  * `--tools ""` switches every built-in tool off, and the only tool is
    `run_fire_scenario`, served by `agent_eval_cli_tool.py` over MCP;
  * the prompt is the user message as `WfedsAgent.chat` builds it;
  * the structured arm adds the frozen final-answer schema (`--json-schema`).

Every run starts in a new empty folder outside the repository, loads no
settings, skills, project files or memory, and keeps no session. The child
process gets the caller's environment minus every Claude and Anthropic
variable, so it uses Claude Code's own login and the caller's session
settings cannot leak in.

Outputs (git-ignored, under DATA_DIR):
    Exports/agent_eval_cli/<name>/
        provenance.json                   client version, model, flags, hashes
        <cell>/<case>_r<k>/stream.jsonl   the client's transcript
        <cell>/<case>_r<k>/tool_calls.jsonl
        <cell>/<case>_r<k>/command.json   the exact argument list
        <cell>/<case>_r<k>/stderr.txt
        <cell>/agent_eval_raw.jsonl       scored rows (the --score step)

A finished run (its transcript ends in a result record that is not an error) is
never repeated, so an interrupted session continues where it stopped. A run
stopped by the 5-hour usage window is repeated after the window resets; any
other client error, and the weekly window, stop the session, so a usage limit is
never recorded as an answer.

    python scripts/validation/agent_eval_cli_run.py --name pilot \\
        --cases-only A01,D01 --k 1
    python scripts/validation/agent_eval_cli_run.py --name pilot --score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_eval as ae                                          # noqa: E402
import agent_eval_cli as cli                                     # noqa: E402

MODEL = "claude-opus-5-5"
CELLS = {"low_free": ("low", "free"), "low_structured": ("low", "structured"),
         "high_free": ("high", "free"), "high_structured": ("high", "structured")}
SERVER = "wfeds"
TOOL_IN_CLIENT = f"mcp__{SERVER}__{cli.TOOL_NAME}"
TOOL_SCRIPT = HERE / "agent_eval_cli_tool.py"
EXPORTS = ae.DATA_DIR / "Exports" / "agent_eval_cli"
_DROP_PREFIXES = ("CLAUDE", "ANTHROPIC")
PROMPT_V2_PATH = HERE / "system_prompt_v2.txt"
PROMPT_VERSIONS = ("v1", "v2")


def system_prompt(version="v1"):
    """The system prompt of one prompt version."""
    if version == "v1":
        from agent import SYSTEM_PROMPT
        return SYSTEM_PROMPT
    if version == "v2":
        return PROMPT_V2_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    raise ValueError(f"unknown prompt version {version!r}")


def clean_env(env=None):
    """The caller's environment without any Claude or Anthropic variable."""
    env = dict(os.environ if env is None else env)
    return {k: v for k, v in env.items() if not k.upper().startswith(_DROP_PREFIXES)}


def mcp_config(case_id, cases_path, log_path, data_dir):
    return {"mcpServers": {SERVER: {
        "type": "stdio", "command": sys.executable,
        "args": [str(TOOL_SCRIPT), "--case-id", case_id, "--cases", str(cases_path),
                 "--log", str(log_path)],
        "env": {"WFEDS_DATA_DIR": str(data_dir), "PYTHONIOENCODING": "utf-8"}}}}


def command(claude_exe, case, effort, contract, mcp_config_path, prompt="v1"):
    """The argument list of one headless run."""
    from final_answer_schema import FINAL_ANSWER_SCHEMA

    argv = [claude_exe, "-p", cli.user_message(case),
            "--model", MODEL, "--effort", effort,
            "--system-prompt", system_prompt(prompt),
            "--tools", "",
            "--mcp-config", str(mcp_config_path), "--strict-mcp-config",
            "--allowedTools", TOOL_IN_CLIENT,
            "--permission-prompts", "none",
            "--setting-sources", "",
            "--disable-slash-commands", "--no-chrome",
            "--no-session-persistence",
            "--output-format", "stream-json", "--verbose"]
    if contract == "structured":
        argv += ["--json-schema", json.dumps(FINAL_ANSWER_SCHEMA, ensure_ascii=False)]
    return argv


def tool_connected(parsed):
    """True when the session started with the tool server connected and the
    tool offered to the model. Without it the model answers with no tool at all,
    which is a fault of the harness, not an answer to score."""
    init = parsed.get("init") or {}
    servers = {s.get("name"): s.get("status") for s in init.get("mcp_servers") or []}
    return servers.get(SERVER) == "connected" and TOOL_IN_CLIENT in (init.get("tools") or [])


def is_finished(stream_path):
    """True when the transcript shows the tool connected and ends in a result
    record that is not an error.

    A run that ended in a client error (a usage limit, a dropped connection) or
    started without the tool is not an answer of the model, so it is repeated
    rather than scored."""
    p = Path(stream_path)
    if not p.exists():
        return False
    parsed = cli.parse_stream(p.read_text(encoding="utf-8").splitlines())
    res = parsed["result"]
    return res is not None and not res.get("is_error") and tool_connected(parsed)


def limit_wait(stream_path, now, max_wait=6 * 3600):
    """Seconds to wait when the run was stopped by the 5-hour usage window.

    None for anything else: the weekly window, an unknown reset time or any other
    error stops the session instead of waiting."""
    p = Path(stream_path)
    if not p.exists():
        return None
    events = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
              if l.strip().startswith("{") and '"rate_limit_event"' in l]
    if not events:
        return None
    info = events[-1].get("rate_limit_info") or {}
    # "allowed" and "allowed_warning" both mean the request went through; only a
    # rejection is a usage limit.
    if info.get("status") != "rejected" or info.get("rateLimitType") != "five_hour":
        return None
    resets = info.get("resetsAt")
    if not isinstance(resets, (int, float)):
        return None
    wait = resets - now + 120
    return wait if 0 < wait <= max_wait else None


def discard(d, tries=5):
    """Remove an unfinished attempt's files.

    Windows can refuse to delete a folder for a moment after a child process
    exits. The files are what matters, so a folder that stays is kept empty."""
    d = Path(d)
    if not d.exists():
        return
    for i in range(tries):
        try:
            shutil.rmtree(d)
            return
        except PermissionError:
            time.sleep(2 * (i + 1))
    for f in d.iterdir():
        f.unlink()
    if any(d.iterdir()):
        raise RuntimeError(f"could not clear {d}")


def run_dir(base, cell, case_id, rep):
    return Path(base) / cell / f"{case_id}_r{rep}"


def run_one(claude_exe, case, cell, rep, base, cases_path, data_dir, prompt="v1"):
    """One headless run. Returns the parsed transcript."""
    effort, contract = CELLS[cell]
    d = run_dir(base, cell, case["id"], rep)
    discard(d)                              # an unfinished attempt is discarded, never mixed
    d.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_"))
    try:
        cfg = d / "mcp_config.json"
        cfg.write_text(json.dumps(mcp_config(case["id"], cases_path, d / "tool_calls.jsonl",
                                             data_dir), indent=1), encoding="utf-8")
        argv = command(claude_exe, case, effort, contract, cfg, prompt)
        (d / "command.json").write_text(json.dumps(
            {"argv": argv[1:], "cwd": "<new empty temporary folder>",
             "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            ensure_ascii=False, indent=1), encoding="utf-8")
        with open(d / "stream.jsonl", "wb") as out, open(d / "stderr.txt", "wb") as err:
            subprocess.run(argv, cwd=work, env=clean_env(), stdout=out, stderr=err,
                           stdin=subprocess.DEVNULL, timeout=1800)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return cli.parse_stream((d / "stream.jsonl").read_text(encoding="utf-8").splitlines())


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(claude_exe, cases_path, cells, k, case_ids, prompt="v1"):
    import agent
    from final_answer_schema import FINAL_ANSWER_SCHEMA_SHA256
    version = subprocess.run([claude_exe, "--version"], capture_output=True, text=True,
                             env=clean_env()).stdout.strip()
    status = subprocess.run([claude_exe, "auth", "status"], capture_output=True, text=True,
                            env=clean_env()).stdout
    try:
        st = json.loads(status)
        auth = {k2: st.get(k2) for k2 in ("authMethod", "apiProvider", "subscriptionType")}
    except json.JSONDecodeError:
        auth = {}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=HERE).stdout.strip()
    except OSError:
        commit = ""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "client": "Claude Code, headless (claude -p)", "client_version": version, "auth": auth,
        "model": MODEL, "cells": {c: dict(zip(("effort", "output_contract"), CELLS[c])) for c in cells},
        "k": k, "cases_file": str(Path(cases_path).name), "cases_sha256": _sha256(cases_path),
        "case_ids": case_ids, "tool_in_client": TOOL_IN_CLIENT,
        "prompt_version": prompt,
        "system_prompt_sha256": hashlib.sha256(system_prompt(prompt).encode("utf-8")).hexdigest(),
        "agent_system_prompt_sha256": agent.SYSTEM_PROMPT_SHA256,
        "tools_schema_sha256": agent.TOOLS_SCHEMA_SHA256,
        "final_answer_schema_sha256": FINAL_ANSWER_SCHEMA_SHA256,
        "code_sha256": {p.name: _sha256(p) for p in (Path(__file__), TOOL_SCRIPT, HERE / "agent_eval_cli.py")},
        "git_commit": commit,
        "sampling": "provider default (temperature cannot be set on this model)",
    }


def score(base, cases):
    """Score every finished run of every cell into <cell>/agent_eval_raw.jsonl."""
    from agent import _to_utc
    by_id = {c["id"]: c for c in cases}
    summary = {}
    for cell, (_effort, contract) in CELLS.items():
        cdir = Path(base) / cell
        if not cdir.exists():
            continue
        rows = []
        for d in sorted(p for p in cdir.iterdir() if p.is_dir()):
            if not is_finished(d / "stream.jsonl"):
                continue
            case_id, rep = d.name.rsplit("_r", 1)
            row = cli.row_from_run(by_id[case_id], d / "stream.jsonl", d / "tool_calls.jsonl",
                                   contract, _to_utc)
            row["tool_connected"] = True              # is_finished admits no other run
            row["rep"], row["cell"] = int(rep), cell
            rows.append(row)
        with open(cdir / "agent_eval_raw.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[cell] = {"runs": len(rows), "stage_a_ok": sum(r["stage_a_ok"] for r in rows),
                         "stage_b_ok": sum(r["stage_b_ok"] for r in rows),
                         "errors": sum(bool(r["error"]) for r in rows),
                         "transcript_disagreements": sum(not r["transcript_check"]["agree"] for r in rows)}
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="folder under Exports/agent_eval_cli")
    ap.add_argument("--cases", default=str(ae.CASES_PATH))
    ap.add_argument("--cases-only", default="", help="comma-separated case ids")
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--prompt", choices=PROMPT_VERSIONS, default="v1",
                    help="system prompt version; one version per session folder")
    ap.add_argument("--score", action="store_true", help="score the finished runs and stop")
    a = ap.parse_args(argv)
    # The tool server starts in each run's empty temporary folder, so every path
    # it is given must be absolute.
    a.cases = str(Path(a.cases).resolve())

    cases = [json.loads(l) for l in Path(a.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.cases_only:
        want = a.cases_only.split(",")
        cases = [c for c in cases if c["id"] in want]
    cells = [c for c in a.cells.split(",") if c]
    base = EXPORTS / a.name
    if a.score:
        print(json.dumps(score(base, cases), indent=1))
        return 0

    claude_exe = shutil.which("claude")
    if not claude_exe:
        raise SystemExit("claude was not found on PATH")
    base.mkdir(parents=True, exist_ok=True)
    prov = base / "provenance.json"
    if not prov.exists():
        prov.write_text(json.dumps(provenance(claude_exe, a.cases, cells, a.k,
                                              [c["id"] for c in cases], a.prompt), indent=1),
                        encoding="utf-8")
    else:
        # A folder written before the option existed ran with v1.
        kept = json.loads(prov.read_text(encoding="utf-8")).get("prompt_version", "v1")
        if kept != a.prompt:
            raise SystemExit(f"{base} holds runs with prompt {kept}, not {a.prompt}; "
                             f"use another --name")
    todo = [(case, rep, cell) for case in cases for rep in range(1, a.k + 1) for cell in cells
            if not is_finished(run_dir(base, cell, case["id"], rep) / "stream.jsonl")]
    print(f"{len(todo)} runs to do in {base}", flush=True)
    for i, (case, rep, cell) in enumerate(todo, 1):
        while True:
            parsed = run_one(claude_exe, case, cell, rep, base, a.cases, ae.DATA_DIR, a.prompt)
            res = parsed["result"] or {}
            stamp = datetime.now().strftime("%H:%M:%S")
            print(f"{stamp} [{i}/{len(todo)}] {cell} {case['id']} r{rep}: "
                  f"{res.get('subtype', 'no result')}{' ERROR' if res.get('is_error') else ''}", flush=True)
            if not tool_connected(parsed):
                print("stopping: the tool server did not connect, so the model had no tool; "
                      "see stderr.txt and mcp_config.json", flush=True)
                return 2
            if parsed["result"] and not res.get("is_error"):
                break
            wait = limit_wait(run_dir(base, cell, case["id"], rep) / "stream.jsonl", time.time())
            if wait is None:
                print("stopping: the client ended with an error that is not the 5-hour usage "
                      "limit; see stderr.txt and stream.jsonl", flush=True)
                return 1
            print(f"{stamp} 5-hour usage limit reached; waiting {wait / 60:.0f} min, then "
                  f"repeating this run", flush=True)
            time.sleep(wait)
    return 0


if __name__ == "__main__":
    sys.exit(main())
