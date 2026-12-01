"""Stage C judging through Claude Code in headless mode.

The thesis judged Stage C with the frozen prompt `stage_c_v3_judge_prompt.txt`,
the frozen rubric `stage_c_v3_rubric.md` and the frozen answer schema
`stage_c_v3_judge_schema.json`, one independent call per record, the judge
reading the rubric and its one record file from disk. This script makes the same
judgement with no file access at all: the rubric and the record are placed in
the message, so the judge cannot open any other file (above all the key that
maps records to cells).

The frozen prompt is used verbatim except for the three lines that told the
judge where to read; `judge_prompt` replaces exactly those, and fails if they
are not found exactly once.

Every call is one `claude -p` run in a new empty folder, with no tools, no
settings, skills, memory or stored session, the message on stdin and the frozen
schema as `--json-schema`. After every call the decision is checked: the run
ended without error, no tool other than the structured-output step was used, the
model is the one named, and the output holds exactly one decision for exactly
this record. The session stops at the first failed check; only the 5-hour usage
window is waited out.

Outputs, under the bundle folder:
    judge_cli/<name>/provenance.json
    judge_cli/<name>/<record>/stream.jsonl, stderr.txt, decision.json
    judge_cli/<name>/judge_raw_output.json   {record: {"decisions": [...]}}

    python scripts/validation/stage_c_cli_judge.py --bundle DIR --name pilot \\
        --records R0001,R0002
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_eval_cli as cli                                     # noqa: E402
from agent_eval_cli_run import clean_env, discard, limit_wait     # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "high"
PROMPT_PATH = HERE / "stage_c_v3_judge_prompt.txt"
RUBRIC_PATH = HERE / "stage_c_v3_rubric.md"
SCHEMA_PATH = HERE / "stage_c_v3_judge_schema.json"
SYSTEM_PROMPT = "You are a careful, literal evaluator. Follow the user's instructions exactly."
ALLOWED_TOOL_USES = {"StructuredOutput"}

# The only lines of the frozen prompt that change: where the judge reads from.
_REPLACEMENTS = (
    ("STEP 1, read the rubric IN FULL. It is the whole instrument and the only one:\n"
     "  {RUBRIC_PATH}\n",
     "STEP 1, read the rubric IN FULL. It is the whole instrument and the only one. It is\n"
     "given below, between <<<RUBRIC and RUBRIC>>>.\n"),
    ("STEP 2, read each of these record files and judge the single answer in each:\n"
     "{ITEM_LIST}\n",
     "STEP 2, read the record and judge the single answer in it. It is given below,\n"
     "between <<<RECORD and RECORD>>>.\n"),
    ("Read with bash; the paths contain spaces, so quote them.\n\n", ""),
)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def judge_prompt(frozen, rubric, record_id, record):
    """The frozen prompt with the three reading lines replaced, then the rubric
    and the record. Line endings are normalised to LF before matching."""
    text = frozen.replace("\r\n", "\n")
    for old, new in _REPLACEMENTS:
        if text.count(old) != 1:
            raise ValueError(f"frozen prompt line not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    return (f"{text.rstrip()}\n\n<<<RUBRIC\n{rubric.replace(chr(13), '').rstrip()}\nRUBRIC>>>\n\n"
            f"<<<RECORD {record_id}\n{record.replace(chr(13), '').rstrip()}\nRECORD>>>\n")


def command(claude_exe, schema):
    return [claude_exe, "-p",
            "--model", MODEL, "--effort", EFFORT,
            "--system-prompt", SYSTEM_PROMPT,
            "--tools", "", "--strict-mcp-config",
            "--setting-sources", "", "--disable-slash-commands", "--no-chrome",
            "--no-session-persistence",
            "--json-schema", json.dumps(schema, ensure_ascii=False),
            "--output-format", "stream-json", "--verbose"]


def check(parsed, record_id):
    """Problems with one judge call; an empty list means the decision is usable."""
    problems = []
    res = parsed.get("result")
    if res is None:
        return ["no result record"]
    if res.get("is_error"):
        problems.append(f"client error: {res.get('subtype')}")
    init = parsed.get("init") or {}
    offered = set(init.get("tools") or []) - ALLOWED_TOOL_USES
    if offered:
        problems.append(f"tools were available: {sorted(offered)}")
    used = {u["name"] for u in parsed.get("tool_uses") or []} - ALLOWED_TOOL_USES
    if used:
        problems.append(f"tools were used: {sorted(used)}")
    models = set(parsed.get("models") or [])
    if models != {MODEL}:
        problems.append(f"models reported: {sorted(models)}")
    out = parsed.get("structured")
    decisions = out.get("decisions") if isinstance(out, dict) else None
    if not isinstance(decisions, list) or len(decisions) != 1:
        problems.append("the output does not hold exactly one decision")
    elif decisions[0].get("record_id") != record_id:
        problems.append(f"decision for {decisions[0].get('record_id')!r}, not {record_id!r}")
    return problems


def judge_one(claude_exe, schema, prompt, d):
    discard(d)
    d.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_"))
    try:
        with open(d / "stream.jsonl", "wb") as out, open(d / "stderr.txt", "wb") as err:
            subprocess.run(command(claude_exe, schema), cwd=work, env=clean_env(),
                           input=prompt.encode("utf-8"), stdout=out, stderr=err, timeout=1800)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return cli.parse_stream((d / "stream.jsonl").read_text(encoding="utf-8").splitlines())


def is_done(d, record_id):
    p = Path(d) / "stream.jsonl"
    if not (Path(d) / "decision.json").exists() or not p.exists():
        return False
    return not check(cli.parse_stream(p.read_text(encoding="utf-8").splitlines()), record_id)


def assemble(out_dir, record_ids):
    """The judge output in the one-call-per-record shape the thesis validator reads."""
    raw = {}
    for rid in record_ids:
        f = Path(out_dir) / rid / "decision.json"
        if f.exists():
            raw[rid] = json.loads(f.read_text(encoding="utf-8"))
    (Path(out_dir) / "judge_raw_output.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--records", default="", help="comma-separated record ids; empty = all")
    a = ap.parse_args(argv)
    bundle = Path(a.bundle).resolve()
    out_dir = bundle / "judge_cli" / a.name
    records_dir = bundle / "records"

    all_ids = sorted(p.stem for p in records_dir.glob("R*.txt"))
    ids = [r for r in a.records.split(",") if r] or all_ids
    unknown = sorted(set(ids) - set(all_ids))
    if unknown:
        raise SystemExit(f"unknown records: {unknown[:5]}")

    frozen = PROMPT_PATH.read_text(encoding="utf-8")
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    claude_exe = shutil.which("claude")
    if not claude_exe:
        raise SystemExit("claude was not found on PATH")

    out_dir.mkdir(parents=True, exist_ok=True)
    prov = out_dir / "provenance.json"
    if not prov.exists():
        version = subprocess.run([claude_exe, "--version"], capture_output=True, text=True,
                                 env=clean_env()).stdout.strip()
        prov.write_text(json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "client": "Claude Code, headless (claude -p)", "client_version": version,
            "model": MODEL, "effort": EFFORT, "system_prompt": SYSTEM_PROMPT,
            "frozen_prompt_sha256": _sha(frozen), "rubric_sha256": _sha(rubric),
            "schema_sha256": hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest(),
            "prompt_change": "the three lines telling the judge where to read are replaced; "
                             "rubric and record follow in the message; no tools",
            "records": ids, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    todo = [r for r in ids if not is_done(out_dir / r, r)]
    print(f"{len(todo)} records to judge in {out_dir}", flush=True)
    for i, rid in enumerate(todo, 1):
        record = (records_dir / f"{rid}.txt").read_text(encoding="utf-8")
        prompt = judge_prompt(frozen, rubric, rid, record)
        while True:
            parsed = judge_one(claude_exe, schema, prompt, out_dir / rid)
            problems = check(parsed, rid)
            stamp = datetime.now().strftime("%H:%M:%S")
            print(f"{stamp} [{i}/{len(todo)}] {rid}: {'ok' if not problems else problems}", flush=True)
            if not problems:
                (out_dir / rid / "decision.json").write_text(
                    json.dumps(parsed["structured"], ensure_ascii=False, indent=1),
                    encoding="utf-8", newline="\n")
                break
            wait = limit_wait(out_dir / rid / "stream.jsonl", time.time())
            if wait is None:
                print("stopping: the check failed; see the record folder", flush=True)
                assemble(out_dir, ids)
                return 1
            print(f"{stamp} 5-hour usage limit reached; waiting {wait / 60:.0f} min", flush=True)
            time.sleep(wait)
    raw = assemble(out_dir, ids)
    print(f"{len(raw)} decisions in {out_dir / 'judge_raw_output.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
