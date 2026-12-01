"""Tests for the headless Stage C judge script. No test starts the client."""

import json

import pytest

from scripts.validation import stage_c_cli_judge as j
from scripts.validation import stage_c_v3_validate_judge_output as validator

FROZEN = j.PROMPT_PATH.read_text(encoding="utf-8")
RUBRIC = j.RUBRIC_PATH.read_text(encoding="utf-8")
SCHEMA = json.loads(j.SCHEMA_PATH.read_text(encoding="utf-8"))


def test_prompt_keeps_the_frozen_text_except_the_reading_lines():
    p = j.judge_prompt(FROZEN, RUBRIC, "R0007", "RECORD BODY")
    frozen = FROZEN.replace("\r\n", "\n")
    for old, new in j._REPLACEMENTS:
        assert old not in p
        if new:
            assert new in p
    kept = frozen
    for old, _new in j._REPLACEMENTS:
        kept = kept.replace(old, "")
    for line in kept.splitlines():
        assert line in p, line
    assert "{RUBRIC_PATH}" not in p and "{ITEM_LIST}" not in p and "bash" not in p
    assert p.count("<<<RUBRIC\n") == 1 and RUBRIC.replace("\r", "").rstrip() in p
    assert p.endswith("<<<RECORD R0007\nRECORD BODY\nRECORD>>>\n")


def test_prompt_refuses_a_changed_frozen_prompt():
    with pytest.raises(ValueError):
        j.judge_prompt(FROZEN.replace("STEP 1", "STEP ONE"), RUBRIC, "R1", "x")


def test_command_has_no_tools_and_the_frozen_schema():
    argv = j.command("claude", SCHEMA)
    flag = lambda n: argv[argv.index(n) + 1]                       # noqa: E731
    assert flag("--model") == "claude-opus-5-5" and flag("--effort") == "high"
    assert flag("--tools") == "" and flag("--setting-sources") == ""
    assert "--mcp-config" not in argv and "--strict-mcp-config" in argv
    assert json.loads(flag("--json-schema")) == SCHEMA
    assert "--no-session-persistence" in argv


def _parsed(decisions=None, tools=(), uses=(), models=("claude-opus-5-5",), error=False):
    return {"init": {"tools": list(tools)}, "models": list(models),
            "tool_uses": [{"name": u} for u in uses],
            "result": {"subtype": "success", "is_error": error},
            "structured": None if decisions is None else {"decisions": decisions}}


def test_check():
    good = [{"record_id": "R0001"}]
    assert j.check(_parsed(good, uses=["StructuredOutput"]), "R0001") == []
    # --json-schema is served by Claude Code's own StructuredOutput step, listed as a tool
    assert j.check(_parsed(good, tools=["StructuredOutput"], uses=["StructuredOutput"]), "R0001") == []
    assert j.check(_parsed(good), "R0002")
    assert j.check(_parsed(good + good), "R0001")
    assert j.check(_parsed(None), "R0001")
    assert j.check(_parsed(good, tools=["Bash"]), "R0001")
    assert j.check(_parsed(good, uses=["Read"]), "R0001")
    assert j.check(_parsed(good, models=("claude-opus-5",)), "R0001")
    assert j.check(_parsed(good, error=True), "R0001")
    assert j.check({"result": None}, "R0001") == ["no result record"]


def test_assembled_output_is_read_by_the_thesis_validator(tmp_path):
    for rid in ("R0001", "R0002"):
        (tmp_path / rid).mkdir()
        (tmp_path / rid / "decision.json").write_text(
            json.dumps({"decisions": [{"record_id": rid, "judgeable": True}]}), encoding="utf-8")
    raw = j.assemble(tmp_path, ["R0001", "R0002", "R0003"])
    assert set(raw) == {"R0001", "R0002"}
    got = validator.collect(json.loads((tmp_path / "judge_raw_output.json").read_text(encoding="utf-8")))
    assert set(got) == {"R0001", "R0002"} and all(len(v) == 1 for v in got.values())
