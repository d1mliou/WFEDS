"""Tests for the run script of the Claude Code route. No test starts the client."""

import json

from scripts.validation import agent_eval_cli as cli
from scripts.validation import agent_eval_cli_run as run


def _case():
    return {"id": "A01", "category": "x", "user_text": "Τρέξε", "pins": [[38.8, 23.2]], "gold": {}}


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def test_command_gives_only_the_agents_prompt_and_tool(tmp_path):
    import agent
    argv = run.command("claude", _case(), "low", "free", tmp_path / "m.json")
    assert argv[:3] == ["claude", "-p", cli.user_message(_case())]
    assert _flag(argv, "--model") == run.MODEL and _flag(argv, "--effort") == "low"
    assert _flag(argv, "--system-prompt") == agent.SYSTEM_PROMPT
    assert _flag(argv, "--tools") == "" and _flag(argv, "--setting-sources") == ""
    assert _flag(argv, "--allowedTools") == "mcp__wfeds__run_fire_scenario"
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert "--json-schema" not in argv


def test_structured_adds_the_frozen_schema(tmp_path):
    from final_answer_schema import FINAL_ANSWER_SCHEMA
    argv = run.command("claude", _case(), "high", "structured", tmp_path / "m.json")
    assert _flag(argv, "--effort") == "high"
    assert json.loads(_flag(argv, "--json-schema")) == FINAL_ANSWER_SCHEMA


def test_v1_is_the_agents_prompt_and_v2_the_file(tmp_path):
    import agent
    assert run.system_prompt("v1") == agent.SYSTEM_PROMPT
    v2 = run.system_prompt("v2")
    assert v2 != agent.SYSTEM_PROMPT and v2.startswith("Είσαι ο WFEDS")
    assert "\r" not in v2 and not v2.endswith("\n")
    argv = run.command("claude", _case(), "low", "free", tmp_path / "m.json", "v2")
    assert _flag(argv, "--system-prompt") == v2


def test_v2_keeps_the_tool_rules_and_drops_the_merge_distance():
    v2 = run.system_prompt("v2")
    for kept in ("n_fronts_detected", "start_time", "12 km", "6 ώρες", "north_evia_2021",
                 "INPUT ERROR", "weather_source", "field_meanings", "final_front_class4_pct"):
        assert kept in v2, kept
    assert "375" not in v2


def test_unknown_prompt_version_is_refused():
    import pytest
    with pytest.raises(ValueError):
        run.system_prompt("v3")


def test_clean_env_drops_claude_and_anthropic_variables():
    env = run.clean_env({"PATH": "p", "ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "u",
                         "CLAUDE_EFFORT": "max", "CLAUDECODE": "1", "claude_x": "y", "HOME": "h"})
    assert env == {"PATH": "p", "HOME": "h"}


def test_mcp_config_points_at_the_tool_script(tmp_path):
    cfg = run.mcp_config("A01", "cases.jsonl", tmp_path / "log.jsonl", tmp_path)
    s = cfg["mcpServers"]["wfeds"]
    assert s["args"][0].endswith("agent_eval_cli_tool.py")
    assert s["args"][1:] == ["--case-id", "A01", "--cases", "cases.jsonl", "--log", str(tmp_path / "log.jsonl")]
    assert s["env"]["WFEDS_DATA_DIR"] == str(tmp_path)


_INIT_OK = {"type": "system", "subtype": "init", "tools": [run.TOOL_IN_CLIENT],
            "mcp_servers": [{"name": "wfeds", "status": "connected"}]}
_INIT_FAILED = {"type": "system", "subtype": "init", "tools": [],
                "mcp_servers": [{"name": "wfeds", "status": "failed"}]}
_RESULT = {"type": "result", "subtype": "success", "result": "x"}


def _write(p, *events):
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return p


def test_is_finished(tmp_path):
    p = tmp_path / "stream.jsonl"
    assert not run.is_finished(p)
    assert not run.is_finished(_write(p, _INIT_OK))
    assert run.is_finished(_write(p, _INIT_OK, _RESULT))
    assert not run.is_finished(_write(p, _INIT_OK, {**_RESULT, "is_error": True}))


def test_a_run_without_the_tool_is_never_finished(tmp_path):
    p = _write(tmp_path / "stream.jsonl", _INIT_FAILED, _RESULT)
    assert not run.tool_connected(cli.parse_stream(p.read_text(encoding="utf-8").splitlines()))
    assert not run.is_finished(p)


def test_discard_keeps_a_locked_folder_but_empties_it(tmp_path, monkeypatch):
    d = tmp_path / "run"
    d.mkdir()
    (d / "stream.jsonl").write_text("x", encoding="utf-8")

    def locked(_path):
        raise PermissionError("locked")
    monkeypatch.setattr(run.shutil, "rmtree", locked)
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    run.discard(d)
    assert d.exists() and not any(d.iterdir())
    run.discard(tmp_path / "missing")


def _limited(tmp_path, kind, status, resets):
    p = tmp_path / "stream.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in [
        {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "rateLimitType": "five_hour",
                                                         "resetsAt": resets}},
        {"type": "rate_limit_event", "rate_limit_info": {"status": status, "rateLimitType": kind,
                                                         "resetsAt": resets}},
        {"type": "result", "subtype": "success", "is_error": True}]) + "\n", encoding="utf-8")
    return p


def test_limit_wait_only_for_the_five_hour_window(tmp_path):
    now = 1_000_000
    assert run.limit_wait(_limited(tmp_path, "five_hour", "rejected", now + 600), now) == 720
    assert run.limit_wait(_limited(tmp_path, "seven_day", "rejected", now + 600), now) is None
    assert run.limit_wait(_limited(tmp_path, "five_hour", "allowed", now + 600), now) is None
    assert run.limit_wait(_limited(tmp_path, "five_hour", "allowed_warning", now + 600), now) is None
    assert run.limit_wait(_limited(tmp_path, "five_hour", "rejected", now + 10 * 3600), now) is None
    assert run.limit_wait(tmp_path / "missing.jsonl", now) is None
