"""Display-only translation step of the web UI (docker/translate.py).

The LLM call is replaced by a fake, so these tests need no key and no network.
They check the contract around the call, not the quality of a translation."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
import translate  # noqa: E402


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    def completion(**kw):
        calls.append(kw)
        msg = types.SimpleNamespace(content="  TRANSLATED  ")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    monkeypatch.setattr(translate.llm_config, "get_model", lambda preset=None: ("fake/model", "k"))
    monkeypatch.setattr(translate.llm_config, "get_params", lambda preset=None: {"temperature": 0.0})
    return calls


def test_translates_and_names_target_language(fake_llm):
    assert translate.translate("Τρέξε το σενάριο.", "en") == "TRANSLATED"
    kw = fake_llm[0]
    assert kw["model"] == "fake/model" and kw["temperature"] == 0.0
    assert "English" in kw["messages"][0]["content"]
    assert kw["messages"][1] == {"role": "user", "content": "Τρέξε το σενάριο."}


def test_target_greek(fake_llm):
    translate.translate("Run the scenario.", "el")
    assert "Greek" in fake_llm[0]["messages"][0]["content"]


def test_empty_text_makes_no_call(fake_llm):
    assert translate.translate("   ", "en") == "   "
    assert fake_llm == []


def test_rejects_unknown_target_and_long_text(fake_llm):
    with pytest.raises(ValueError):
        translate.translate("x", "fr")
    with pytest.raises(ValueError):
        translate.translate("x" * (translate.MAX_CHARS + 1), "en")
    assert fake_llm == []


def test_agent_module_is_not_involved():
    """The step must stay outside the agent: it imports only llm_config."""
    src = Path(translate.__file__).read_text(encoding="utf-8")
    assert "import agent" not in src and "from agent" not in src
