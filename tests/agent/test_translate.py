"""Display-only translation step of the web UI (docker/translate.py).

The HTTP call to the translation service is replaced by a fake, so these tests
need no key and no network. They check the contract around the call, not the
quality of a translation."""
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
import translate  # noqa: E402


@pytest.fixture
def fake_service(monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req)
        payload = {"data": {"translations": [{"translatedText": "TRANSLATED"}]}}
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(translate.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(translate.llm_config, "_load_dotenv", lambda: None)
    monkeypatch.setenv(translate.KEY_ENV, "k")
    return calls


def test_greek_reply_to_english(fake_service):
    assert translate.translate("Τρέξε το σενάριο.", "en") == "TRANSLATED"
    req = fake_service[0]
    body = json.loads(req.data.decode("utf-8"))
    assert body == {"q": "Τρέξε το σενάριο.", "source": "el", "target": "en", "format": "text"}
    assert req.full_url == translate.ENDPOINT          # key is not in the URL
    assert req.get_header("X-goog-api-key") == "k"


def test_english_request_to_greek(fake_service):
    translate.translate("Run the scenario.", "el")
    body = json.loads(fake_service[0].data.decode("utf-8"))
    assert (body["source"], body["target"]) == ("en", "el")


def test_empty_text_makes_no_call(fake_service):
    assert translate.translate("   ", "en") == "   "
    assert fake_service == []


def test_rejects_unknown_target_and_long_text(fake_service):
    with pytest.raises(ValueError):
        translate.translate("x", "fr")
    with pytest.raises(ValueError):
        translate.translate("x" * (translate.MAX_CHARS + 1), "en")
    assert fake_service == []


def test_missing_key_is_a_clear_error(fake_service, monkeypatch):
    monkeypatch.delenv(translate.KEY_ENV)
    with pytest.raises(RuntimeError, match=translate.KEY_ENV):
        translate.translate("x", "en")
    assert fake_service == []


def test_no_language_model_is_involved():
    """The step must stay outside the agent and must not call an LLM."""
    src = Path(translate.__file__).read_text(encoding="utf-8")
    assert "litellm" not in src and "import agent" not in src and "from agent" not in src
