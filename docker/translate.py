"""Display-only translation for the web UI's English mode.

The agent (scripts/agent/agent.py) is NOT touched: its instructions, its tool
and the Greek it was evaluated in stay exactly as they are. This module is a
separate, optional step around it, used only when the browser is switched to
English:

    English request  -> Greek   (before the request reaches the agent)
    Greek reply      -> English (after the agent has answered)

The translation is done by the Google Cloud Translation API (Basic, v2), a
dedicated machine-translation service, and NOT by a language model with a
prompt: no instruction of ours can shape the output. The key is read from
GOOGLE_TRANSLATE_API_KEY (environment or the repo's .env, never committed).
Without a key the step is simply unavailable and the page shows the Greek
text. A translated reply is a rendering aid: the Greek text remains the
system's actual output and is what the run's files record.
"""

import json
import os
import urllib.request

import llm_config

ENDPOINT = "https://translation.googleapis.com/language/translate/v2"
KEY_ENV = "GOOGLE_TRANSLATE_API_KEY"
LANGS = ("en", "el")
MAX_CHARS = 20000
TIMEOUT_S = 20


def translate(text, target):
    """Translate `text` into `target` ("en" or "el"). Returns the translation."""
    if target not in LANGS:
        raise ValueError(f"Unknown target language '{target}'.")
    if not text or not text.strip():
        return text
    if len(text) > MAX_CHARS:
        raise ValueError("Text too long to translate.")
    llm_config._load_dotenv()               # same .env loader as the agent's keys
    key = os.environ.get(KEY_ENV)
    if not key:
        raise RuntimeError(f"Missing API key: set {KEY_ENV} in the environment or in .env.")
    source = "el" if target == "en" else "en"
    body = json.dumps({"q": text, "source": source, "target": target,
                       "format": "text"}).encode("utf-8")
    # The key travels in a header, not in the URL, so it never lands in logs.
    req = urllib.request.Request(
        ENDPOINT, data=body, method="POST",
        headers={"Content-Type": "application/json; charset=utf-8",
                 "X-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"]["translations"][0]["translatedText"]
