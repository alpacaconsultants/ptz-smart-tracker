"""The only file that talks to OpenAI (AI-COMMANDS-PLAN.md): a sentence -> one command, a recording -> text.

The key: OPENAI_API_KEY from the environment, else from a .env file found upward from here
(python-dotenv). It is never logged, printed or put in /state. Only the sentence (or the recording)
is sent, never the picture.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

# the models: the current small, fast ones (each overridable)
COMMAND_MODEL = os.environ.get("SMART_TRACKER_COMMAND_MODEL", "gpt-5.4-mini")
SPEECH_MODEL = os.environ.get("SMART_TRACKER_SPEECH_MODEL", "gpt-4o-mini-transcribe")
TIMEOUT_S = 6.0  # each call; one retry by the package on a dropped connection

INSTRUCTIONS = ("You control a motorised camera head for a camera operator. Turn the operator's sentence into "
                "exactly one of these commands by calling its function. Call not_a_command if none fits.")

# the sentences a person sees when it fails (AI-COMMANDS-PLAN.md "New sentences")
NO_KEY = "Add an OpenAI API key to type or speak commands."
NO_KEY_HOW = ("Put OPENAI_API_KEY=your key in a file called .env in the Smart Tracker folder, then start Smart "
              "Tracker again.")
CANT_REACH = "Couldn't reach OpenAI. Check the internet connection."
KEY_REFUSED = "OpenAI didn't accept the API key."


class AIError(Exception):
    """A call failed: str(e) is the one sentence a person sees."""


@lru_cache(maxsize=1)
def key() -> str | None:
    """The key, read once per run (the tooltip says: start Smart Tracker again)."""
    k = os.environ.get("OPENAI_API_KEY")
    if k:
        return k
    from dotenv import dotenv_values, find_dotenv
    path = find_dotenv()  # upward from this file's folder
    return (dotenv_values(path).get("OPENAI_API_KEY") or None) if path else None


def has_key() -> bool:
    return bool(key())


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI
    k = key()
    if not k:
        raise AIError(NO_KEY)
    return OpenAI(api_key=k, timeout=TIMEOUT_S, max_retries=1)


def _call(fn):
    import openai
    try:
        return fn(_client())
    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
        raise AIError(KEY_REFUSED) from e
    except openai.APIError as e:  # no connection, timeout, the service failing or refusing the request
        raise AIError(CANT_REACH) from e


def choose(text: str, tools: list[dict]) -> tuple[str, dict]:
    """The sentence -> (function name, its arguments), with strict function tools and one call required."""
    def go(c):
        return c.responses.create(model=COMMAND_MODEL, instructions=INSTRUCTIONS, input=text, tools=tools,
                                  tool_choice="required", parallel_tool_calls=False,
                                  reasoning={"effort": "none"}, store=False)
    r = _call(go)
    for item in r.output:
        if item.type == "function_call":
            try:
                return item.name, json.loads(item.arguments or "{}")
            except ValueError as e:
                raise AIError(CANT_REACH) from e
    raise AIError(CANT_REACH)


def transcribe(audio: bytes, content_type: str) -> str:
    """The browser's recording (webm / mp4 / ogg as it is) -> the words heard ("" when nothing)."""
    ext = "mp4" if "mp4" in content_type else "ogg" if "ogg" in content_type else "webm"
    ctype = content_type.split(";")[0].strip() or f"audio/{ext}"
    r = _call(lambda c: c.audio.transcriptions.create(model=SPEECH_MODEL, file=(f"clip.{ext}", audio, ctype),
                                                       language="en"))
    return " ".join((r.text or "").split())
