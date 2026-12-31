"""Claude, ChatGPT and Gemini. They plan, act and check like a local model; only the request itself is different."""

from __future__ import annotations

import contextlib
import functools
import io
import itertools
import json
import math
import queue
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any

from PIL import Image

from hai.agent.loop import AgentTurnResult, ModelFormatError, ProviderError
from hai.agent.providers.openai_compat import (
    OpenAICompatibleProvider,
    _extract_json_object,
    _http_json,
    _in_background,
    _reply_text,
    _RequestDeadlineState,
    connect_early,
    list_openai_compatible_models,
)
from hai.driver.base import ScreenFrame, escape_control_chars

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
DEFAULT_CHATGPT_MODEL = "gpt-6.2-sol"
CLAUDE_URL = "https://api.anthropic.com"
CHATGPT_URL = "https://api.openai.com/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# Google points these names at its newest models. The first is the one it makes for speed.
GEMINI_MODELS = ("gemini-flash-lite-latest", "gemini-flash-latest")
# Google's list of models does not say which ones it retires, but this page has a table of them.
GEMINI_RETIRED_URL = "https://aistudio.google.com/docs/deprecations.md"
# How long the Gemini model that the user chose may take, by how much it thinks. A quick one is asked at the same time,
# and its answer counts after that. Without a choice, two quick ones are asked, and one more if they take that long.
PATIENCE_SEC = {"minimal": 3.0, "low": 10.0, "medium": 20.0, "high": 40.0, "xhigh": 90.0}
# How long a model that was busy or slow is asked last: this long at first, and twice as long each time it happens again.
REST_SEC, MAX_REST_SEC, HOUR, DAY = 60.0, 1800.0, 3600.0, 86_400.0
ALL_BUSY_SEC = 1.0  # The pause after every model was busy.
MAX_TOKENS = 16_000  # Includes what the model thinks.
CLAUDE_MAX_EDGE, CLAUDE_MAX_IMAGE_TOKENS = 2576, 4784  # Claude makes larger pictures smaller.
# These can hand a request that a safety check declined by mistake to another Claude model.
CLAUDE_WITH_FALLBACK = (
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5",
    "claude-sonnet-5-6", "claude-sonnet-5-5",
)  # fmt: skip
_CHATGPT_MODEL = re.compile(r"gpt-(?:[6-9]|\d{2,})(?:\.\d+)?-(?!image|audio|realtime|search|codex|transcribe|tts)[a-z]+")
_UNIT_COORDINATES = "Coordinates: (0,0) is the top-left of the screen, (1000,1000) the bottom-right."
_LIMITS = ("minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength", "pattern")


def portable_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The same schema in the subset that both services accept.

    It has no limits, so it stays the same from step to step: a new schema has to be prepared by the service first.
    Optional properties are required but can be null.
    """
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _LIMITS:
            continue
        if key == "const":
            result.update(type="string", enum=[value])
        elif key == "enum":
            result.update(type="string", enum=list(value))
        elif key == "anyOf":
            result["anyOf"] = [portable_schema(option) for option in value]
        elif key == "items":
            result["items"] = portable_schema(value)
        elif key == "properties":
            required = schema.get("required", ())
            result["properties"] = {
                name: portable_schema(part) if name in required else {"anyOf": [portable_schema(part), {"type": "null"}]}
                for name, part in value.items()
            }
        else:
            result[key] = value
    if "properties" in schema:
        result.update(required=list(schema["properties"]), additionalProperties=False)
    return result


def without_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_nulls(part) for key, part in value.items() if part is not None}
    return [without_nulls(part) for part in value] if isinstance(value, list) else value


def seen_size(width: int, height: int, max_edge: int = CLAUDE_MAX_EDGE, max_tokens: int = CLAUDE_MAX_IMAGE_TOKENS) -> tuple[int, int]:
    """The size at which Claude sees a picture; its positions are in these pixels."""

    def _fits(w: int, h: int) -> bool:
        columns, rows = math.ceil(w / 28), math.ceil(h / 28)
        return max(columns, rows) * 28 <= max_edge and columns * rows <= max_tokens

    if _fits(width, height):
        return width, height
    if height > width:
        h, w = seen_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    low, high = 1, width
    while low + 1 < high:
        middle = (low + high) // 2
        if _fits(middle, max(round(middle / aspect), 1)):
            low = middle
        else:
            high = middle
    return low, max(round(low / aspect), 1)


def _strict(form: Mapping[str, Any]) -> dict[str, Any]:
    spec = form["json_schema"]
    return {**form, "json_schema": {**spec, "strict": True, "schema": portable_schema(spec["schema"])}}


def _in_words(request: Mapping[str, Any]) -> dict[str, Any]:
    """The same request, with the form of the reply in the instructions, for a model that refuses it as a setting."""
    schema = json.dumps(request["response_format"]["json_schema"]["schema"], separators=(",", ":"))
    system, *others = request["messages"]
    content = f"{system['content']}\n\nReply with nothing but one JSON object that fits this JSON schema:\n{schema}"
    rest = {name: part for name, part in request.items() if name != "response_format"}
    return {**rest, "messages": [{**system, "content": content}, *others]}


def _refusal(exc: ProviderError) -> tuple[int, str]:
    """The number and the text of an error that the service sent; 0 if it sent none."""
    match = re.search(r"HTTP (\d{3}): (.*)", str(exc), re.S)
    return (int(match[1]), match[2]) if match else (0, "")


def _about_the_key(body: str) -> bool:
    return bool(re.search(r"api.?key", body, re.I))  # Google answers 400 to a wrong key.


def _said(body: str) -> str:
    message = re.search(r'"message":\s*"((?:[^"\\]|\\.)*)', body)
    return message[1] if message else body


class CloudProvider(OpenAICompatibleProvider):
    """What the services have in common: a key, a default model and an effort."""

    service = ""
    default_model = ""
    in_pixels = True  # Whether the model gives positions in pixels of the screenshot, and not from 0 to 1000.
    connections = 1  # How many requests run at the same time.

    def __init__(self, *, model: str | None = None, effort: str = "low", api_key: str | None = None, base_url: str, **options: Any) -> None:
        # "" and not None: a key that is missing must never be replaced by the one for a local server.
        super().__init__(base_url=base_url, model=model or self.default_model, api_key=api_key or "", **options)
        self.effort = effort  # These always think, so it applies to every request instead of `thinking`.
        self._seen: tuple[int, int] = (1000, 1000)

    def _seen_size(self, width: int, height: int) -> tuple[int, int]:
        return width, height

    def _build_messages(self, *, latest_frame: ScreenFrame, **parts: Any) -> list[dict[str, Any]]:
        if not self.in_pixels:
            return super()._build_messages(latest_frame=latest_frame, **parts)
        with Image.open(io.BytesIO(latest_frame.image_bytes)) as image:
            self._seen = self._seen_size(*image.size)
        width, height = self._seen
        messages = super()._build_messages(latest_frame=latest_frame, **parts)
        pixels = f"Coordinates are pixels of the screenshot, which is {width} wide and {height} high. (0,0) is its top-left."
        messages[0]["content"] = messages[0]["content"].replace(_UNIT_COORDINATES, pixels)
        return messages

    def _parse_response(self, resp: Mapping[str, Any]) -> AgentTurnResult:
        if not self.in_pixels:
            return super()._parse_response(resp)
        reply = _extract_json_object(_reply_text(resp))
        actions = reply.get("actions")
        for action in actions if isinstance(actions, list) else ():
            for name in ("x", "y", "end_x", "end_y"):
                value = action.get(name) if isinstance(action, dict) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    size = self._seen[name.endswith("y")]
                    if not 0 <= value <= size:
                        raise ModelFormatError(f"{name} is outside the screenshot, which has {size} pixels there")
                    action[name] = value / size * 1000
        return super()._parse_response({"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}]})

    def _problem(self, status: int, message: str) -> ProviderError:
        """What the user can do about an error. Never what the service says about the key, which may repeat it."""
        message = escape_control_chars(message)[:300]
        if status in (401, 403):
            return ProviderError(f"{self.service} did not accept your key. Check it in the settings.")
        if re.search(r"credit|billing|quota", message, re.I):
            return ProviderError(f"Your {self.service} account has no credit left. Add some on its billing page.")
        if status == 404:
            return ProviderError(f"{self.service} has no model {self.model!r}, or your account cannot use it.")
        if status == 429:
            return ProviderError(f"{self.service} gets too many requests from your account. Wait a minute and try again.")
        if status >= 500:
            return ProviderError(f"{self.service} has a problem right now. Try again in a moment.")
        return ProviderError(f"{self.service} refused the request: {message}")

    def get_ready(self) -> None:
        """Connect before the first request is known, which saves the time for that."""
        if self.keep_open and self.api_key:
            connect_early(self.base_url, self.connections)

    def _need_key(self) -> None:
        if not self.api_key:
            raise ProviderError(f"Enter your {self.service} key in the settings.")

    def _read(self, reply: Mapping[str, Any]) -> dict[str, Any]:
        """The text of a reply in OpenAI's format."""
        first = (reply.get("choices") or [{}])[0]
        message = first.get("message") or {}
        finish = str(first.get("finish_reason") or "")
        if message.get("refusal") or finish.startswith("content_filter"):
            raise ProviderError(f"{self.service} declined this request.")
        return self._as_chat_reply(str(message.get("content") or ""), finish == "length")

    @staticmethod
    def _as_chat_reply(text: str, cut_off: bool) -> dict[str, Any]:
        if not cut_off:
            with contextlib.suppress(ModelFormatError):  # The caller rejects it.
                text = json.dumps(without_nulls(_extract_json_object(text)))
        return {"choices": [{"message": {"content": text}, "finish_reason": "length" if cut_off else "stop"}]}


class ChatGPTProvider(CloudProvider):
    service = "ChatGPT"
    default_model = DEFAULT_CHATGPT_MODEL
    keep_open = asks_ahead = joins_questions = True
    connections = 2

    def __init__(self, *, base_url: str = CHATGPT_URL, **options: Any) -> None:
        super().__init__(base_url=base_url, **options)

    def _payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        messages = []
        for message in payload["messages"]:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {**part, "image_url": {**part["image_url"], "detail": "original"}} if part["type"] == "image_url" else part
                    for part in content
                ]
            messages.append({**message, "content": content})
        request = {
            "model": payload["model"], "messages": messages, "reasoning_effort": self.effort,
            "max_completion_tokens": MAX_TOKENS, "store": False,
        }  # fmt: skip
        if form := payload.get("response_format"):
            request["response_format"] = _strict(form)
        return request

    def _post_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._need_key()
        request = self._payload(payload)
        for attempt in range(3):
            try:
                resp = super()._post_chat(request)
                break
            except ProviderError as exc:
                status, body = _refusal(exc)
                if not status or self._cancelled:
                    raise
                if attempt == 2 or "insufficient_quota" in body or (status != 429 and status < 500):
                    raise self._problem(status, "quota" if "insufficient_quota" in body else _said(body)) from None
                time.sleep(1.0 + attempt)
        return self._read(resp)


# "Quota exceeded for metric: …free_tier_requests, limit: 0": the account has to pay for this model.
_NOT_FREE = re.compile(r"\blimit: 0\b")


def _why_not(status: int, body: str) -> tuple[str, float]:
    """Why a Gemini model did not answer, and how long at least it is no use to ask it again."""
    if status == 404:
        return "is not available to your account", DAY
    if status != 429:
        return f"is overloaded (error {status})" if status else "cannot be reached", 0.0
    if _NOT_FREE.search(body):
        return "is not free, and your Google account has no billing", DAY
    if "PerDay" in body:
        return "has reached its limit for today", HOUR
    wait = re.search(r'"retryDelay":\s*"([\d.]+)s"', body)
    return "gets too many requests", float(wait[1]) if wait else 0.0


class GeminiProvider(CloudProvider):
    """Gemini, without the long waits: how soon a model answers changes from minute to minute, so several take turns."""

    service = "Gemini"
    default_model = GEMINI_MODELS[0]
    in_pixels = False
    keep_open = asks_ahead = joins_questions = True
    connections = 4
    # Learned from Google's answers, and true for all tasks.
    _lites = ("", GEMINI_MODELS[1])  # The model that GEMINI_MODELS[0] stands for, and the one to ask if that is slow.
    _listed_at = -math.inf
    _rests: dict[str, tuple[float, float, str]] = {}  # Until when a model is asked last, how long that is, and why.
    _refused: set[tuple[str, str]] = set()  # An effort or a schema that a model does not accept.

    def __init__(self, *, base_url: str = GEMINI_URL, effort: str = "minimal", **options: Any) -> None:
        super().__init__(base_url=base_url, effort=effort, **options)
        self._running: list[tuple[threading.Event, _RequestDeadlineState]] = []  # With the question each one is for.
        self._thread = threading.local()

    def _payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        request: dict[str, Any] = {"messages": payload["messages"], "max_tokens": MAX_TOKENS}
        if form := payload.get("response_format"):
            request["response_format"] = _strict(form)
        return request

    def _ways(self, model: str, schema: str) -> list[tuple[str, str]]:
        """The efforts and schemas to ask a model with, best first. Without a schema, the form is asked for in words.

        Some models cannot think as little or as much as others, and Google refuses schemas that it finds too complex,
        without saying what the limit is.
        """
        nearest = {"minimal": "low", "xhigh": "high"}.get(self.effort, self.effort)
        ways = itertools.product(dict.fromkeys((schema, "")), dict.fromkeys((self.effort, nearest)))
        return [(effort, form) for form, effort in ways if not self._refused & {(model, effort), (model, form)}]

    def get_ready(self) -> None:
        if self.api_key and time.monotonic() - self._listed_at > DAY:
            with contextlib.suppress(ProviderError):
                self.learn_models(_gemini_names(self.api_key, 10.0, self.base_url))
        super().get_ready()

    @classmethod
    def learn_models(cls, names: Iterable[str]) -> None:
        """Find the two quickest models. They have separate queues at Google, and seldom are both of them long."""
        lites = [name for _, kind, draft, name in _gemini_kinds(names) if "lite" in kind and not draft]
        newest, second = (*lites, "", "")[:2]
        cls._lites, cls._listed_at = (newest, second or GEMINI_MODELS[1]), time.monotonic()

    @classmethod
    def note_about(cls, model: str) -> str:
        """Why a model that the user chose is not the one that answers now, or nothing."""
        until, _, why = cls._rests.get(model, (0.0, 0.0, ""))
        return f"{model} {why}, so a quicker model answers for now." if model and until > time.monotonic() else ""

    def _line(self) -> list[str]:
        """The models to ask, best first."""
        newest, second = self._lites
        names = dict.fromkeys((str(self.model), newest if self.model == newest else GEMINI_MODELS[0], second, GEMINI_MODELS[1]))
        return sorted(names, key=lambda name: self._rests.get(name, (0.0,))[0] > time.monotonic())

    def _rest(self, model: str, why: str, at_least: float = 0.0) -> None:
        """Ask a model last for a while."""
        until, pause, _ = self._rests.get(model, (0.0, REST_SEC / 2, ""))
        if until > time.monotonic() and not at_least:
            return  # Another question found it out as well.
        pause = max(at_least, min(2 * pause, MAX_REST_SEC))
        self._rests[model] = time.monotonic() + pause, pause, why
        self._log(f"{model} {why}")

    @staticmethod
    def _log(text: str) -> None:
        print(f"[Seadive] {time.strftime('%H:%M:%S')} {text}", file=sys.stderr, flush=True)

    def _post_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._need_key()
        question = threading.Event()  # Set as soon as there is an answer.
        started = time.monotonic()
        try:
            model, answer = self._race(payload, question)
        finally:
            self._drop(question)
            if not self._cancelled:  # Dropping the slower request closed its connection, and a new one can take a second.
                threading.Thread(target=connect_early, args=(self.base_url, self.connections), name="hai-connect", daemon=True).start()
        about = payload["response_format"]["json_schema"]["name"] if "response_format" in payload else "question"
        self._log(f"{about}: {time.monotonic() - started:.1f} s, {model}")
        return self._read(answer)

    def _race(self, payload: Mapping[str, Any], question: threading.Event) -> tuple[str, dict[str, Any]]:
        """The first answer counts, but the model that the user chose gets a moment to be the first."""
        request = self._payload(payload)
        patience = PATIENCE_SEC[self.effort] + max(0, payload.get("max_tokens", 0) - self.max_tokens) / 1000  # A text takes its time.
        started = last_try = time.monotonic()
        deadline = started + min(self.timeout_sec, 10 * patience)
        chosen = str(self.model) if self._line()[0] == self.model and not self._is_quick(self.model) else ""
        tried: list[str] = []
        hopeless: set[str] = set()  # These will not answer soon.
        running: dict[int, tuple[str, float]] = {}  # Which model works on which try, and since when.
        spare: tuple[str, dict[str, Any]] | None = None  # The answer of a quick model, while the chosen one still has time.
        next_at: float | None = None  # When to ask one more model, if an error decides it.
        refused = False
        answers: queue.SimpleQueue[tuple[int, dict[str, Any] | ProviderError]] = queue.SimpleQueue()
        problem = ProviderError("Gemini did not answer. Try again in a moment.")
        while (now := time.monotonic()) < deadline:
            chosen_runs = any(name == chosen for name, _ in running.values())
            if spare and (not chosen_runs or now >= started + patience):
                if chosen_runs:
                    self._rest(chosen, "is slow")
                return spare
            line = [name for name in self._line() if name not in hopeless]
            following = min(line, key=tried.count, default="")
            if spare or refused or tried.count(following) == 3:
                following = ""
            if not following and not running:
                break
            wake = started + patience if spare else deadline
            if following:
                wake = last_try + self._head_start(following, len(tried), patience) if next_at is None else next_at
                if now >= wake:
                    asked = len(tried), following, request, question, answers
                    threading.Thread(target=self._ask, args=asked, name="hai-gemini", daemon=True).start()
                    running[len(tried)] = following, now
                    tried.append(following)
                    last_try, next_at = now, None
                    continue
                if not self._lites[0]:
                    wake = min(wake, now + 0.2)  # The list of models is still on its way, so look again who is next.
            try:
                number, answer = answers.get(timeout=max(0.0, min(wake, deadline) - now))
            except queue.Empty:
                continue
            model, since = running.pop(number)
            if self._cancelled:
                raise ProviderError("The request was stopped.")
            if isinstance(answer, dict):
                self._rests.pop(model, None)
                for other, earlier in running.values():
                    if other not in (chosen, model) and since - earlier > patience / 4:
                        self._rest(other, "is slow")
                if not chosen_runs or model == chosen:
                    return model, answer
                spare = model, answer
                continue
            status, body = _refusal(answer)
            problem = self._problem(status, body) if status else ProviderError("Gemini cannot be reached. Check your internet connection.")
            if status in (0, 404, 408, 409, 429) or status >= 500:
                why, at_least = _why_not(status, body)
                self._rest(model, why, at_least)
                if at_least >= HOUR:
                    hopeless.add(model)
                if all(name == chosen for name, _ in running.values()):  # Else another quick one is thinking already.
                    all_busy = not running and len({tried.count(name) for name in line}) == 1
                    next_at = time.monotonic() + (ALL_BUSY_SEC if all_busy else 0.0)
            else:
                refused = True  # Asking again does not help.
        raise problem

    def _is_quick(self, model: str | None) -> bool:
        return model in (GEMINI_MODELS[0], *self._lites) and model != GEMINI_MODELS[1]

    def _head_start(self, model: str, tries: int, patience: float) -> float:
        """How long the others may think before this model is asked as well."""
        if not tries:
            return 0.0
        if not self._is_quick(model):
            return patience  # It is bigger, and seldom the first.
        # Two start together, because which of them is quicker is luck.
        return 0.0 if tries == 1 and self._rests.get(model, (0.0,))[0] <= time.monotonic() else patience / 2

    def _ask(self, number: int, model: str, request: dict[str, Any], question: threading.Event, answers: queue.SimpleQueue[Any]) -> None:
        self._thread.question = question
        schema = json.dumps(request["response_format"]) if "response_format" in request else ""
        answer: Any = None
        for effort, form in self._ways(model, schema):
            in_words = schema and not form
            asked = {**(_in_words(request) if in_words else request), "model": model, "reasoning_effort": effort}
            try:
                answer = super()._post_chat(asked)
                self._refused.update({(model, self.effort), (model, schema)} - {(model, effort), (model, form)})
                break
            except Exception as exc:
                answer = exc if isinstance(exc, ProviderError) else ProviderError(f"The request failed ({type(exc).__name__}).")
                status, body = _refusal(answer)
                if status != 400 or _about_the_key(body):
                    break
        answers.put((number, answer))

    def _problem(self, status: int, message: str) -> ProviderError:
        if status == 429 and _NOT_FREE.search(message):
            return ProviderError("Google does not offer this model for free. Choose another one in the settings, or turn on billing at Google.")
        if status == 429 and "PerDay" in message:
            return ProviderError("You have used up what Google allows you for today. Choose another model in the settings or try again tomorrow.")
        message = _said(message)
        if status == 400 and _about_the_key(message):
            status = 401
        if status == 429 and "credit" not in message.lower():
            message = ""  # It mentions billing even if there were only too many requests in a minute.
        return super()._problem(status, message)

    def _track_request(self, request: _RequestDeadlineState) -> None:
        question = self._thread.question
        with self._request_lock:
            self._running.append((question, request))
            over = self._cancelled or question.is_set()
        if over:
            request.abort()

    def _drop(self, question: threading.Event | None = None) -> None:
        """End the requests that are still running for this question, or all of them."""
        with self._request_lock:
            if question:
                question.set()
            dropped = [request for asked, request in self._running if question in (None, asked)]
            self._running = [(asked, request) for asked, request in self._running if question not in (None, asked)]
        for request in dropped:
            request.abort()

    def cancel(self) -> None:
        super().cancel()
        self._drop()


class ClaudeProvider(CloudProvider):
    service = "Claude"
    default_model = DEFAULT_CLAUDE_MODEL
    asks_ahead = joins_questions = True

    def __init__(self, *, base_url: str = CLAUDE_URL, **options: Any) -> None:
        super().__init__(base_url=base_url, **options)
        self._client: Any = None

    def get_ready(self) -> None:
        """Warm the shared Anthropic HTTP client (keeps HTTP/2 connection pool warm across tasks)."""
        if self.api_key:
            with contextlib.suppress(ProviderError):
                self._client = self._client or _claude_client(self.api_key, self.base_url, self.timeout_sec)

    def _seen_size(self, width: int, height: int) -> tuple[int, int]:
        return seen_size(width, height)

    def _payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        system, user = payload["messages"]
        content = []
        for part in user["content"] if isinstance(user["content"], list) else [{"type": "text", "text": user["content"]}]:
            if part["type"] == "image_url":
                kind, _, data = part["image_url"]["url"].removeprefix("data:").partition(";base64,")
                content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}})
            else:
                content.append({"type": "text", "text": part["text"]})
        output: dict[str, Any] = {"effort": self.effort}
        if form := payload.get("response_format"):
            output["format"] = {"type": "json_schema", "schema": portable_schema(form["json_schema"]["schema"])}
        request = {
            "model": payload["model"],
            "max_tokens": MAX_TOKENS,
            # The instructions are the same for every step, and reading them again from the cache is cheaper.
            "system": [{"type": "text", "text": system["content"], "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
            "output_config": output,
        }
        if payload["model"] in CLAUDE_WITH_FALLBACK:
            request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return request

    def _post_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._need_key()
        request = self._payload(payload)
        self._client = self._client or _claude_client(self.api_key, self.base_url, self.timeout_sec)
        message = self._until_stopped(lambda dropped: self._ask(request, dropped))
        if message.stop_reason == "refusal":
            raise ProviderError("Claude declined this request.")
        if message.stop_reason == "schema_enforcement_failed":
            raise ModelFormatError("the reply did not have the right form")
        texts = [block.text for block in message.content if block.type == "text"]
        return self._as_chat_reply(texts[-1] if texts else "", message.stop_reason == "max_tokens")

    def _ask(self, request: dict[str, Any], dropped: threading.Event) -> Any:
        import anthropic

        try:
            with self._client.beta.messages.stream(**request) as stream:
                for _ in stream:
                    if dropped.is_set():
                        return None  # Leaving the block ends the request, so Claude stops writing.
                return stream.get_final_message()
        except anthropic.APITimeoutError:
            raise ProviderError("Claude took too long to answer.") from None
        except anthropic.APIConnectionError:
            raise ProviderError("Claude cannot be reached. Check your internet connection.") from None
        except anthropic.APIStatusError as exc:
            raise self._problem(exc.status_code, _claude_message(exc)) from None

    def _until_stopped(self, ask: Callable[[threading.Event], Any]) -> Any:
        """Wait for the reply, but not a moment longer than the user wants or the time limit allows."""
        done, dropped = threading.Event(), threading.Event()
        result: list[Any] = []

        def _run() -> None:
            try:
                result.append(ask(dropped))
            except Exception as exc:
                result.append(exc)
            done.set()

        threading.Thread(target=_run, name="hai-claude", daemon=True).start()
        deadline = time.monotonic() + self.timeout_sec
        while not done.wait(0.05):
            if self._cancelled or time.monotonic() > deadline:
                dropped.set()
                raise ProviderError("The request was stopped." if self._cancelled else "Claude took too long to answer.")
        if isinstance(result[0], ProviderError):
            raise result[0]
        if isinstance(result[0], Exception):
            raise ProviderError(f"The request to Claude failed ({type(result[0]).__name__}).") from result[0]
        return result[0]


_claude_clients: dict[tuple[str | None, str, float], Any] = {}
_claude_clients_lock = threading.Lock()


def _claude_client(api_key: str | None, base_url: str, timeout_sec: float) -> Any:
    key = (api_key, base_url, timeout_sec)
    with _claude_clients_lock:
        if cached := _claude_clients.get(key):
            return cached
    try:
        import anthropic
    except ImportError as exc:
        raise ProviderError("The part of Seadive for Claude is missing. Run `uv sync --extra claude`.") from exc
    client = anthropic.Anthropic(api_key=api_key, base_url=base_url, timeout=timeout_sec)
    with _claude_clients_lock:
        _claude_clients[key] = client
    return client


def _claude_message(exc: Any) -> str:
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    return str(error.get("message") or "") if isinstance(error, dict) else ""


def _can_run_hai(model: Any) -> bool:
    """Whether a Claude model sees pictures, follows a schema and knows the effort setting."""
    can = model.capabilities
    return bool(can and can.image_input.supported and can.structured_outputs.supported and can.effort.supported)


def _gemini_names(api_key: str, timeout_sec: float, base_url: str) -> list[str]:
    ask = functools.partial(_http_json, keep_open=True)
    names = list_openai_compatible_models(base_url, api_key=api_key, timeout_sec=timeout_sec, http_fn=ask)
    return [name.removeprefix("models/") for name in names]


# Models made for something else cannot control a computer, nor can those before Gemini 3. Any other one is offered, so a
# new one shows up without an update of Seadive.
_OTHER_PURPOSE = re.compile(r"live|image|banana|omni|tts|audio|transcribe|translate|embedding|decision|robotics|computer-use")
_GEMINI_NAME = re.compile(r"gemini-(?:(?P<version>\d+(?:\.\d+)?)-)?(?P<kind>[a-z][a-z0-9-]*?)(?P<draft>-(?:preview|exp|\d{3,})\b.*)?")


def _gemini_kinds(names: Iterable[str]) -> list[tuple[float, str, bool, str]]:
    """The version, the kind, whether it is a preview, and the name of all models for general use, newest first."""
    found = []
    for name in names:
        match = _GEMINI_NAME.fullmatch(name)
        if match and not _OTHER_PURPOSE.search(name) and not name.endswith("-latest"):
            found.append((float(match["version"] or math.inf), match["kind"], bool(match["draft"]), name))  # "gemini-helium" has no version.
    return sorted(found, key=lambda model: (-model[0], model[1], len(model[3])))


def gemini_models(names: Iterable[str], retired: Collection[str] = ()) -> list[str]:
    """The models worth offering, newest first: only the newest of each kind, and none that Google replaces."""
    newest: dict[tuple[str, bool], tuple[float, str]] = {}
    for version, kind, draft, name in _gemini_kinds(names):
        if version >= 3 and name not in retired:
            newest.setdefault((kind, draft), (version, name))
    # A preview is worth a look only as long as it is ahead of the finished models.
    ready = max((version for (_, draft), (version, _) in newest.items() if not draft and version < math.inf), default=0.0)
    return [name for (_, draft), (version, name) in newest.items() if not draft or version > ready]


_retired: tuple[float, frozenset[str]] = (-math.inf, frozenset())  # When Google's table was read, and what it said.


def _retired_gemini_models() -> frozenset[str]:
    """The models for which Google recommends another one."""
    global _retired
    if time.monotonic() - _retired[0] < DAY:
        return _retired[1]
    request = urllib.request.Request(GEMINI_RETIRED_URL, headers={"User-Agent": "Seadive"})
    with urllib.request.urlopen(request, timeout=3.0) as reply:
        page = reply.read(1_000_000).decode("utf-8", "replace")
    found = set()
    for row in re.findall(r"<tr\b.*?</tr>", page, re.S):
        cells = re.findall(r"<t[dh]\b.*?</t[dh]>", row, re.S)  # Model, release, end, replacement
        name = re.search(r"\bgemini-[a-z0-9.-]*[a-z0-9]", cells[0]) if len(cells) == 4 else None
        if name and "gemini-" in cells[3]:
            found.add(name[0])
    if found:
        _retired = time.monotonic(), frozenset(found)
    return frozenset(found)


def _list_gemini_models(api_key: str | None, timeout_sec: float) -> list[str]:
    if not api_key:
        raise ProviderError("Enter your Gemini key in the settings.")
    retired = _in_background(_retired_gemini_models)
    try:
        names = _gemini_names(api_key, timeout_sec, GEMINI_URL)
    except ProviderError as exc:
        status = re.search(r"HTTP (\d{3})", str(exc))
        if status is None:
            raise ProviderError("Gemini cannot be reached. Check your internet connection.") from None
        if status[1] in ("400", "401", "403"):  # Google answers 400 to a wrong key.
            raise ProviderError("Gemini did not accept your key. Check it in the settings.") from None
        raise ProviderError(f"Gemini did not list its models (error {status[1]}). Try again in a moment.") from None
    GeminiProvider.learn_models(names)
    try:
        return gemini_models(names, retired.result(3.0)) or gemini_models(names)
    except Exception:  # Without Google's table, the list is only a bit longer.
        return gemini_models(names)


def list_cloud_models(provider: str, api_key: str | None, timeout_sec: float = 10.0) -> list[str]:
    """The models that Seadive can use with this key. Asking is free, so it also shows whether the key works."""
    if provider == "chatgpt":
        chatgpt = ChatGPTProvider(api_key=api_key)
        chatgpt._need_key()
        try:
            names = list_openai_compatible_models(CHATGPT_URL, api_key=api_key, timeout_sec=timeout_sec, http_fn=_http_json)
        except ProviderError as exc:
            status, body = _refusal(exc)
            if status:
                raise chatgpt._problem(status, body) from None
            raise
        return sorted((name for name in names if _CHATGPT_MODEL.fullmatch(name)), reverse=True)
    if provider == "gemini":
        return _list_gemini_models(api_key, timeout_sec)
    claude = ClaudeProvider(api_key=api_key, timeout_sec=timeout_sec)
    claude._need_key()
    client = _claude_client(api_key, CLAUDE_URL, timeout_sec)
    import anthropic

    try:
        return [model.id for model in client.models.list() if _can_run_hai(model)]
    except anthropic.APIStatusError as exc:
        raise claude._problem(exc.status_code, _claude_message(exc)) from None
    except anthropic.APIConnectionError:
        raise ProviderError("Claude cannot be reached. Check your internet connection.") from None
