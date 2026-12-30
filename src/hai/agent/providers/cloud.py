"""Claude and ChatGPT. They plan, act and check like a local model; only the request itself is different."""

from __future__ import annotations

import io
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from PIL import Image

from hai.agent.loop import AgentTurnResult, ModelFormatError, ProviderError
from hai.agent.providers.gemini import models_for_control
from hai.agent.providers.openai_compat import (
    OpenAICompatibleProvider,
    _extract_json_object,
    _http_json,
    _reply_text,
    list_openai_compatible_models,
)
from hai.driver.base import ScreenFrame, escape_control_chars

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
DEFAULT_CHATGPT_MODEL = "gpt-6.2-sol"
CLAUDE_URL = "https://api.anthropic.com"
CHATGPT_URL = "https://api.openai.com/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"  # Only for the list of models.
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


class CloudProvider(OpenAICompatibleProvider):
    """What Claude and ChatGPT have in common: a key, a default model, an effort and positions in pixels."""

    service = ""
    default_model = ""

    def __init__(self, *, model: str | None = None, effort: str = "low", api_key: str | None = None, base_url: str, **options: Any) -> None:
        # "" and not None: a key that is missing must never be replaced by the one for a local server.
        super().__init__(base_url=base_url, model=model or self.default_model, api_key=api_key or "", **options)
        self.effort = effort  # These always think, so it applies to every request instead of `thinking`.
        self._seen: tuple[int, int] = (1000, 1000)

    def _seen_size(self, width: int, height: int) -> tuple[int, int]:
        return width, height

    def _build_messages(self, *, latest_frame: ScreenFrame, **parts: Any) -> list[dict[str, Any]]:
        with Image.open(io.BytesIO(latest_frame.image_bytes)) as image:
            self._seen = self._seen_size(*image.size)
        width, height = self._seen
        messages = super()._build_messages(latest_frame=latest_frame, **parts)
        pixels = f"Coordinates are pixels of the screenshot, which is {width} wide and {height} high. (0,0) is its top-left."
        messages[0]["content"] = messages[0]["content"].replace(_UNIT_COORDINATES, pixels)
        return messages

    def _parse_response(self, resp: Mapping[str, Any]) -> AgentTurnResult:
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

    def _need_key(self) -> None:
        if not self.api_key:
            raise ProviderError(f"Enter your {self.service} key in the settings.")

    @staticmethod
    def _as_chat_reply(text: str, cut_off: bool) -> dict[str, Any]:
        if not cut_off:
            try:
                text = json.dumps(without_nulls(json.loads(text)))
            except ValueError:
                pass  # The caller rejects it.
        return {"choices": [{"message": {"content": text}, "finish_reason": "length" if cut_off else "stop"}]}


class ChatGPTProvider(CloudProvider):
    service = "ChatGPT"
    default_model = DEFAULT_CHATGPT_MODEL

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
            spec = form["json_schema"]
            request["response_format"] = {**form, "json_schema": {**spec, "strict": True, "schema": portable_schema(spec["schema"])}}
        return request

    def _post_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._need_key()
        request = self._payload(payload)
        for attempt in range(3):
            try:
                resp = super()._post_chat(request)
                break
            except ProviderError as exc:
                match = re.search(r"HTTP (\d{3}): (.*)", str(exc), re.S)
                if match is None or self._cancelled:
                    raise
                status, body = int(match[1]), match[2]
                if attempt == 2 or "insufficient_quota" in body or (status != 429 and status < 500):
                    said = re.search(r'"message":\s*"((?:[^"\\]|\\.)*)', body)
                    raise self._problem(status, "quota" if "insufficient_quota" in body else said[1] if said else body) from None
                time.sleep(1.0 + attempt)
        first = (resp.get("choices") or [{}])[0]
        message = first.get("message") or {}
        if message.get("refusal") or first.get("finish_reason") == "content_filter":
            raise ProviderError("ChatGPT declined this request.")
        return self._as_chat_reply(str(message.get("content") or ""), first.get("finish_reason") == "length")


class ClaudeProvider(CloudProvider):
    service = "Claude"
    default_model = DEFAULT_CLAUDE_MODEL

    def __init__(self, *, base_url: str = CLAUDE_URL, **options: Any) -> None:
        super().__init__(base_url=base_url, **options)
        self._client: Any = None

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


def _claude_client(api_key: str | None, base_url: str, timeout_sec: float) -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise ProviderError("The part of Seadive for Claude is missing. Run `uv sync --extra claude`.") from exc
    return anthropic.Anthropic(api_key=api_key, base_url=base_url, timeout=timeout_sec)


def _claude_message(exc: Any) -> str:
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    return str(error.get("message") or "") if isinstance(error, dict) else ""


def _can_run_hai(model: Any) -> bool:
    """Whether a Claude model sees pictures, follows a schema and knows the effort setting."""
    can = model.capabilities
    return bool(can and can.image_input.supported and can.structured_outputs.supported and can.effort.supported)


def _list_gemini_models(api_key: str | None, timeout_sec: float) -> list[str]:
    if not api_key:
        raise ProviderError("Enter your Gemini key in the settings.")
    try:
        names = list_openai_compatible_models(GEMINI_URL, api_key=api_key, timeout_sec=timeout_sec, http_fn=_http_json)
    except ProviderError as exc:
        status = re.search(r"HTTP (\d{3})", str(exc))
        if status is None:
            raise ProviderError("Gemini cannot be reached. Check your internet connection.") from None
        if status[1] in ("400", "401", "403"):  # Google answers 400 to a wrong key.
            raise ProviderError("Gemini did not accept your key. Check it in the settings.") from None
        raise ProviderError(f"Gemini did not list its models (error {status[1]}). Try again in a moment.") from None
    return models_for_control(name.removeprefix("models/") for name in names)


def list_cloud_models(provider: str, api_key: str | None, timeout_sec: float = 10.0) -> list[str]:
    """The models that Seadive can use with this key. Asking is free, so it also shows whether the key works."""
    if provider == "chatgpt":
        chatgpt = ChatGPTProvider(api_key=api_key)
        chatgpt._need_key()
        try:
            names = list_openai_compatible_models(CHATGPT_URL, api_key=api_key, timeout_sec=timeout_sec, http_fn=_http_json)
        except ProviderError as exc:
            if match := re.search(r"HTTP (\d{3}): (.*)", str(exc), re.S):
                raise chatgpt._problem(int(match[1]), match[2]) from None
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
