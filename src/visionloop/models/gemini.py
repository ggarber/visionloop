"""GeminiModel: Google Gemini generateContent API.

Credentials: constructor arguments win, then GEMINI_API_KEY or GOOGLE_API_KEY. The key is only
sent in the x-goog-api-key header: it isn't logged, put in errors, or shown by repr().
"""

import base64
import io
import json
import logging
import os
import time
import uuid

from .base import Model

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def gemini_credentials(api_key=None, base_url=None, who="GeminiModel"):
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("%s needs an API key: pass api_key=... or set GEMINI_API_KEY / GOOGLE_API_KEY" % who)
    url = (base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    return key, url


def _image_part(image, quality=85):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}


class GeminiModel(Model):
    """Google Gemini chat and vision model via the generateContent REST API."""

    def __init__(self, model=None, api_key=None, base_url=None, timeout_s=60):
        self.model = model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
        self._key, self.base_url = gemini_credentials(api_key, base_url, type(self).__name__)
        self.timeout_s = timeout_s

    def __repr__(self):
        return "GeminiModel(model=%r, base_url=%r)" % (self.model, self.base_url)

    def request(self, body):
        try:
            import httpx
        except ImportError as e:
            raise ImportError("GeminiModel needs httpx: pip install httpx") from e
        started = time.monotonic()
        resp = httpx.post(
            "%s/models/%s:generateContent" % (self.base_url, self.model),
            timeout=self.timeout_s,
            headers={"x-goog-api-key": self._key},
            json=body,
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", {}).get("message") or resp.text
            except ValueError:
                detail = resp.text
            raise RuntimeError("%s %s: HTTP %d: %s" % (self.model, self.base_url, resp.status_code, str(detail)[:300]))
        return resp.json(), round(time.monotonic() - started, 2)

    def _convert_messages(self, messages, video=None):
        system_parts = []
        contents = []
        pending_names = []
        for m in messages:
            role = m["role"]
            if role == "system":
                text = m.get("content") or ""
                if text:
                    system_parts.append({"text": str(text)})
            elif role == "assistant":
                parts = []
                if m.get("content"):
                    parts.append({"text": str(m["content"])})
                for tc in m.get("tool_calls") or ():
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    pending_names.append(fn["name"])
                    parts.append({"functionCall": {"name": fn["name"], "args": args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                name = m.get("name") or (pending_names.pop(0) if pending_names else "tool")
                raw = m.get("content")
                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                    except ValueError:
                        parsed = raw
                else:
                    parsed = raw
                if not isinstance(parsed, dict):
                    parsed = {"result": parsed}
                part = {"functionResponse": {"name": name, "response": parsed}}
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and any("functionResponse" in p for p in contents[-1]["parts"])
                ):
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            elif isinstance(m.get("content"), list):
                parts = []
                for p in m["content"]:
                    if p.get("type") == "video":
                        if video is None:
                            raise ValueError("a {'type': 'video'} message part needs video=(frames, fps)")
                        frames, fps = video
                        parts.append(
                            {"text": "%d frames of a video, %.2f frames per second, in order." % (len(frames), fps)}
                        )
                        parts.extend(_image_part(f) for f in frames)
                    elif p.get("type") == "image" and "image" in p:
                        parts.append(_image_part(p["image"]))
                    elif p.get("type") == "text":
                        parts.append({"text": str(p.get("text", ""))})
                contents.append({"role": "user", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [{"text": str(m.get("content") or "")}]})
        return system_parts, contents

    def _complete(self, messages, tools=None, video=None, max_new_tokens=512, thinking=None):
        system_parts, contents = self._convert_messages(messages, video)
        config = {"maxOutputTokens": max_new_tokens}
        if thinking is not None:
            if isinstance(thinking, bool):
                config["thinkingConfig"] = {"thinkingBudget": 1024 if thinking else 0}
            elif isinstance(thinking, int):
                config["thinkingConfig"] = {"thinkingBudget": thinking}
        body = {"contents": contents, "generationConfig": config}
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        if tools:
            decls = []
            for t in tools:
                fn = t.get("function", t)
                decls.append(
                    {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            body["tools"] = [{"functionDeclarations": decls}]
        data, seconds = self.request(body)
        usage = data.get("usageMetadata") or {}
        stats = {
            "prompt": usage.get("promptTokenCount"),
            "new": usage.get("candidatesTokenCount"),
            "s": seconds,
        }
        candidates = data.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        log.info("gemini %s: %s", self.model, stats)
        return parts, stats

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        parts, stats = self._complete(messages, tools, video, max_new_tokens, thinking)
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text.strip(), stats

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        parts, stats = self._complete(messages, tools, None, max_new_tokens, thinking)
        text_parts = []
        calls = []
        for p in parts:
            if p.get("thought"):
                continue
            if "text" in p:
                text_parts.append(p["text"])
            if "functionCall" in p:
                fc = p["functionCall"]
                calls.append(
                    {
                        "id": "call_" + uuid.uuid4().hex[:8],
                        "name": fc["name"],
                        "arguments": fc.get("args") if isinstance(fc.get("args"), dict) else {},
                    }
                )
        return "".join(text_parts).strip(), calls, stats
