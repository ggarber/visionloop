"""AnthropicModel: Anthropic Messages API (Claude).

Credentials: constructor arguments win, then ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL. The key is
only sent in the x-api-key header: it isn't logged, put in errors, or shown by repr().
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

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"


def anthropic_credentials(api_key=None, base_url=None, who="AnthropicModel"):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("%s needs an API key: pass api_key=... or set ANTHROPIC_API_KEY" % who)
    url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    return key, url


def _image_part(image, quality=85):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()},
    }


class AnthropicModel(Model):
    """Anthropic Claude chat and vision model via the Messages API."""

    def __init__(self, model=None, api_key=None, base_url=None, timeout_s=60):
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"
        self._key, self.base_url = anthropic_credentials(api_key, base_url, type(self).__name__)
        self.timeout_s = timeout_s

    def __repr__(self):
        return "AnthropicModel(model=%r, base_url=%r)" % (self.model, self.base_url)

    def request(self, body):
        try:
            import httpx
        except ImportError as e:
            raise ImportError("AnthropicModel needs httpx: pip install httpx") from e
        started = time.monotonic()
        resp = httpx.post(
            self.base_url + "/messages",
            timeout=self.timeout_s,
            headers={"x-api-key": self._key, "anthropic-version": API_VERSION},
            json=dict(body, model=self.model),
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
        out = []
        pending_ids = []
        for m in messages:
            role = m["role"]
            if role == "system":
                if m.get("content"):
                    system_parts.append(str(m["content"]))
            elif role == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m.get("tool_calls") or ():
                    fn = tc.get("function", tc)
                    call_id = tc.get("id") or "call_" + uuid.uuid4().hex[:8]
                    pending_ids.append(call_id)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    blocks.append({"type": "tool_use", "id": call_id, "name": fn["name"], "input": args})
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                call_id = m.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else "call_unknown")
                if call_id in pending_ids:
                    pending_ids.remove(call_id)
                content = m.get("content")
                block = {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content if isinstance(content, str) else json.dumps(content),
                }
                if (
                    out
                    and out[-1]["role"] == "user"
                    and isinstance(out[-1]["content"], list)
                    and any(b.get("type") == "tool_result" for b in out[-1]["content"])
                ):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif isinstance(m.get("content"), list):
                blocks = []
                for p in m["content"]:
                    if p.get("type") == "video":
                        if video is None:
                            raise ValueError("a {'type': 'video'} message part needs video=(frames, fps)")
                        frames, fps = video
                        blocks.append(
                            {
                                "type": "text",
                                "text": "%d frames of a video, %.2f frames per second, in order." % (len(frames), fps),
                            }
                        )
                        blocks.extend(_image_part(f) for f in frames)
                    elif p.get("type") == "image" and "image" in p:
                        blocks.append(_image_part(p["image"]))
                    elif p.get("type") == "text":
                        blocks.append({"type": "text", "text": str(p.get("text", ""))})
                out.append({"role": "user", "content": blocks})
            else:
                out.append({"role": "user", "content": str(m.get("content") or "")})
        return "\n\n".join(system_parts), out

    def _complete(self, messages, tools=None, video=None, max_new_tokens=512, thinking=None):
        system, msgs = self._convert_messages(messages, video)
        body = {"messages": msgs, "max_tokens": max_new_tokens}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {
                    "name": t.get("function", t)["name"],
                    "description": t.get("function", t).get("description", ""),
                    "input_schema": t.get("function", t).get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
        if thinking is True:
            budget = 1024
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            if body["max_tokens"] <= budget:
                body["max_tokens"] = budget + max_new_tokens
        elif isinstance(thinking, int) and thinking > 0:
            body["thinking"] = {"type": "enabled", "budget_tokens": thinking}
            if body["max_tokens"] <= thinking:
                body["max_tokens"] = thinking + max_new_tokens
        data, seconds = self.request(body)
        usage = data.get("usage") or {}
        stats = {"prompt": usage.get("input_tokens"), "new": usage.get("output_tokens"), "s": seconds}
        log.info("anthropic %s: %s", self.model, stats)
        return data.get("content") or [], stats

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        blocks, stats = self._complete(messages, tools, video, max_new_tokens, thinking)
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return text.strip(), stats

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        blocks, stats = self._complete(messages, tools, None, max_new_tokens, thinking)
        text_parts = []
        calls = []
        for b in blocks:
            if b.get("type") == "text":
                text_parts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append(
                    {
                        "id": b.get("id") or "call_" + uuid.uuid4().hex[:8],
                        "name": b["name"],
                        "arguments": b.get("input") if isinstance(b.get("input"), dict) else {},
                    }
                )
        return "".join(text_parts).strip(), calls, stats
