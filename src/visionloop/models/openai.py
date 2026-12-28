"""OpenAIModel: OpenAI chat completions, or any server that speaks the same API.

pip install visionloop. Credentials: constructor arguments win, then the environment
(OPENAI_API_KEY, OPENAI_BASE_URL). The key is only ever sent in the Authorization header: it
isn't logged, put in errors or shown by repr().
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

DEFAULT_BASE_URL = "https://api.openai.com/v1"


def openai_credentials(api_key=None, base_url=None, who="OpenAIModel"):
    """(api_key, base_url): the arguments if given, else OPENAI_API_KEY and OPENAI_BASE_URL, else
    the default base URL. Raises ValueError when there is no key."""
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "%s needs an API key: pass api_key=... or set OPENAI_API_KEY (a server that "
            "needs none still wants a non-empty value)" % who
        )
    url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    return key, url


def image_part(image, detail="auto", quality=85):
    """A PIL image as an OpenAI `image_url` content part (inline JPEG)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "detail": detail},
    }


class OpenAIModel(Model):
    """A chat model behind the OpenAI chat completions API: frames go in as JPEG images (for the
    VisionNode), tools and tool calls in OpenAI's format (for the AgentNode). `base_url` points it
    at any OpenAI-compatible server (vLLM, Ollama, a proxy). `detail` is the image detail the
    VisionNode's frames are sent with. `thinking` is ignored: it has no switch in this API."""

    _max_tokens_key = "max_completion_tokens"

    def __init__(self, model="gpt-4.1-mini", api_key=None, base_url=None, timeout_s=60, detail="low"):
        self.model = model
        self._key, self.base_url = openai_credentials(api_key, base_url, type(self).__name__)
        self.timeout_s = timeout_s
        self.detail = detail

    def __repr__(self):
        return "OpenAIModel(model=%r, base_url=%r)" % (self.model, self.base_url)

    def request(self, body):
        """POST `body` (without "model") to /chat/completions; returns (response JSON, seconds)."""
        try:
            import httpx
        except ImportError as e:
            raise ImportError("OpenAIModel needs httpx: pip install httpx") from e
        started = time.monotonic()
        resp = httpx.post(
            self.base_url + "/chat/completions",
            timeout=self.timeout_s,
            headers={"Authorization": "Bearer " + self._key},
            json=dict(body, model=self.model),
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", {}).get("message") or resp.text
            except ValueError:
                detail = resp.text
            raise RuntimeError("%s %s: HTTP %d: %s" % (self.model, self.base_url, resp.status_code, str(detail)[:300]))
        return resp.json(), round(time.monotonic() - started, 2)

    def messages(self, messages, video=None):
        """The library's messages in OpenAI's shape: {"type": "video"} becomes the frames as images,
        tool-call arguments become JSON text, and tool results get the id of the call they answer
        (in order, when the message doesn't say)."""
        out, pending = [], []
        for m in messages:
            role = m["role"]
            if role == "assistant":
                msg = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = []
                    for tc in m["tool_calls"]:
                        fn = tc.get("function", tc)
                        call_id = tc.get("id") or "call_" + uuid.uuid4().hex[:8]
                        pending.append(call_id)
                        args = fn.get("arguments", {})
                        msg["tool_calls"].append(
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": fn["name"],
                                    "arguments": args if isinstance(args, str) else json.dumps(args),
                                },
                            }
                        )
                out.append(msg)
            elif role == "tool":
                call_id = m.get("tool_call_id") or (pending.pop(0) if pending else "call_unknown")
                if call_id in pending:
                    pending.remove(call_id)
                content = m.get("content")
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": content if isinstance(content, str) else json.dumps(content),
                    }
                )
            elif isinstance(m.get("content"), list):
                parts = []
                for part in m["content"]:
                    if part.get("type") == "video":
                        if video is None:
                            raise ValueError("a {'type': 'video'} message part needs video=(frames, fps)")
                        frames, fps = video
                        parts.append(
                            {
                                "type": "text",
                                "text": "%d frames of a video, %.2f frames per second, in "
                                "order." % (len(frames), fps),
                            }
                        )
                        parts += [image_part(f, self.detail) for f in frames]
                    elif part.get("type") == "image" and "image" in part:
                        parts.append(image_part(part["image"], part.get("detail", self.detail)))
                    else:
                        parts.append(part)
                out.append({"role": role, "content": parts})
            else:
                out.append({"role": role, "content": m.get("content")})
        return out

    def _complete(self, messages, tools=None, video=None, max_new_tokens=512, **extra):
        body = {"messages": self.messages(messages, video), self._max_tokens_key: max_new_tokens, **extra}
        if tools:
            body["tools"] = tools
        data, seconds = self.request(body)
        usage = data.get("usage") or {}
        stats = {"prompt": usage.get("prompt_tokens"), "new": usage.get("completion_tokens"), "s": seconds}
        log.info("openai %s: %s", self.model, stats)
        return data["choices"][0]["message"], stats

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        message, stats = self._complete(messages, tools, video, max_new_tokens)
        return (message.get("content") or "").strip(), stats

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        message, stats = self._complete(messages, tools, None, max_new_tokens)
        calls = []
        for tc in message.get("tool_calls") or ():
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                log.warning("openai %s: tool call %s has arguments that aren't JSON", self.model, fn.get("name"))
                args = {}
            calls.append(
                {
                    "id": tc.get("id") or "call_" + uuid.uuid4().hex[:8],
                    "name": fn.get("name"),
                    "arguments": args if isinstance(args, dict) else {"value": args},
                }
            )
        return (message.get("content") or "").strip(), calls, stats
