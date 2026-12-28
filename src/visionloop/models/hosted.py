"""HostedModel: Qwen3.5 running in this process (transformers). One instance can serve the
VisionNode and the AgentNode: a lock keeps one generation at a time on the shared GPU.

Messages use the OpenAI chat shape. A video goes in as {"type": "video"} in a user message
plus `video=` frames; tool calls come back parsed from Qwen's XML <tool_call> format.
"""

import json
import logging
import re
import threading
import time
import uuid

from ..device import pick_device
from .base import Model

log = logging.getLogger(__name__)

_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_JSON_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def _parse_value(v):
    v = v.strip()
    try:
        return json.loads(v)
    except ValueError:
        return v


# Text the model only writes when it runs past the end of its own turn and starts writing the next
# ones (a tool's answer, the user): nothing from there on is the model's.
_RUN_ON = re.compile(r"<\|im_end\|>|<\|im_start\|>|<tool_response>|\n(?:user|assistant)\n", re.S)


def own_turn(text):
    """The part of `text` the model wrote as its own turn: everything before it starts inventing the
    next turns (a <tool_response> or another speaker's turn)."""
    m = _RUN_ON.search(text)
    return text if m is None else text[: m.start()]


def parse_tool_calls(text):
    """Split model output into (content, [{"id", "name", "arguments": dict}]). Only the model's own
    turn counts: tool calls in turns it invented after it (a run-on past <|im_end|>) are ignored."""
    text = own_turn(text)
    calls = [
        {
            "id": "call_" + uuid.uuid4().hex[:8],
            "name": name,
            "arguments": {k: _parse_value(v) for k, v in _PARAM.findall(body)},
        }
        for name, body in _TOOL_CALL.findall(text)
    ]
    for raw_json in _JSON_TOOL_CALL.findall(text):
        try:
            obj = json.loads(raw_json)
        except ValueError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                args = _parse_value(args)
            calls.append(
                {
                    "id": "call_" + uuid.uuid4().hex[:8],
                    "name": obj["name"],
                    "arguments": args if isinstance(args, dict) else {},
                }
            )
    content = _JSON_TOOL_CALL.sub("", _TOOL_CALL.sub("", text)).strip()
    return content, calls


class HostedModel(Model):
    """Qwen3.5 in this process, on cuda, mps or cpu.

    Building it loads nothing: `prepare()` downloads (once, into the Hugging Face cache) and loads
    the weights, and the first call does it if nothing did before. A graph prepares it when it is
    built (Graph(..., prepare=True), the default). `device`, `processor`, `model` and `gpu_name`
    are set once it is prepared (`device` is the requested one until then)."""

    def __init__(self, model_id="Qwen/Qwen3.5-2B", device="", thinking=False, *, trust_remote_code=False):
        """`device`: empty picks cuda, then mps, then cpu. `thinking`: the default for calls that
        don't say. `trust_remote_code`: passed to `from_pretrained` for custom model classes."""
        self.model_id = model_id
        self.device = device
        self.thinking = thinking
        self.trust_remote_code = trust_remote_code
        self.processor = None
        self.model = None
        self.gpu_name = None
        self.stop_ids = []
        self._torch = None
        self._load_lock = threading.Lock()
        self._lock = threading.Lock()  # one generation at a time on the shared GPU

    @property
    def prepared(self):
        return self.model is not None

    def prepare(self):
        """Downloads (once) and loads Qwen, onto the device. Idempotent and thread-safe."""
        if self.model is not None:
            return
        with self._load_lock:
            if self.model is not None:
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            device = pick_device(torch, self.device)
            if device == "cuda":
                # T4 (Turing) has no bf16; L4 (Ada) does.
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32  # cpu, and mps for local runs
            started = time.monotonic()
            log.info("Loading %s on %s (%s)", self.model_id, device, dtype)
            processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
            # Straight onto the GPU: no full CPU copy first.
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=dtype, device_map=device, trust_remote_code=self.trust_remote_code
            ).eval()
            # Stop at the end of the model's turn. The checkpoint's config only names <|endoftext|>, so
            # without this the model runs past <|im_end|> and writes the next turns itself, including
            # made-up tool results and more tool calls.
            tok = processor.tokenizer
            self.stop_ids = [
                i
                for i in {
                    tok.convert_tokens_to_ids("<|im_end|>"),
                    tok.eos_token_id,
                    tok.convert_tokens_to_ids("<|endoftext|>"),
                }
                if isinstance(i, int) and i >= 0 and i != tok.unk_token_id
            ]
            self._torch, self.device, self.processor = torch, device, processor
            self.gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else device
            self.model = model  # last: `prepared` is true once everything is set
            log.info("Loaded %s on %s in %.1f s", self.model_id, device, time.monotonic() - started)

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        """`video` = (list of PIL frames, fps they were sampled at), or None.

        Returns (text, stats) where stats = {"prompt", "new", "s"}. Thread-safe: the VisionNode's
        background descriptions and the AgentNode take turns."""
        from transformers.video_utils import VideoMetadata

        self.prepare()
        started = time.monotonic()
        # The whole call holds the lock, preprocessing too: the tokenizer isn't safe to share
        # between threads ("Already borrowed"), and the GPU runs one generation at a time anyway.
        with self._lock:
            enable_thinking = self.thinking if thinking is None else thinking
            try:
                text = self.processor.apply_chat_template(
                    messages,
                    tools=tools or None,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                text = self.processor.apply_chat_template(
                    messages,
                    tools=tools or None,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            kwargs = {}
            if video is not None:
                frames, fps = video
                kwargs = {
                    "videos": [frames],
                    "video_metadata": [
                        VideoMetadata(total_num_frames=len(frames), fps=fps, frames_indices=list(range(len(frames))))
                    ],
                    "do_sample_frames": False,  # frames are already sampled
                }
                if "qwen3_5" in type(self.processor).__name__.lower():
                    kwargs["cap_pixels_per_frame"] = True  # reference per-frame pixel cap: fewer tokens
            inputs = self.processor(text=[text], return_tensors="pt", **kwargs).to(self.device)
            with self._torch.inference_mode():
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=self.stop_ids or None
                )
            new = out[0, inputs["input_ids"].shape[1] :]
            # Keep the special tokens to find where the turn ends, then drop them.
            decoded = self.processor.decode(new, skip_special_tokens=False)
        raw = own_turn(decoded)
        result = _THINK.sub("", _SPECIAL.sub("", raw)).strip()
        stats = {
            "prompt": int(inputs["input_ids"].shape[1]),
            "new": int(len(new)),
            "s": round(time.monotonic() - started, 2),
        }
        log.info("qwen: %s", stats)
        return result, stats

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        frames = list(frames[: len(frames) - len(frames) % 2] or frames * 2)  # Qwen pairs frames
        return super().describe(frames, fps, system, prompt, max_new_tokens=max_new_tokens)

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        text, stats = self.generate(messages, tools=tools, max_new_tokens=max_new_tokens, thinking=thinking)
        content, calls = parse_tool_calls(text)
        return content, calls, stats


class CosmosModel(HostedModel):
    """NVIDIA Cosmos-Reason2 (or Cosmos-Reason1) vision-language model in this process.

    Runs `nvidia/Cosmos-Reason2-2B` (or `nvidia/Cosmos-Reason2-8B`, `nvidia/Cosmos-Reason1-7B`)
    via Hugging Face `transformers` with `trust_remote_code=True`. Requires accepting the model's
    license on Hugging Face (`huggingface-cli login`) for gated checkpoints, or serve it via
    NVIDIA NIM / vLLM with `OpenAIModel(..., base_url=...)`.
    """

    def __init__(self, model_id="nvidia/Cosmos-Reason2-2B", device="", thinking=False, *, trust_remote_code=True):
        super().__init__(model_id=model_id, device=device, thinking=thinking, trust_remote_code=trust_remote_code)
