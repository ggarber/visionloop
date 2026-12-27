"""OpenAIDetector: an OpenAI vision model answers the Query's choice question, like Laya does locally.

pip install visionloop. Evenly spaced frames are tiled into one contact sheet (like
LayaDetector) and sent as one image, with the Query's `instructions` and its labels and their
descriptions (`criteria`). The model must answer with JSON that has a probability for every label,
enforced with a strict JSON schema (`response_format`). Credentials work as for OpenAIModel.
"""

import json
import logging

from ..data import DetectionResult
from ..media.frames import contact_sheet, pick
from ..models.openai import OpenAIModel, image_part
from .base import Detector

log = logging.getLogger(__name__)

QUESTION = "subject"  # the key of the answer in DetectionResult.answers, as LayaDetector's

SYSTEM_PROMPT = (
    "You look at a contact sheet: {frames} frames of one video clip, in time order, left to right "
    "then top to bottom. Answer the question about the whole clip with a probability for every "
    "option, from 0 to 1. The options are exclusive and the probabilities sum to 1."
)


def _schema(labels):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "label_probabilities",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {label: {"type": "number"} for label in labels},
                "required": list(labels),
                "additionalProperties": False,
            },
        },
    }


def parse_probabilities(text, labels):
    """{label: P} from the model's JSON answer: every label present (missing ones 0), values
    clamped to [0, 1] and normalized to sum to 1 when they don't. Raises ValueError if it isn't
    a JSON object."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object of probabilities, got %r" % (text[:200],))
    probs = {}
    for label in labels:
        try:
            probs[label] = min(1.0, max(0.0, float(data.get(label, 0.0))))
        except (TypeError, ValueError):
            probs[label] = 0.0
    total = sum(probs.values())
    if total > 0 and abs(total - 1.0) > 1e-6:
        probs = {k: v / total for k, v in probs.items()}
    return {k: round(v, 4) for k, v in probs.items()}


class OpenAIDetector(Detector):
    """Asks an OpenAI model which of the Query's labels the clip shows.

    `model` is a model name (credentials from `api_key` / `base_url`, else OPENAI_API_KEY /
    OPENAI_BASE_URL) or an OpenAIModel to share, in which case its credentials are used.
    `frames` evenly spaced frames are tiled into one contact sheet of `cell_px` cells, sent with
    image `detail`. `system_prompt` may use {frames}. The base URL must point at a server that
    supports `response_format` with a JSON schema."""

    def __init__(
        self,
        model="gpt-4.1-mini",
        api_key=None,
        base_url=None,
        frames=9,
        cell_px=384,
        detail="auto",
        timeout_s=60,
        system_prompt=SYSTEM_PROMPT,
        max_new_tokens=200,
    ):
        if isinstance(model, OpenAIModel):
            self.model = model
        else:
            self.model = OpenAIModel(model, api_key=api_key, base_url=base_url, timeout_s=timeout_s)
        self.frames = frames
        self.cell_px = cell_px
        self.detail = detail
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens

    def question(self, query):
        options = "\n".join("- %s: %s" % (label, description) for label, description in query.criteria.items())
        return '%s\n\nOptions:\n%s\n\nAnswer with a JSON object: {"<option>": probability, ...} for every option.' % (
            query.instructions,
            options,
        )

    def detect(self, clip, query):
        frames, times = pick(clip, self.frames)
        sheet = contact_sheet(frames, cell=self.cell_px)
        labels = list(query.criteria)
        data, seconds = self.model.request(
            {
                "messages": [
                    {"role": "system", "content": self.system_prompt.format(frames=len(frames))},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": self.question(query)}, image_part(sheet, self.detail)],
                    },
                ],
                "response_format": _schema(labels),
                "max_completion_tokens": self.max_new_tokens,
            }
        )
        message = data["choices"][0]["message"]
        if message.get("refusal"):
            raise RuntimeError("%s refused: %s" % (self.model.model, message["refusal"]))
        probs = parse_probabilities(message.get("content") or "", labels)
        p = sum(probs.get(label, 0.0) for label in query.targets)
        usage = data.get("usage") or {}
        result = DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities=probs,
            targets=list(query.targets),
            answers={
                QUESTION: {"probabilities": probs},
                "model": self.model.model,
                "stats": {"prompt": usage.get("prompt_tokens"), "new": usage.get("completion_tokens"), "s": seconds},
            },
            duration_s=clip.duration_s,
            frame_times_s=list(times),
            segment=clip,
        )
        log.info("DetectionResult: %s (%.2fs)", result.summary(), seconds)
        return result
