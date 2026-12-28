"""JevDetector: TypeSafe Jev System-1 decision API (/v1/systemone), or a compatible Laya server.

Credentials: constructor arguments win, then JEV_API_KEY and JEV_BASE_URL (default:
https://api.jev.ai).
"""

import base64
import io
import logging
import os
import time

from ..data import DetectionResult
from ..media.frames import contact_sheet, pick
from .base import Detector

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.jev.ai"
QUESTION = "subject"


def jev_credentials(api_key=None, base_url=None, who="JevDetector"):
    url = (base_url or os.environ.get("JEV_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    key = api_key or os.environ.get("JEV_API_KEY") or ("local" if url != DEFAULT_BASE_URL else None)
    if not key:
        raise ValueError(
            "%s needs an API key: pass api_key=... or set JEV_API_KEY (a local server that "
            "needs none still wants a non-empty value)" % who
        )
    return key, url


def _image_data_url(image, quality=85):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class JevDetector(Detector):
    """Asks Jev (/v1/systemone) which of the Query's labels a clip's contact sheet shows."""

    def __init__(
        self,
        api_key=None,
        base_url=None,
        model=None,
        frames=9,
        cell_px=384,
        timeout_s=60,
    ):
        self._key, self.base_url = jev_credentials(api_key, base_url, type(self).__name__)
        self.model = model or os.environ.get("JEV_MODEL")
        self.frames = frames
        self.cell_px = cell_px
        self.timeout_s = timeout_s

    def __repr__(self):
        return "JevDetector(base_url=%r, model=%r)" % (self.base_url, self.model)

    def request(self, body):
        try:
            import httpx
        except ImportError as e:
            raise ImportError("JevDetector needs httpx: pip install httpx") from e
        started = time.monotonic()
        resp = httpx.post(
            self.base_url + "/v1/systemone",
            timeout=self.timeout_s,
            headers={"Authorization": "Bearer " + self._key},
            json=body,
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail") or resp.json().get("error", {}).get("message") or resp.text
            except ValueError:
                detail = resp.text
            raise RuntimeError("Jev %s: HTTP %d: %s" % (self.base_url, resp.status_code, str(detail)[:300]))
        return resp.json(), round(time.monotonic() - started, 2)

    def detect(self, clip, query):
        frames, times = pick(clip, self.frames)
        sheet = contact_sheet(frames, cell=self.cell_px)
        body = {
            "state": "Contact sheet of %d frames from a %.2fs video clip." % (len(frames), clip.duration_s),
            "image": _image_data_url(sheet),
            "questions": {
                QUESTION: {
                    "type": "choice",
                    "instructions": query.instructions,
                    "criteria": query.criteria,
                }
            },
        }
        if self.model is not None:
            body["model"] = self.model
        data, seconds = self.request(body)
        answers = data.get("answers") or {}
        raw_probs = (answers.get(QUESTION) or {}).get("probabilities") or {}
        probs = {k: round(float(raw_probs.get(k, 0.0)), 4) for k in query.criteria}
        p = sum(probs.get(label, 0.0) for label in query.targets)
        result = DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities=probs,
            targets=list(query.targets),
            answers=answers,
            duration_s=clip.duration_s,
            frame_times_s=list(times),
            segment=clip,
        )
        log.info("DetectionResult: %s (%.2fs)", result.summary(), seconds)
        return result
