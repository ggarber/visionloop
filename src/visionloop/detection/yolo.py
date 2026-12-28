"""YOLO object detection with OpenCV's DNN module: no PyTorch, runs on a CPU or a Raspberry Pi.

pip install visionloop. The default model, YOLOv4-tiny trained on the 80 COCO classes
(person, car, dog, ...), is downloaded once into ~/.cache/visionloop/yolo (VISIONLOOP_CACHE
changes the folder). Any Darknet YOLO model works: pass its cfg, weights and class names.
"""

import logging
import os
import threading
import urllib.request

from ..data import DetectionResult
from .base import Detector

log = logging.getLogger(__name__)

YOLOV4_TINY = {
    "cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
    "weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
    "names": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names",
}


def cache_dir():
    root = os.environ.get("VISIONLOOP_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "visionloop")
    return os.path.join(root, "yolo")


def _fetch(url, folder):
    path = os.path.join(folder, url.rsplit("/", 1)[-1])
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        os.makedirs(folder, exist_ok=True)
        log.info("downloading %s", url)
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


class YoloDetector(Detector):
    """Detects the query's `targets` (COCO class names such as "person") in each frame of a clip.

    P(label) is the highest confidence of that label in any frame; P("nothing") is 1 minus the
    highest target's. `answers["boxes"]` lists every target box: {label, confidence, box: [x, y,
    w, h] in pixels of the frame, time}. `cfg`, `weights` and `names` are paths or URLs (default:
    YOLOv4-tiny on COCO). `min_confidence` drops weaker boxes before they're counted.

    Building it downloads nothing: `prepare()` downloads (once) and loads the model, and the
    first `detect` does it if nothing did before. A graph prepares it when it is built."""

    def __init__(
        self,
        cfg=None,
        weights=None,
        names=None,
        input_size=416,
        min_confidence=0.25,
        nms=0.4,
        detect_bounding_box=True,
    ):
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as e:
            raise ImportError("YoloDetector needs OpenCV: pip install opencv-python-headless") from e
        self.files = {
            "cfg": cfg or YOLOV4_TINY["cfg"],
            "weights": weights or YOLOV4_TINY["weights"],
            "names": names or YOLOV4_TINY["names"],
        }
        self.input_size = input_size
        self.min_confidence = min_confidence
        self.nms = nms
        self.detect_bounding_box = bool(detect_bounding_box)
        self._model = None
        self._labels = None
        self._lock = threading.Lock()

    def _path(self, key):
        value = self.files[key]
        return _fetch(value, cache_dir()) if "://" in value else value

    @property
    def labels(self):
        """The class names the model knows."""
        if self._labels is None:
            with open(self._path("names")) as f:
                self._labels = [line.strip() for line in f if line.strip()]
        return self._labels

    def prepare(self):
        """Downloads (once) and loads the model now. Idempotent and thread-safe; detect() does
        it on first use if nothing did before, and a graph does it when it is built."""
        self.load()

    def load(self):
        """Downloads (once) and loads the model; returns it. detect() calls it when needed."""
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                import cv2

                net = cv2.dnn.readNetFromDarknet(self._path("cfg"), self._path("weights"))
                model = cv2.dnn_DetectionModel(net)
                model.setInputParams(size=(self.input_size, self.input_size), scale=1.0 / 255, swapRB=True)
                self._model = model
                self.labels  # noqa: B018 - load the names too
        return self._model

    def detect_frame(self, image):
        """[(label, confidence, [x, y, w, h])] for one PIL image."""
        import numpy as np

        model = self.load()
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        class_ids, scores, boxes = model.detect(bgr, self.min_confidence, self.nms)
        out = []
        for cid, score, box in zip(np.array(class_ids).flatten(), np.array(scores).flatten(), boxes, strict=False):
            label = self.labels[int(cid)] if 0 <= int(cid) < len(self.labels) else str(int(cid))
            out.append((label, float(score), [int(v) for v in box]))
        return out

    def detect(self, clip, query):
        targets = list(query.targets)
        unknown = [t for t in targets if t not in self.labels]
        if unknown:
            raise ValueError("YOLO doesn't know %s; it knows: %s" % (unknown, ", ".join(self.labels)))
        best = {t: 0.0 for t in targets}
        boxes = []
        times = clip.times or [0.0] * len(clip.frames)
        for frame, t in zip(clip.frames, times, strict=False):
            for label, conf, box in self.detect_frame(frame):
                if label in best:
                    best[label] = max(best[label], conf)
                    if self.detect_bounding_box:
                        boxes.append({"label": label, "confidence": round(conf, 4), "box": box, "time": t})
        p = max(best.values(), default=0.0)
        probs = {k: round(v, 4) for k, v in best.items()}
        probs["nothing"] = round(1 - p, 4)
        return DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities=probs,
            targets=targets,
            answers={"boxes": boxes} if self.detect_bounding_box else {},
            duration_s=clip.duration_s,
            frame_times_s=list(times),
            segment=clip,
            detect_bounding_box=self.detect_bounding_box,
        )
