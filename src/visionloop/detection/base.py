from dataclasses import dataclass, field


@dataclass
class Query:
    """What to look for. `criteria` = {label: description}, including a "nothing" label; a clip is
    `detected` when P(any of `targets`) >= `threshold`."""
    criteria: dict
    targets: list
    threshold: float = 0.8
    instructions: str = "Which of these can be seen in these video frames?"
    extra: dict = field(default_factory=dict)  # detector-specific options


class Detector:
    """Decides which labels appear in a clip. Built in: LayaDetector (local), YoloDetector
    (local, CPU), OpenAIDetector (OpenAI API). To write your own, subclass it and implement
    `detect`: give every label of `query.criteria` (or `query.targets`) a probability in
    `label_probabilities`, and set `detected` to P(any target) >= `query.threshold`. It's called
    on the graph's event loop thread, one clip at a time.

    Loading: the constructor only stores configuration. A detector with a model to download or
    load does it in `prepare()` (the DetectionNode calls it when its graph is built), and on
    its first `detect` if nothing called it before. Make `prepare()` idempotent and thread-safe."""

    def prepare(self):
        """Downloads and loads the model now. Idempotent. No-op by default."""

    def detect(self, clip, query):
        """VideoClip, Query -> data.DetectionResult. Its `segment` may be left out (the built-in
        detectors pass `clip.segment`): the DetectionNode always sets `segment` and `clip` to the
        segment it decoded and its clip before publishing it."""
        raise NotImplementedError
