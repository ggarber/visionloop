# Detection

The `DetectionNode` decides, for every segment, which of a set of labels appear in it. It's the cheap filter that runs on everything. The deciding is done by a `Detector`:

| detector | runs | install | good for |
|---|---|---|---|
| [`LayaDetector`](#layadetector) | locally (GPU, Apple Silicon or CPU) | `visionloop` | open-ended labels described in words |
| [`TevDetector`](#tevdetector) | locally (Tev1-4B-experimental) or via API | `visionloop` | open-ended labels via structured choice |
| [`YoloDetector`](#yolodetector) | locally, on a CPU or a Raspberry Pi | `visionloop` | the 80 COCO classes (person, car, dog, ...), with boxes |
| [`JevDetector`](#jevdetector) | the Jev `/v1/systemone` API (or Laya server) | `visionloop` | open-ended labels, no GPU |
| [`OpenAIDetector`](#openaidetector) | the OpenAI API (or a compatible server) | `visionloop` | open-ended labels, no GPU |
| [your own](#your-own-detector) | anywhere | | anything else |

## Loading

Detector constructors load nothing. A detector with a model loads it in **`prepare()`**: the `DetectionNode` calls it when their graph is built (`Graph(..., prepare=True)`, the default; see [Preparing the models](concepts.md#preparing-the-models)), and the first `detect` does it if nothing did before. It's idempotent and thread-safe, so a detector shared by two nodes is loaded once. `YoloDetector` downloads its model then (once), `LayaDetector` loads Laya, `OpenAIDetector` has nothing to load.

## Query

`Query(criteria, targets, threshold=0.8, instructions=...)`:

- `criteria`: `{label: description}`, including a `"nothing"` label;
- `targets`: the labels that count;
- a clip is `detected` when P(any target) ≥ `threshold`.

## DetectionNode

`DetectionNode(detector=None, query=None, *, threshold=None, fps=2.0, max_count=32, max_px=512, name=None, detect_bounding_box=True)` handles every `MediaSegment` and answers one question: which of the query's labels are in it? (`detector` is first for consistency with `VisionNode(model, ...)` and `AgentNode(model, ...)`; as a shorthand, `DetectionNode(["person"])` uses `YoloDetector()`.)

```python
DetectionNode(YoloDetector(), ["person", "dog"])              # YOLO on CPU
DetectionNode(["person", "dog"], threshold=0.6)               # shorthand: defaults to YoloDetector()
DetectionNode(LayaDetector(), "person")                       # any Detector
DetectionNode(OpenAIDetector(), Query(criteria={"person": "a person carrying a package", "nothing": "anything else"},
                                      targets=["person"]))    # labels described in words
DetectionNode(MotionDetector(), ["movement"], threshold=0.3)  # your own detector
```

- **`detector`** is `YoloDetector()` by default, or any `Detector`. It is built here and loaded when the graph is built (or on first use).
- **`query`** is what to look for: a [`Query`](#query), or object names (a list, or one comma-separated string). Each name becomes a label and a target, with a threshold of 0.5. With YOLO the names are COCO classes; for Laya and OpenAI a `Query` lets you describe each label and add a `"nothing"` one.
- **`threshold`**, when given, replaces the query's: a segment is `detected` when P(any target) ≥ `threshold`.
- **It decodes the segment** (`await segment.decode(fps, max_count, max_px)`, shared with any node asking for the same options) and runs the detector, then publishes the `DetectionResult` with `segment` set to the decoded `MediaSegment` (with `.frames`) so a `VisionNode` can describe the same frames. Timings: `queued_s`, `decode_s`, `detect_s`. A segment that can't be decoded becomes an `Error`.
- **The same node runs on either side** of a [transport](transport.md): right after a `MediaSource` on a camera it decides what the `TransportNode` sends; right after a `TransportNode` on a server it detects in what arrives.
- **`name`** names the node, e.g. when a graph has two.

## YoloDetector

`YoloDetector(cfg=None, weights=None, names=None, input_size=416, min_confidence=0.25, nms=0.4)` runs YOLO with **OpenCV's DNN module**: no PyTorch, so it runs on a CPU or a Raspberry Pi.

- **The default model** is YOLOv4-tiny trained on the 80 **COCO** classes: person, bicycle, car, dog, cat, bird, and so on. It is downloaded once, by `prepare()` (when the graph is built) or the first `detect`, into `~/.cache/visionloop/yolo`; `VISIONLOOP_CACHE` changes the folder. `detector.labels` lists the classes.
- **Probabilities:** P(label) is the highest confidence of that label in any frame. P("nothing") is 1 minus the highest target's.
- **Boxes:** `answers["boxes"]` lists every target box as `{label, confidence, box: [x, y, w, h], time}`.
- **Any Darknet YOLO model** works: pass its `cfg`, `weights` and class `names`, as paths or URLs.
- Asking for a class the model doesn't know raises an error that lists the ones it knows.

## LayaDetector

`LayaDetector(vegaml=True, device="", frames=9, cell_px=512)` runs [Laya](https://pypi.org/project/laya/) in-process.

- `LayaDetector()` loads nothing; `prepare()` (when the graph is built) or the first `detect` loads Laya onto the device.
- It tiles evenly spaced frames into **one contact sheet** and asks a `choice` question. Laya's own `predict(video=...)` answers from the speech transcript when a clip has speech, which would answer "is a person visible?" from audio.
- On the multimodal reader, yes/no questions returned ~1.0 for every clip, so it uses `choice` questions.

## OpenAIDetector

`OpenAIDetector(model="gpt-4.1-mini", api_key=None, base_url=None, frames=9, cell_px=384, detail="auto", timeout_s=60, system_prompt=..., max_new_tokens=200)` asks an OpenAI vision model the same question Laya gets.

- **What it sends:** `frames` evenly spaced frames tiled into **one contact sheet** of `cell_px` cells (like Laya), as one image, with the query's `instructions` and each label with its description (`criteria`). The system prompt says the frames are in time order and asks for a probability per option.
- **What it asks for:** JSON with a probability for every label, enforced with a strict JSON schema (`response_format`): `{"person": 0.8, "nothing": 0.2}`.
- **What it returns:** a `DetectionResult` like `LayaDetector`'s, with its `segment`: `label_probabilities` (clamped to 0-1 and normalized to sum to 1; a missing label is 0), `targets`, and `detected` when P(any target) ≥ the query's `threshold`. `answers` has the probabilities under `"subject"`, the model and the token stats.
- **Credentials:** as for [`OpenAIModel`](models.md#credentials): `api_key` and `base_url` win, then `OPENAI_API_KEY` and `OPENAI_BASE_URL`. Or pass an `OpenAIModel` as `model` to share its credentials and settings: `OpenAIDetector(OpenAIModel("gpt-4.1"))`.
- A server behind `base_url` must support `response_format` with a JSON schema.

## TevDetector

`TevDetector(model="togethercomputer/Tev1-4B-experimental", *, device="", api_key=None, base_url=None, frames=9, cell_px=384, ...)` runs Tev1 locally via `HostedModel` (no API key), or against an OpenAI-compatible server when `api_key` / `base_url` or an `OpenAIModel` is passed. It tiles `frames` into a contact sheet, asks a structured choice question, and maps the returned option letter back to the query's label.

## JevDetector

`JevDetector(api_key=None, base_url=None, model=None, frames=9, cell_px=384, timeout_s=60)` calls TypeSafe's Jev `/v1/systemone` API (or a compatible `laya.serve` server) using `JEV_API_KEY` and `JEV_BASE_URL` (default `https://api.jev.ai`).

## Your own detector

Subclass `Detector` and implement `detect(segment, query)`. It gets a decoded `MediaSegment` (`.frames`, `.times`, `.duration_s`, `.fps`) and the `Query`, and returns a `DetectionResult`:

- give every label you were asked about a probability in `label_probabilities` (the `criteria`, or at least the `targets`);
- set `detected` to P(any target) ≥ `query.threshold`, and `probability` to that P;
- put anything else the detector produced in `answers`;
- pass `segment=segment`. It's optional: the `DetectionNode` always sets `segment` to the segment it decoded before it publishes, so every published `DetectionResult` points at its segment (and a `VisionResult` at the same one).

It runs on the graph's thread, one clip at a time, so it needs no locks; blocking calls (a model, an HTTP request) are fine. If it has a model to load, keep the constructor cheap and load it in `prepare()` (idempotent), and call that from `detect` too.


```python
from PIL import ImageStat
from visionloop import DetectionResult
from visionloop.detection import Detector

class BrightnessDetector(Detector):
    def detect(self, clip, query):
        p = sum(ImageStat.Stat(f.convert("L")).mean[0] for f in clip.frames) / len(clip.frames) / 255
        return DetectionResult(detected=p >= query.threshold, probability=p,
                         label_probabilities={"bright": p, "nothing": 1 - p},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s,
                         segment=clip)
```

Plug it in like any other: `DetectionNode(BrightnessDetector(), ["bright"])`, `DetectionNode(BrightnessDetector(), Query(criteria={}, targets=["bright"], threshold=0.5))`, or the [default client](client.md)'s `detector=`.
