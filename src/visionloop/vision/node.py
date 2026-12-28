import asyncio
import logging
import time

from ..data import DetectionResult, MediaSegment, VisionResult, fmt_time
from ..graph import Node, prepare
from ..utils import SkipIfBusy

log = logging.getLogger(__name__)

# The user message the VisionNode sends with the frames by default: where the clip is in the recording
# and what the detector found. What to describe is the system prompt, the one prompt you write.
PROMPT_TEMPLATE = "{segment}An object detector checked this clip:\n{detection_summary}"
SEGMENT_TEMPLATE = "This clip is {start}-{end} of a longer recording ({mode_hint}).\n"
MODE_HINTS = {"batch": "recorded earlier, not live", "realtime": "live video"}
OVERLAP_GAP_S = 0.5  # the most a segment may start after the previous one ends and still overlap it


def _seg_end(seg):
    if seg is None:
        return None
    return seg.end_s if seg.end_s is not None else seg.start_s + seg.duration_s


def _group_summary(group, total_s):
    detected = [d for d in group if d.detected]
    if not detected:
        return group[0].summary()
    best = {}
    for d in detected:
        for p, label in d._top():
            if p >= 0.05 and p > best.get(label, 0.0):
                best[label] = p
    if not best:
        return detected[0].summary()
    ranked = sorted(((p, label) for label, p in best.items()), reverse=True)
    parts = ", ".join("%s (p=%.2f)" % (label, p) for p, label in ranked)
    return "Detected in a %.1fs clip: %s." % (total_s, parts)


def _segment_name(seg):
    if seg is None:
        return "?"
    end = seg.end_s if seg.end_s is not None else seg.start_s
    return "#%d (%s-%s)" % (seg.index, fmt_time(seg.start_s), fmt_time(end))


class VisionNode(Node):
    """DetectionResult -> VisionResult: a Model (visionloop.models) describes the clip, through
    `model.describe`. With `only_detected` (the default) it only runs when the detector found
    something. The VisionResult's `segment` is the DetectionResult's (the same object).

    In the background: the description runs in a worker thread (`asyncio.to_thread`), tracked by
    the graph (Node.track), and the handler returns at once, so detection and the AgentNode keep up
    with live video. The VisionResult is published when the description is done (queued, so it may
    come after later segments' detections). `End` waits for descriptions in progress, so the
    AgentNode's answer includes the last one.

    Skipping: with `skip_if_busy` (the default), a detected segment that arrives while the previous
    description is still in progress is skipped, with a warning naming both segments: it keeps its
    detection, but gets no description. `throttle` (a visionloop.utils.Throttle, e.g.
    MinInterval(5)) replaces that rule; skip_if_busy=False and no throttle describes every detected
    segment (still in the background; with a HostedModel they take turns on the GPU).

    Prompts: one, `system_prompt`, which says what to describe and how. Like Pipecat's LLM step
    (one `system_instruction`; the rest comes from the context), the user message is built from the
    clip: the frames, then `prompt_template` filled with {segment} (`segment_template` filled with
    the segment's {start}, {end} and {mode_hint} from `mode_hints`) and {detection_summary}. The
    three templates are keyword-only advanced settings (defaults PROMPT_TEMPLATE, SEGMENT_TEMPLATE,
    MODE_HINTS). The prompt is read when a segment arrives, so changing `system_prompt` applies from
    the next segment on. `max_new_tokens` is a number or {mode: number}. Timings: vision_s,
    vision_tokens (and vision_overlap_s). `skipped` counts the skipped segments.

    Overlap: with `overlap_s` > 0, each description also gets the last `overlap_s` seconds of the
    segment before it (its frames first, then the segment's own), so an action cut by a segment
    boundary is seen whole in one clip; {start} in the prompt moves back by the overlap. The
    previous segment counts whether or not it was detected, described or skipped, as long as it
    ends where this one starts (within `OVERLAP_GAP_S`). `max_frames` caps the frames of both."""

    def __init__(
        self,
        model,
        system_prompt,
        *,
        prompt_template=PROMPT_TEMPLATE,
        segment_template=SEGMENT_TEMPLATE,
        mode_hints=None,
        max_new_tokens=200,
        max_frames=32,
        max_px=448,
        only_detected=True,
        skip_if_busy=True,
        throttle=None,
        overlap_s=0.0,
        window_s=0.0,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template
        self.segment_template = segment_template
        self.mode_hints = mode_hints or MODE_HINTS
        self.max_new_tokens = max_new_tokens
        self.max_frames = max_frames
        self.max_px = max_px
        self.only_detected = only_detected
        self.throttle = throttle if throttle is not None else (SkipIfBusy() if skip_if_busy else None)
        self.skipped = 0
        self.overlap_s = max(0.0, float(overlap_s or 0.0))
        self.window_s = max(0.0, float(window_s or 0.0))
        self._history = []  # recent contiguous DetectionResults with decoded frames, for overlap
        self._pending = []  # DetectionResults buffered for the current window_s group

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)

    def prepare(self):
        """The model downloads and loads now (Graph(..., prepare=True))."""
        prepare(self.model)

    def _record_history(self, detection):
        if not self.overlap_s:
            return
        seg = detection.segment
        if seg is None or not seg.frames:
            return
        if self._history:
            prev_end = _seg_end(self._history[-1].segment)
            if prev_end is None or not (0 <= seg.start_s - prev_end <= OVERLAP_GAP_S):
                self._history.clear()
        self._history.append(detection)
        end = _seg_end(seg)
        if end is not None:
            cutoff = end - self.overlap_s - OVERLAP_GAP_S
            while len(self._history) > 1 and (_seg_end(self._history[0].segment) or 0.0) <= cutoff:
                self._history.pop(0)

    def flush(self):
        if self._pending:
            self._flush_pending()

    def on_detection(self, detection):
        if not self.enabled:
            return
        seg = detection.segment
        if self.window_s <= 0:
            history = list(self._history)
            self._record_history(detection)
            if self.only_detected and not detection.detected:
                return
            if seg is None or not seg.frames:
                raise ValueError("VisionNode needs the DetectionResult's decoded MediaSegment (frames)")
            self._describe_group([detection], history)
            return

        if self._pending:
            prev_seg = self._pending[-1].segment
            prev_end = _seg_end(prev_seg)
            contiguous = (
                seg is not None
                and seg.mode == prev_seg.mode
                and prev_end is not None
                and 0 <= seg.start_s - prev_end <= OVERLAP_GAP_S
            )
            if not contiguous:
                self._flush_pending()

        if not self._pending:
            if self.only_detected and not detection.detected:
                self._record_history(detection)
                return
            if seg is None or not seg.frames:
                raise ValueError("VisionNode needs the DetectionResult's decoded MediaSegment (frames)")
            self._pending.append(detection)
        else:
            if seg is None or not seg.frames:
                self._flush_pending()
                raise ValueError("VisionNode needs the DetectionResult's decoded MediaSegment (frames)")
            self._pending.append(detection)

        span = _seg_end(self._pending[-1].segment) - self._pending[0].segment.start_s
        if span >= self.window_s - 0.05:
            self._flush_pending()

    def _flush_pending(self):
        group = self._pending
        self._pending = []
        history = list(self._history)
        for d in group:
            self._record_history(d)
        self._describe_group(group, history)

    def _describe_group(self, group, history):
        if len(group) == 1:
            detection = group[0]
            seg = detection.segment
            total_s = seg.duration_s
            detection_summary = detection.summary()
        else:
            first_seg = group[0].segment
            last_seg = group[-1].segment
            total_s = sum(d.segment.duration_s for d in group)
            seg = MediaSegment(
                first_seg.index,
                first_seg.mode,
                first_seg.start_s,
                _seg_end(last_seg),
                duration_s=total_s,
            )
            detected_items = [d for d in group if d.detected]
            detection = max(detected_items, key=lambda d: d.probability) if detected_items else group[0]
            detection_summary = _group_summary(group, total_s)

        if self.throttle is not None and not self.throttle.acquire(seg):
            self.skipped += 1
            busy = self.throttle.blocked_by
            if isinstance(self.throttle, SkipIfBusy):
                why = "still describing segment %s" % _segment_name(busy)
            else:
                why = "throttled by %r (last described: segment %s)" % (self.throttle, _segment_name(busy))
            log.warning("VisionNode skipped segment %s: %s", _segment_name(seg), why)
            return
        try:
            frames, overlap = self._frames(group, history)
            frames = [f.copy() for f in frames]
            for f in frames:
                f.thumbnail((self.max_px, self.max_px))
            seconds = total_s + overlap
            fps = len(frames) / seconds if seconds > 0 else 1.0
            if overlap:
                seg.timings["vision_overlap_s"] = round(overlap, 2)
            max_new = self.max_new_tokens
            end = _seg_end(seg)
            segment = self.segment_template.format(
                start=fmt_time(max(0.0, seg.start_s - overlap)),
                end=fmt_time(end),
                mode_hint=self.mode_hints.get(seg.mode, seg.mode),
            )
            if isinstance(max_new, dict):
                max_new = max_new.get(seg.mode, max(max_new.values()))
            prompt = self.prompt_template.format(segment=segment, detection_summary=detection_summary)
        except BaseException:
            if self.throttle is not None:
                self.throttle.release()
            raise
        self.track(self._describe(detection, seg, frames, fps, self.system_prompt, prompt, max_new), detection)

    def _frames(self, group, history):
        """(frames, overlap seconds): the group's frames, after up to `overlap_s` seconds of
        contiguous preceding frames; at most `max_frames`, evenly spaced."""
        tail, overlap = [], 0.0
        first_seg = group[0].segment
        if self.overlap_s and history:
            want_start = max(0.0, first_seg.start_s - self.overlap_s)
            next_start = first_seg.start_s
            pieces = []
            for prev in reversed(history):
                prev_seg = prev.segment
                prev_end = _seg_end(prev_seg)
                if prev_end is None or not (0 <= next_start - prev_end <= OVERLAP_GAP_S):
                    break
                cut = want_start - prev_seg.start_s
                selected = [f for f, t in zip(prev_seg.frames, prev_seg.times, strict=False) if t >= cut]
                if selected:
                    pieces.append(selected)
                    overlap = first_seg.start_s - max(want_start, prev_seg.start_s)
                next_start = prev_seg.start_s
                if prev_seg.start_s <= want_start:
                    break
            for p in reversed(pieces):
                tail.extend(p)
        frames = tail + [f for d in group for f in d.segment.frames]
        if len(frames) > self.max_frames:
            idx = [int((i + 0.5) * len(frames) / self.max_frames) for i in range(self.max_frames)]
            frames = [frames[i] for i in idx]
        return frames, overlap

    async def _describe(self, detection, seg, frames, fps, system_prompt, prompt, max_new):
        """In the background: the model describes the frames on a worker thread, then the
        VisionResult is published (queued)."""
        started = time.monotonic()
        try:
            text, stats = await asyncio.to_thread(
                self.model.describe, frames, fps, system_prompt, prompt, max_new_tokens=max_new
            )
        finally:
            if self.throttle is not None:
                self.throttle.release()
        seg.timings["vision_s"] = round(time.monotonic() - started, 2)
        seg.timings["vision_tokens"] = stats
        log.info(
            "Description of segment %s (%.2fs, %d frames): %s",
            _segment_name(seg),
            time.monotonic() - started,
            len(frames),
            text[:200],
        )
        self.publish(VisionResult(text, seg, detection))
