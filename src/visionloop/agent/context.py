"""What the segments of one stream produced, as lines of text for the AgentNode's model.

Each window gets one line per kind of observation, in media-time order, marked with an XML tag
that carries its time range (mm:ss into the video) and mode, so the model can tell what an object
detector found from what a vision model described:
  <detection start="00:00" end="00:10" mode="batch">person (p=0.93)</detection>
  <perception start="00:00" end="00:10" mode="batch">One person in a dark jacket walks to the door ...</perception>
  <detection start="00:10" end="00:20" mode="batch">nothing detected (p=0.08)</detection>
  <error start="00:24" end="00:28" mode="realtime">could not decode: ...</error>

`add(segment, text, kind)` sets one kind of a window ("detection", "perception", "error", or the
default "observation" for anything else), replacing that kind's earlier text; the window's other
kinds stay. Tags are written in a fixed order: detection, perception, error, observation.

Compaction keeps a long recording's context small. The algorithm is deliberately simple and kept
here so it can be improved on its own: when `compact_at` segment lines have piled up, the
newest `keep_recent` are kept as they are, and the older ones are folded, together with
the previous summary, into one summary by a short model call (`summarize`). The summary is then the
first line:
  <summary start="00:00" end="01:20">One adult in a purple hoodie and glasses sat at the table ...</summary>

`history()` is everything the context ever held, uncompacted: every window's lines (their latest
version, one string per window, newline-separated), including those since folded into a summary,
and each compaction, in the order they happened.
"""

import asyncio
import html
import logging
import re
import threading
import time

from ..data import fmt_time

log = logging.getLogger(__name__)

KINDS = ("detection", "perception", "error", "observation")  # the order a window's lines are written in


def _escape(text):
    """One line of text, safe inside a tag: whatever the model wrote can't open or close one."""
    return " ".join(str(text).split()).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def tag(kind, start_s, end_s, text, mode=None):
    """<kind start="mm:ss" end="mm:ss" mode="...">text</kind>"""
    attrs = 'start="%s" end="%s"' % (fmt_time(start_s), fmt_time(end_s))
    if mode:
        attrs += ' mode="%s"' % mode
    return "<%s %s>%s</%s>" % (kind, attrs, _escape(text), kind)


_TAG_RE = re.compile(r"<[^>]+>")


def strip_tags(text):
    """Strip XML tags and unescape entities so embeddings aren't diluted by tag syntax."""
    return html.unescape(_TAG_RE.sub("", text))


class Context:
    def __init__(self, summarize=None, compact_at=30, keep_recent=10, *, background_compact=False):
        """`summarize(previous_summary or None, [lines]) -> str` folds old lines into a summary;
        without it the context is never compacted. Set `background_compact=True` to run
        compaction in a daemon thread so `add()` never stalls the caller."""
        self._lines = {}  # window index -> its lines (one string, newline-separated), not summarized yet
        self._parts = {}  # window index -> {kind: text}
        self._spans = {}  # window index -> (start_s, end_s)
        self._lock = threading.Lock()
        self._compacting = threading.Lock()  # one compaction at a time
        self.summarize = summarize
        self.compact_at = compact_at
        self.keep_recent = keep_recent
        self.background_compact = background_compact
        self.summary = None  # text of the summary of the compacted windows, or None
        self.summary_span = None  # (start_s, end_s) of the media it covers
        self.compactions = []  # {"lines", "seconds", "error"} per compaction, for the timings
        self._history = []  # every line and compaction, in order (see history())
        self._history_at = {}  # window index -> its line entry in _history

    def add(self, segment, text, kind="observation"):
        """Sets the `kind` line of `segment` (data.MediaSegment), replacing that kind's earlier
        text. Returns the window's lines (newline-separated)."""
        if kind not in KINDS:
            raise ValueError("kind must be one of %s" % ", ".join(KINDS))
        end_s = segment.end_s if segment.end_s is not None else segment.start_s
        with self._lock:
            parts = self._parts.setdefault(segment.index, {})
            parts[kind] = text
            line = "\n".join(tag(k, segment.start_s, end_s, parts[k], segment.mode) for k in KINDS if k in parts)
            self._lines[segment.index] = line
            self._spans[segment.index] = (segment.start_s, end_s)
            entry = self._history_at.get(segment.index)
            if entry is None:
                entry = self._history_at[segment.index] = {"type": "line", "window": segment.index}
                self._history.append(entry)
            entry.update(start_s=segment.start_s, end_s=end_s, text=line)
            due = self.summarize is not None and len(self._lines) >= self.compact_at
        if due:
            if self.background_compact:
                threading.Thread(target=self.compact, daemon=True).start()
            else:
                self.compact()
        return line

    async def acompact(self):
        """Run `compact()` in a worker thread without blocking the event loop."""
        await asyncio.to_thread(self.compact)

    def compact(self):
        """Folds all but the newest `keep_recent` lines into the summary. Runs on the calling
        (worker) thread; skipped if another compaction is already running."""
        if not self._compacting.acquire(blocking=False):
            return
        try:
            with self._lock:
                old = sorted(self._lines)[: max(0, len(self._lines) - self.keep_recent)]
                lines = [self._lines[i] for i in old]
                previous = self.summary
            if not old:
                return
            started = time.monotonic()
            try:
                summary = " ".join(str(self.summarize(previous, lines)).split())
            except Exception as e:  # keep the lines: nothing is lost, the next add retries
                log.warning("Context compaction of %d lines failed: %s: %s", len(lines), type(e).__name__, e)
                error = "%s: %s" % (type(e).__name__, e)
                self.compactions.append(
                    {"lines": len(lines), "seconds": round(time.monotonic() - started, 2), "error": error}
                )
                with self._lock:
                    self._history.append(
                        {
                            "type": "compaction",
                            "windows": list(old),
                            "summary": None,
                            "start_s": None,
                            "end_s": None,
                            "error": error,
                        }
                    )
                return
            if not summary:
                return
            with self._lock:
                spans = [self._spans[i] for i in old]
                start = min(s for s, _ in spans)
                end = max(e for _, e in spans)
                if self.summary_span is not None:
                    start = min(start, self.summary_span[0])
                    end = max(end, self.summary_span[1])
                for i in old:
                    del self._lines[i]
                    del self._spans[i]
                    self._parts.pop(i, None)
                self.summary, self.summary_span = summary, (start, end)
                self._history.append(
                    {
                        "type": "compaction",
                        "windows": list(old),
                        "summary": summary,
                        "start_s": start,
                        "end_s": end,
                        "error": None,
                    }
                )
            seconds = round(time.monotonic() - started, 2)
            self.compactions.append({"lines": len(lines), "seconds": seconds, "error": None})
            log.info(
                "Context compacted: %d lines into a summary of %s-%s (%.2fs)",
                len(lines),
                fmt_time(start),
                fmt_time(end),
                seconds,
            )
        finally:
            self._compacting.release()

    def lines(self):
        """Every line, in time order: the summary (if any), then each window's tagged lines."""
        with self._lock:
            out = [line for i in sorted(self._lines) for line in self._lines[i].split("\n")]
            if self.summary is not None:
                out.insert(0, tag("summary", self.summary_span[0], self.summary_span[1], self.summary))
            return out

    def history(self):
        """Everything the context ever held, uncompacted, in the order it happened. A list of copies of:

        - `{"type": "line", "window", "start_s", "end_s", "text"}`: a window's lines (their latest
          version, newline-separated tags), kept even after they were folded into a summary.
        - `{"type": "compaction", "windows", "summary", "start_s", "end_s", "error"}`: a compaction
          that folded those windows (and the previous summary) into `summary`, covering
          start_s-end_s. If it failed, `summary` is None and `error` says why (the lines were kept)."""
        with self._lock:
            return [dict(e, windows=list(e["windows"])) if "windows" in e else dict(e) for e in self._history]

    def text(self):
        return "\n".join(self.lines())

    def plain_text(self):
        """The context lines without XML tag markup, suitable for semantic search queries."""
        return "\n".join(strip_tags(line) for line in self.lines())

    def __len__(self):
        """Windows not summarized yet, plus 1 for the summary."""
        with self._lock:
            return len(self._lines) + (1 if self.summary is not None else 0)


def llm_summarizer(model, system_prompt, max_new_tokens=200):
    """A `summarize` function backed by a models.Model: one short call, thinking off."""

    def summarize(previous, lines):
        parts = []
        if previous:
            parts.append("Summary of the earlier video:\n" + previous)
        parts.append("Later observations, in time order:\n" + "\n".join(lines))
        text, _ = model.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            max_new_tokens=max_new_tokens,
            thinking=False,
        )
        return text

    return summarize
