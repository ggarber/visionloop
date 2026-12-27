"""Notifications: one Notifier per video throttles what an agent sends, then fans it out to channels.

Throttling is the same for every channel: at most `max_per_video` notifications, and each must
differ from those already sent (by `similarity`, 0-1 on the normalized text, below `max_similarity`).
A throttled notification reaches no channel; `send` says why, so a model can read it.
"""

import difflib
import logging
import re
import threading
import time

log = logging.getLogger(__name__)


def similarity(a, b):
    norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))  # noqa: E731
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


class Channel:
    name = "channel"

    def send(self, notification):
        """`notification` = {severity, message, index, ts}. Returns {"delivered": bool, ...}."""
        raise NotImplementedError


class WebhookChannel(Channel):
    """POSTs the notification as JSON, plus `extra` fields, to `url`."""

    name = "webhook"

    def __init__(self, url, extra=None, timeout_s=10):
        self.url, self.extra, self.timeout_s = url, extra or {}, timeout_s

    def send(self, notification):
        import httpx

        try:
            resp = httpx.post(self.url, json={**self.extra, **notification}, timeout=self.timeout_s)
            return {"delivered": resp.is_success, "status": resp.status_code}
        except httpx.HTTPError as e:
            return {"delivered": False, "error": str(e)}


class CallbackChannel(Channel):
    """Hands the notification to a function, e.g. one that sends an event to the connected client."""

    def __init__(self, fn, name="callback"):
        self.fn, self.name = fn, name

    def send(self, notification):
        result = self.fn(notification)
        return result if isinstance(result, dict) else {"delivered": True}


class Notifier:
    def __init__(self, channels, max_per_video=3, max_similarity=0.8):
        self.channels = list(channels)
        self.max_per_video = max_per_video
        self.max_similarity = max_similarity
        self.sent = []  # messages that passed the throttle
        self._lock = threading.Lock()

    def throttle_reason(self, message):
        if len(self.sent) >= self.max_per_video:
            return "limit of %d notifications per video reached" % self.max_per_video
        for previous in self.sent:
            if similarity(message, previous) >= self.max_similarity:
                return "same content as an earlier notification for this video: %r" % previous[:200]
        return None

    def send(self, severity, message):
        message = " ".join(str(message).split())
        with self._lock:
            reason = self.throttle_reason(message) if message else "empty message"
            if reason is None:
                self.sent.append(message)
                index = len(self.sent)
        if reason:
            log.info("Notification throttled (%s): %s", reason, message[:200])
            return {"delivered": False, "throttled": reason}
        notification = {"severity": severity, "message": message, "index": index, "ts": time.time()}
        results = []
        for channel in self.channels:
            try:
                r = channel.send(notification)
            except Exception as e:  # one broken channel mustn't stop the others
                log.exception("Notification channel %s failed", channel.name)
                r = {"delivered": False, "error": "%s: %s" % (type(e).__name__, e)}
            results.append({"channel": channel.name, **r})
        log.warning(
            "NOTIFY %d/%d [%s] %s -> %s",
            index,
            self.max_per_video,
            severity,
            message[:200],
            [(r["channel"], r.get("delivered")) for r in results],
        )
        return {
            "delivered": any(r.get("delivered") for r in results),
            "notification": index,
            "remaining": self.max_per_video - index,
            "channels": results,
        }
