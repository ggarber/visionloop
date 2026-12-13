# Notifications

Part of the [AgentNode](agent.md): the alerts its [tools](agent.md#tools) send. `visionloop.notify` throttles what an agent sends and fans it out to channels. Tools that alert someone (like a `send_alert` tool) should go through one `Notifier` per video, so the throttle applies to every channel.

```python
from visionloop.notify import CallbackChannel, Notifier, WebhookChannel

notifier = Notifier([WebhookChannel("https://example.com/hook"), CallbackChannel(print, "console")],
                    max_per_video=3, max_similarity=0.8)
result = notifier.send("warning", "Someone is at the door.")
```

- **Throttle:** at most `max_per_video` notifications. Each must differ from those already sent: by `similarity` (0–1, on the normalized text), it must stay below `max_similarity`.
- **Throttled notifications** reach no channel. `send` returns `{"delivered": false, "throttled": "<why>"}`, which a model can read.
- **Delivered notifications** return `{"delivered", "notification", "remaining", "channels": [...]}`. A broken channel doesn't stop the others.
- **Channels:** `WebhookChannel(url, extra=None)` POSTs the notification as JSON. `CallbackChannel(fn, name)` hands it to a function. To add your own, subclass `Channel` and implement `send(notification)`.
