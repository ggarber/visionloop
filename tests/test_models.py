"""OpenAIModel and OpenAIDetector against a fake OpenAI server; VisionNode with a fake Model.
No keys, no network, no GPU. Needs httpx (the "http" extra)."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from PIL import Image

from visionloop import AgentResult, DetectionResult, Graph, MediaSegment, ToolResponse, VisionResult
from visionloop.agent import AgentNode, tool
from visionloop.detection import JevDetector, OpenAIDetector, Query, TevDetector
from visionloop.models import AnthropicModel, GeminiModel, Model, OllamaModel, OpenAIModel
from visionloop.vision import VisionNode

try:
    import httpx  # noqa: F401

    HAVE_HTTPX = True
except ImportError:
    HAVE_HTTPX = False


class FakeOpenAI:
    """A local /v1/chat/completions that records requests and answers with the next reply."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": body,
                    }
                )
                status, reply = fake.replies.pop(0)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d/v1" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": 120, "completion_tokens": 9}}


def frames(n=4, size=(64, 48)):
    return [Image.new("RGB", size, (20 * i, 80, 160)) for i in range(n)]


class CredentialsTest(unittest.TestCase):
    def test_missing_key_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                OpenAIModel()
            with self.assertRaisesRegex(ValueError, "OpenAIDetector needs an API key|OpenAIModel needs"):
                OpenAIDetector()

    def test_constructor_wins_over_environment(self):
        env = {"OPENAI_API_KEY": "env-key", "OPENAI_BASE_URL": "http://env.example/v1/"}
        with mock.patch.dict(os.environ, env, clear=True):
            m = OpenAIModel()
            self.assertEqual((m._key, m.base_url), ("env-key", "http://env.example/v1"))
            m = OpenAIModel(api_key="arg-key", base_url="http://arg.example/v1")
            self.assertEqual((m._key, m.base_url), ("arg-key", "http://arg.example/v1"))
            self.assertNotIn("key", repr(m).replace("api_key", ""))  # repr never shows the key
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}, clear=True):
            self.assertEqual(OpenAIModel().base_url, "https://api.openai.com/v1")


@unittest.skipUnless(HAVE_HTTPX, "needs httpx (the http extra)")
class OpenAIModelTest(unittest.TestCase):
    def setUp(self):
        self.server = None

    def tearDown(self):
        if self.server:
            self.server.close()

    def test_chat_sends_tools_and_parses_tool_calls(self):
        self.server = FakeOpenAI(
            [
                (
                    200,
                    completion(
                        "Alerting.",
                        [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "send_alert", "arguments": '{"message": "person at door"}'},
                            }
                        ],
                    ),
                )
            ]
        )
        model = OpenAIModel("gpt-test", api_key="test-key", base_url=self.server.url)
        tools = [
            {
                "type": "function",
                "function": {"name": "send_alert", "description": "Alert", "parameters": {"type": "object"}},
            }
        ]
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "timeline"},
            # an earlier turn, as the AgentNode writes it: no ids, arguments as a dict
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "no_action", "arguments": {"reason": "x"}}}],
            },
            {"role": "tool", "content": '{"ok": true}'},
        ]
        content, calls, stats = model.chat(messages, tools=tools, max_new_tokens=50)
        self.assertEqual(content, "Alerting.")
        self.assertEqual(calls, [{"id": "call_1", "name": "send_alert", "arguments": {"message": "person at door"}}])
        self.assertEqual((stats["prompt"], stats["new"]), (120, 9))
        req = self.server.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["auth"], "Bearer test-key")
        body = req["body"]
        self.assertEqual((body["model"], body["max_completion_tokens"], body["tools"]), ("gpt-test", 50, tools))
        sent = body["messages"]
        tc = sent[2]["tool_calls"][0]
        self.assertEqual(
            (tc["function"]["name"], json.loads(tc["function"]["arguments"])), ("no_action", {"reason": "x"})
        )
        self.assertEqual(sent[3]["tool_call_id"], tc["id"])  # the tool result answers that call

    def test_describe_sends_frames_as_images(self):
        self.server = FakeOpenAI([(200, completion("A person waves."))])
        model = OpenAIModel(api_key="k", base_url=self.server.url)
        text, _ = model.describe(frames(3), 1.5, "system prompt", "What happens?", max_new_tokens=40)
        self.assertEqual(text, "A person waves.")
        user = self.server.requests[0]["body"]["messages"][1]["content"]
        self.assertEqual([p["type"] for p in user], ["text", "image_url", "image_url", "image_url", "text"])
        self.assertTrue(user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(user[-1]["text"], "What happens?")

    def test_http_error_is_clear_and_hides_the_key(self):
        self.server = FakeOpenAI([(401, {"error": {"message": "Incorrect API key provided"}})])
        model = OpenAIModel(api_key="secret-key-123", base_url=self.server.url)
        with self.assertRaises(RuntimeError) as cm:
            model.generate([{"role": "user", "content": "hi"}])
        self.assertIn("401", str(cm.exception))
        self.assertIn("Incorrect API key", str(cm.exception))
        self.assertNotIn("secret-key-123", str(cm.exception))


@unittest.skipUnless(HAVE_HTTPX, "needs httpx (the http extra)")
class OpenAIDetectorTest(unittest.TestCase):
    QUERY = Query(
        criteria={"person": "a person", "dog": "a dog", "nothing": "none of these"},
        targets=["person", "dog"],
        threshold=0.6,
        instructions="Which of these can be seen?",
    )

    def detect(self, answer):
        server = FakeOpenAI([(200, completion(json.dumps(answer)))])
        try:
            detector = OpenAIDetector("gpt-test", api_key="k", base_url=server.url, frames=4, cell_px=32)
            seg = MediaSegment(
                0, "batch", 0.0, 6.0, frames=frames(6), times=[0, 1, 2, 3, 4, 5], duration_s=6.0, fps=1.0
            )
            return detector.detect(seg, self.QUERY), server.requests[0]["body"]
        finally:
            server.close()

    def test_probabilities_and_threshold(self):
        d, body = self.detect({"person": 0.5, "dog": 0.2, "nothing": 0.3})
        self.assertIsInstance(d, DetectionResult)
        self.assertEqual(d.label_probabilities, {"person": 0.5, "dog": 0.2, "nothing": 0.3})
        self.assertEqual((d.detected, d.probability, d.targets), (True, 0.7, ["person", "dog"]))
        self.assertEqual(d.answers["subject"]["probabilities"], d.label_probabilities)
        schema = body["response_format"]["json_schema"]["schema"]
        self.assertEqual(sorted(schema["required"]), ["dog", "nothing", "person"])
        user = body["messages"][1]["content"]
        self.assertIn("Which of these can be seen?", user[0]["text"])
        self.assertIn("- dog: a dog", user[0]["text"])
        self.assertEqual(user[1]["type"], "image_url")  # one contact sheet

        d, _ = self.detect({"person": 0.1, "dog": 0.1, "nothing": 0.8})
        self.assertEqual((d.detected, d.probability), (False, 0.2))

    def test_normalizes_and_fills_missing_labels(self):
        d, _ = self.detect({"person": 2, "nothing": 2})
        self.assertEqual(d.label_probabilities, {"person": 0.5, "dog": 0.0, "nothing": 0.5})

    def test_shares_an_openai_model(self):
        server = FakeOpenAI([])
        try:
            model = OpenAIModel("gpt-shared", api_key="k", base_url=server.url)
            self.assertIs(OpenAIDetector(model).model, model)
        finally:
            server.close()


class FakeDescriber(Model):
    def __init__(self):
        self.calls = []

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        self.calls.append((messages, video, max_new_tokens))
        return "%d frames at %.1f fps" % (len(video[0]), video[1]), {"prompt": 1, "new": 1, "s": 0.0}


class VisionNodeTest(unittest.TestCase):
    def test_describes_detected_clips_through_the_model(self):
        model = FakeDescriber()
        out = []
        g = Graph(
            [VisionNode(model, "Describe what people do.", max_frames=4, max_new_tokens={"batch": 50, "realtime": 20})]
        )
        g.subscribe(VisionResult, out.append)
        seg = MediaSegment(0, "batch", 0.0, 8.0, frames=frames(8), times=list(range(8)), duration_s=8.0, fps=1.0)
        g.push(DetectionResult(False, 0.1, {"person": 0.1}, ["person"], {}, 8.0, segment=seg))
        g.push(DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, 8.0, segment=seg))
        g.close(5)
        self.assertEqual([v.text for v in out], ["4 frames at 0.5 fps"])  # only the detected one
        messages, _, max_new = model.calls[0]
        # one prompt: the system message; the user message is the video and what is known about the clip
        self.assertEqual(messages[0], {"role": "system", "content": "Describe what people do."})
        self.assertEqual(
            messages[1]["content"],
            [
                {"type": "video"},
                {
                    "type": "text",
                    "text": "This clip is 00:00-00:08 of a longer recording (recorded earlier, not live).\n"
                    "An object detector checked this clip:\nDetected in a 8.0s clip: person (p=0.90).",
                },
            ],
        )
        self.assertEqual(max_new, 50)
        self.assertIn("vision_s", seg.timings)

    def test_custom_templates(self):
        model = FakeDescriber()
        g = Graph(
            [
                VisionNode(
                    model,
                    "Describe.",
                    prompt_template="[{segment}] {detection_summary} Go.",
                    segment_template="{start}-{end} {mode_hint}",
                    mode_hints={"realtime": "LIVE"},
                )
            ]
        )
        seg = MediaSegment(0, "realtime", 4.0, 8.0, frames=frames(4), times=list(range(4)), duration_s=4.0, fps=1.0)
        g.push(DetectionResult(True, 0.9, {"dog": 0.9}, ["dog"], {}, 4.0, segment=seg))
        g.close(5)
        messages = model.calls[0][0]
        self.assertEqual(messages[0]["content"], "Describe.")
        self.assertEqual(
            messages[1]["content"][1]["text"], "[00:04-00:08 LIVE] Detected in a 4.0s clip: dog (p=0.90). Go."
        )


@unittest.skipUnless(HAVE_HTTPX, "needs httpx")
class ProvidersTest(unittest.TestCase):
    def test_ollama_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            m = OllamaModel()
            self.assertEqual(m.base_url, "http://localhost:11434/v1")
            self.assertEqual(m._key, "ollama")
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:9999"}, clear=True):
            self.assertEqual(OllamaModel().base_url, "http://127.0.0.1:9999/v1")

    def test_gemini_describe_and_chat_with_tools(self):
        server = FakeOpenAI(
            [
                (
                    200,
                    {
                        "candidates": [{"content": {"parts": [{"text": "A person walks."}]}}],
                        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4},
                    },
                ),
                (
                    200,
                    {
                        "candidates": [
                            {"content": {"parts": [{"functionCall": {"name": "alert", "args": {"msg": "person"}}}]}}
                        ],
                        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 8},
                    },
                ),
                (
                    200,
                    {
                        "candidates": [{"content": {"parts": [{"text": "Alerted."}]}}],
                        "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 2},
                    },
                ),
            ]
        )
        try:
            model = GeminiModel("gemini-2.5-flash", api_key="g-key", base_url=server.url)
            text, stats = model.describe(frames(2), 1.0, "sys", "Describe", max_new_tokens=64)
            self.assertEqual(text, "A person walks.")
            self.assertEqual(stats["prompt"], 12)
            req0 = server.requests[0]
            self.assertEqual(req0["path"], "/v1/models/gemini-2.5-flash:generateContent")
            self.assertEqual(req0["headers"]["x-goog-api-key"], "g-key")
            self.assertIn("inline_data", req0["body"]["contents"][0]["parts"][1])

            content, calls, _ = model.chat(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
                tools=[{"type": "function", "function": {"name": "alert", "parameters": {"type": "object"}}}],
            )
            self.assertEqual(content, "")
            self.assertEqual(calls[0]["name"], "alert")
            self.assertEqual(calls[0]["arguments"], {"msg": "person"})

            content2, calls2, _ = model.chat(
                [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [calls[0]]},
                    {"role": "tool", "tool_call_id": calls[0]["id"], "name": "alert", "content": '{"ok": true}'},
                ]
            )
            self.assertEqual((content2, calls2), ("Alerted.", []))
            self.assertIn("functionResponse", server.requests[2]["body"]["contents"][2]["parts"][0])
        finally:
            server.close()

    def test_anthropic_describe_and_chat_with_tools(self):
        server = FakeOpenAI(
            [
                (
                    200,
                    {
                        "content": [{"type": "text", "text": "A dog runs."}],
                        "usage": {"input_tokens": 15, "output_tokens": 5},
                    },
                ),
                (
                    200,
                    {
                        "content": [{"type": "tool_use", "id": "tu_1", "name": "alert", "input": {"msg": "dog"}}],
                        "usage": {"input_tokens": 25, "output_tokens": 10},
                    },
                ),
                (
                    200,
                    {
                        "content": [{"type": "text", "text": "Done."}],
                        "usage": {"input_tokens": 35, "output_tokens": 3},
                    },
                ),
            ]
        )
        try:
            model = AnthropicModel("claude-sonnet-4-20250514", api_key="a-key", base_url=server.url)
            text, stats = model.describe(frames(2), 1.0, "sys", "Describe", max_new_tokens=64)
            self.assertEqual(text, "A dog runs.")
            self.assertEqual(stats["prompt"], 15)
            req0 = server.requests[0]
            self.assertEqual(req0["path"], "/v1/messages")
            self.assertEqual(req0["headers"]["x-api-key"], "a-key")
            self.assertEqual(req0["body"]["system"], "sys")
            self.assertEqual(req0["body"]["messages"][0]["content"][1]["type"], "image")

            content, calls, _ = model.chat(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
                tools=[{"type": "function", "function": {"name": "alert", "parameters": {"type": "object"}}}],
            )
            self.assertEqual((content, calls), ("", [{"id": "tu_1", "name": "alert", "arguments": {"msg": "dog"}}]))

            content2, calls2, _ = model.chat(
                [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": "tu_1", "content": '{"ok": true}'},
                ]
            )
            self.assertEqual((content2, calls2), ("Done.", []))
            self.assertEqual(server.requests[2]["body"]["messages"][2]["content"][0]["type"], "tool_result")
        finally:
            server.close()

    def test_jev_detector(self):
        server = FakeOpenAI(
            [
                (
                    200,
                    {
                        "answers": {
                            "subject": {"probabilities": {"person": 0.92, "nothing": 0.08}},
                        }
                    },
                )
            ]
        )
        try:
            det = JevDetector(api_key="jev-key", base_url=server.url.removesuffix("/v1"), frames=4)
            clip = MediaSegment(0, "batch", 0.0, 4.0, frames=frames(4), times=[0, 1, 2, 3], duration_s=4.0, fps=1.0)
            q = Query(criteria={"person": "person", "nothing": "none"}, targets=["person"], threshold=0.5)
            res = det.detect(clip, q)
            self.assertTrue(res.detected)
            self.assertEqual(res.probability, 0.92)
            self.assertEqual(server.requests[0]["path"], "/v1/systemone")
            self.assertEqual(server.requests[0]["auth"], "Bearer jev-key")
        finally:
            server.close()

    def test_tev_detector_with_fake_model(self):
        class FakeTev(Model):
            def describe(self, frames, fps, system, prompt, max_new_tokens=200):
                return "A", {"prompt": 10, "new": 1, "s": 0.1}

        det = TevDetector(FakeTev(), frames=4)
        clip = MediaSegment(0, "batch", 0.0, 4.0, frames=frames(4), times=[0, 1, 2, 3], duration_s=4.0, fps=1.0)
        q = Query(criteria={"person": "person", "nothing": "none"}, targets=["person"], threshold=0.5)
        res = det.detect(clip, q)
        self.assertTrue(res.detected)
        self.assertEqual(res.label_probabilities, {"person": 1.0, "nothing": 0.0})
        self.assertEqual(res.answers["subject"]["choice"], "person")

    def test_jev_detector_custom_base_url_without_key(self):
        with mock.patch.dict(os.environ, {"JEV_BASE_URL": "http://localhost:8000"}, clear=True):
            det = JevDetector()
            self.assertEqual(det.base_url, "http://localhost:8000")
            self.assertEqual(det._key, "local")

    def test_agent_node_tool_loop_works_across_all_models(self):
        @tool
        def ping(message: str) -> list:
            """Send a ping."""
            return ["pong", message]

        seg = MediaSegment(0, "batch", 0.0, 4.0)
        det = DetectionResult(True, 0.9, {"person": 0.9}, ["person"], {}, 4.0, segment=seg)

        cases = [
            (
                "openai",
                lambda url: OpenAIModel("gpt-4.1-mini", api_key="k", base_url=url),
                [
                    (
                        200,
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "c1",
                                                "type": "function",
                                                "function": {"name": "ping", "arguments": '{"message":"hi"}'},
                                            }
                                        ],
                                    }
                                }
                            ]
                        },
                    ),
                    (200, {"choices": [{"message": {"content": "OpenAI done."}}]}),
                ],
                "OpenAI done.",
            ),
            (
                "ollama",
                lambda url: OllamaModel("qwen3-vl:2b", base_url=url),
                [
                    (
                        200,
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "c1",
                                                "type": "function",
                                                "function": {"name": "ping", "arguments": '{"message":"hi"}'},
                                            }
                                        ],
                                    }
                                }
                            ]
                        },
                    ),
                    (200, {"choices": [{"message": {"content": "Ollama done."}}]}),
                ],
                "Ollama done.",
            ),
            (
                "gemini",
                lambda url: GeminiModel("gemini-2.5-flash", api_key="k", base_url=url),
                [
                    (
                        200,
                        {
                            "candidates": [
                                {"content": {"parts": [{"functionCall": {"name": "ping", "args": {"message": "hi"}}}]}}
                            ]
                        },
                    ),
                    (200, {"candidates": [{"content": {"parts": [{"text": "Gemini done."}]}}]}),
                ],
                "Gemini done.",
            ),
            (
                "anthropic",
                lambda url: AnthropicModel("claude-sonnet-4-20250514", api_key="k", base_url=url),
                [
                    (
                        200,
                        {"content": [{"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"message": "hi"}}]},
                    ),
                    (200, {"content": [{"type": "text", "text": "Anthropic done."}]}),
                ],
                "Anthropic done.",
            ),
        ]

        for name, make_model, replies, expected_text in cases:
            with self.subTest(provider=name):
                server = FakeOpenAI(replies)
                try:
                    agent = AgentNode(make_model(server.url), "Watch.", toolset=[ping], events=(DetectionResult,))
                    g = Graph([agent])
                    responses, results = [], []
                    g.subscribe(ToolResponse, responses.append)
                    g.subscribe(AgentResult, results.append)
                    g.push(det)
                    g.close(5)
                    self.assertEqual(len(responses), 1)
                    self.assertEqual(responses[0].result, ["pong", "hi"])
                    self.assertEqual([r.text for r in results], [expected_text])
                finally:
                    server.close()


class CosmosModelTest(unittest.TestCase):
    def test_cosmos_defaults_and_json_tool_call_parsing(self):
        from visionloop.models import CosmosModel, parse_tool_calls

        model = CosmosModel()
        self.assertEqual(model.model_id, "nvidia/Cosmos-Reason2-2B")
        self.assertTrue(model.trust_remote_code)
        self.assertFalse(model.prepared)

        content, calls = parse_tool_calls(
            '<tool_call>{"name": "send_alert", "arguments": {"message": "hi"}}</tool_call>'
        )
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "send_alert")
        self.assertEqual(calls[0]["arguments"], {"message": "hi"})


if __name__ == "__main__":
    unittest.main()
