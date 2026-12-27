"""Memory: the AgentNode with a fake Memory (recall in the prompt, the tools, remember_session), and a
real ChromaMemory round trip when chromadb is installed (pip install visionloop; it
downloads Chroma's embedding model once)."""

import shutil
import tempfile
import time
import unittest

from visionloop import AgentResult, DetectionResult, Graph, MediaSegment
from visionloop.agent import AgentNode, Tool
from visionloop.agent.node import EVENTS
from visionloop.memory import KVStore, Memory, MemoryItem

try:
    import chromadb  # noqa: F401

    HAVE_CHROMA = True
except ImportError:
    HAVE_CHROMA = False


class ListMemory(Memory):
    """A Memory in a list: `search` scores an item by how many of its words (over 3 letters) the query has."""

    def __init__(self, texts=()):
        self.items = [MemoryItem(t, {"time": "2026-11-01T10:00:00+00:00"}, 0.0, str(i)) for i, t in enumerate(texts)]
        self.queries = []

    def add(self, text, metadata=None):
        self.items.append(MemoryItem(text, dict(metadata or {}), 0.0, str(len(self.items))))
        return self.items[-1].id

    def search(self, query, k=5):
        self.queries.append(query)
        q = query.lower()
        scored = [(sum(w.strip(".,") in q for w in i.text.lower().split() if len(w) > 3), i) for i in self.items]
        return [MemoryItem(i.text, i.metadata, float(s), i.id) for s, i in sorted(scored, key=lambda x: -x[0]) if s][:k]

    def clear(self):
        self.items = []


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.offered = []

    def chat(self, messages, tools=None, **kw):
        self.prompts.append([dict(m) for m in messages])
        self.offered.append(sorted(t["function"]["name"] for t in tools or []))
        content, calls = self.replies.pop(0)
        return content, calls, {"s": 0.0}


def run(node, label="person"):
    seg = MediaSegment(0, "realtime", 0.0, 4.0)
    out = []
    g = Graph([node], name="door")
    g.subscribe(AgentResult, out.append)
    g.push(DetectionResult(True, 0.9, {label: 0.9}, [label], {}, 4.0, segment=seg))
    g.close(5)
    return out[-1] if out else None


class AgentMemoryTest(unittest.TestCase):
    def test_recall_goes_into_the_prompt(self):
        memory = ListMemory(["The person who visits daily is the postman.", "The garden gate squeaks."])
        model = ScriptedModel([("The postman again.", [])])
        node = AgentNode(model, "system", events=EVENTS, memory=memory, recall_k=1)
        run(node)
        user = model.prompts[0][1]["content"]
        self.assertTrue(user.startswith("Timeline of the video"))  # the default template
        self.assertIn(
            '</timeline>\n\nMemories from earlier sessions that may be relevant:\n<memories>\n<memory time="2026-11-01T10:00:00+00:00">The person who visits daily is the '
            "postman.</memory>\n</memories>",
            user,
        )
        self.assertNotIn("gate", user)  # recall_k=1
        self.assertIn("person (p=0.90)", memory.queries[0])  # searched with the timeline
        self.assertEqual([i.text for i in node.recalled], ["The person who visits daily is the postman."])

    def test_memories_placeholder_in_the_template(self):
        memory = ListMemory(["A person delivered a parcel."])
        model = ScriptedModel([("ok", [])])
        run(AgentNode(model, "system", events=EVENTS, prompt_template="{memories}\nNow:\n{context}", memory=memory))
        self.assertTrue(model.prompts[0][1]["content"].startswith("<memories>"))

    def test_tools_remember_and_recall(self):
        memory = ListMemory()
        model = ScriptedModel(
            [
                ("", [{"id": "1", "name": "remember", "arguments": {"text": "A person in a red coat came at 9."}}]),
                ("", [{"id": "2", "name": "recall", "arguments": {"query": "red coat"}}]),
                ("Done.", []),
            ]
        )
        node = AgentNode(
            model,
            "system",
            events=EVENTS,
            memory=memory,
            toolset=[Tool("send_alert", "", {"type": "object"}, lambda a: {})],
        )
        result = run(node)
        self.assertEqual(model.offered[0], ["recall", "remember", "send_alert"])
        self.assertEqual(memory.items[0].text, "A person in a red coat came at 9.")
        self.assertEqual(memory.items[0].metadata["kind"], "fact")
        recalled = result.tool_calls[1]["result"]["memories"]
        self.assertEqual(recalled[0]["text"], "A person in a red coat came at 9.")

    def test_memory_tools_off_and_own_tool_kept(self):
        mine = Tool("remember", "mine", {"type": "object"}, lambda a: {"mine": True})
        node = AgentNode(ScriptedModel([]), "system", events=EVENTS, memory=ListMemory(), toolset=[mine])
        self.assertIs(node.tools.get("remember"), mine)  # not replaced
        self.assertIn("recall", node.tools)
        node = AgentNode(ScriptedModel([]), "system", events=EVENTS, memory=ListMemory(), memory_tools=False)
        self.assertEqual(node.tools.names(), [])

    def test_remember_session(self):
        memory = ListMemory()
        run(
            AgentNode(
                ScriptedModel([("A person came to the door.", [])]),
                "system",
                events=EVENTS,
                memory=memory,
                remember_session=True,
                memory_tools=False,
            )
        )
        (item,) = memory.items
        self.assertIn("Session answer: A person came to the door.", item.text)
        self.assertIn("person (p=0.90)", item.text)
        self.assertEqual((item.metadata["kind"], item.metadata["graph"]), ("session", "door"))
        self.assertIn("time", item.metadata)

    def test_without_memory_nothing_changes(self):
        model = ScriptedModel([("ok", [])])
        node = AgentNode(model, "system", events=EVENTS, prompt_template="{context}")
        run(node)
        self.assertEqual(
            model.prompts[0][1]["content"],
            '<detection start="00:00" end="00:04" mode="realtime">person (p=0.90)</detection>',
        )
        self.assertEqual(model.offered[0], [])

    def test_a_failing_memory_does_not_stop_the_answer(self):
        class Broken(ListMemory):
            def search(self, query, k=5):
                raise RuntimeError("store down")

        model = ScriptedModel([("ok", [])])
        with self.assertLogs("visionloop.agent.node", level="ERROR"):
            result = run(AgentNode(model, "system", events=EVENTS, memory=Broken(), memory_tools=False))
        self.assertEqual(result.text, "ok")
        self.assertNotIn("<memories>", model.prompts[0][1]["content"])

    def test_recall_query_strips_xml_and_respects_score_threshold(self):
        memory = ListMemory(
            [
                "The person who visits daily is the postman.",
                "Unrelated fact about weather.",
            ]
        )
        model = ScriptedModel([("ok", [])])
        node = AgentNode(model, "system", events=EVENTS, memory=memory, score_threshold=1.0)
        run(node)
        self.assertNotIn("<detection", memory.queries[0])
        self.assertIn("person (p=0.90)", memory.queries[0])
        self.assertEqual([i.text for i in node.recalled], ["The person who visits daily is the postman."])


class KVStoreTest(unittest.TestCase):
    def test_crud_namespaces_ttl_persistence_and_compact(self):
        d = tempfile.mkdtemp()
        try:
            path = d + "/kv.json"
            kv = KVStore(path=path)
            kv.set("door", "front", namespace="cam1")
            kv.set("door", "back", namespace="cam2")
            kv.set("temp", "gone", namespace="cam1", ttl_s=0.05)
            self.assertEqual(kv.get("door", namespace="cam1"), "front")
            self.assertEqual(kv.get("door", namespace="cam2"), "back")
            time.sleep(0.08)
            self.assertIsNone(kv.get("temp", namespace="cam1"))
            self.assertTrue(kv.delete("door", namespace="cam2"))
            self.assertFalse(kv.delete("door", namespace="cam2"))

            kv.set("k1", "v1", namespace="learn")
            kv.set("k2", "v2", namespace="learn")
            kv.set("k3", "v3", namespace="learn")
            compacted = kv.compact(
                lambda items: {"summary": ", ".join(sorted(items.values()))}, namespace="learn", max_items=2
            )
            self.assertTrue(compacted)
            self.assertEqual(kv.items(namespace="learn"), {"summary": "v1, v2, v3"})

            reloaded = KVStore(path=path)
            self.assertEqual(reloaded.get("door", namespace="cam1"), "front")
            self.assertEqual(reloaded.items(namespace="learn"), {"summary": "v1, v2, v3"})
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE_CHROMA, "needs chromadb")
class ChromaMemoryTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_add_search_and_persistence(self):
        from visionloop.memory import ChromaMemory

        memory = ChromaMemory(self.dir, collection="test-agent")
        self.assertEqual(memory.search("anything"), [])  # empty: no error
        memory.add("A man in a red coat walked his dog past the gate.", {"kind": "fact", "time": "09:00", "skip": None})
        memory.add("The delivery van parked in the driveway.", {"kind": "fact"})
        best = memory.search("someone with a dog", k=2)
        self.assertEqual(len(best), 2)
        self.assertIn("dog", best[0].text)
        self.assertGreater(best[0].score, best[1].score)
        self.assertEqual(best[0].metadata, {"kind": "fact", "time": "09:00"})
        del memory

        again = ChromaMemory(self.dir, collection="test-agent")  # another process, same folder
        self.assertEqual(len(again), 2)
        self.assertIn("van", again.search("a truck in front of the house", k=1)[0].text)
        again.clear()
        self.assertEqual(len(again), 0)

    def test_in_memory_and_with_the_agent(self):
        from visionloop.memory import ChromaMemory

        memory = ChromaMemory(collection="test-ephemeral")
        memory.clear()
        memory.add("The person at the door around 9 is the postman.")
        model = ScriptedModel([("The postman.", [])])
        run(AgentNode(model, "system", events=EVENTS, memory=memory, memory_tools=False))
        self.assertIn("postman", model.prompts[0][1]["content"])

    def test_get_update_delete_where_min_score_namespace_and_ttl(self):
        from visionloop.memory import ChromaMemory

        memory = ChromaMemory(self.dir, collection="test-crud")
        id1 = memory.add("A red car parked outside.", {"kind": "fact"}, id="car-1", namespace="cam1")
        memory.add("A blue bike near the gate.", {"kind": "session"}, namespace="cam1")
        memory.add("A red car in the garage.", {"kind": "fact"}, namespace="cam2")
        eph_id = memory.add("Ephemeral note.", {"kind": "fact"}, namespace="cam1", ttl_s=0.05)

        self.assertEqual(memory.get(id1, namespace="cam1").text, "A red car parked outside.")
        self.assertIsNone(memory.get(id1, namespace="cam2"))
        self.assertTrue(
            memory.update(id1, text="A green car parked outside.", metadata={"color": "green"}, namespace="cam1")
        )
        self.assertEqual(memory.get(id1, namespace="cam1").metadata["color"], "green")

        hits = memory.search("car", k=5, where={"kind": "fact"}, namespace="cam1")
        self.assertEqual([h.id for h in hits], [id1])
        self.assertEqual(memory.search("car", k=5, min_score=0.9999, namespace="cam1"), [])

        time.sleep(0.08)
        self.assertNotIn(eph_id, [h.id for h in memory.search("Ephemeral", k=5, namespace="cam1")])
        self.assertTrue(memory.delete(id1, namespace="cam1"))
        self.assertIsNone(memory.get(id1, namespace="cam1"))


if __name__ == "__main__":
    unittest.main()
