"""Notifier: throttling and channel fan-out."""

import unittest

from visionloop.notify import CallbackChannel, Notifier


class NotifierTest(unittest.TestCase):
    def test_throttles_count_and_repeats(self):
        got = []
        n = Notifier([CallbackChannel(got.append, "client")], max_per_video=3, max_similarity=0.8)
        first = n.send("warning", "A person is at the front door.")
        self.assertEqual((first["delivered"], first["notification"], first["remaining"]), (True, 1, 2))
        repeat = n.send("warning", "a person is at the FRONT door!")
        self.assertIn("same content", repeat["throttled"])
        self.assertTrue(n.send("info", "A delivery van parked in the driveway.")["delivered"])
        self.assertTrue(n.send("critical", "Someone is climbing over the back fence.")["delivered"])
        fourth = n.send("critical", "Smoke is coming out of the garage window.")
        self.assertEqual(
            (fourth["delivered"], fourth["throttled"]), (False, "limit of 3 notifications per video reached")
        )
        self.assertEqual([g["index"] for g in got], [1, 2, 3])

    def test_failing_channel_does_not_block_others(self):
        def broken(_):
            raise RuntimeError("down")

        got = []
        r = Notifier([CallbackChannel(broken, "web"), CallbackChannel(got.append, "client")]).send("info", "Hi")
        self.assertEqual([(c["channel"], c["delivered"]) for c in r["channels"]], [("web", False), ("client", True)])
        self.assertTrue(r["delivered"])
        self.assertEqual(len(got), 1)


if __name__ == "__main__":
    unittest.main()
