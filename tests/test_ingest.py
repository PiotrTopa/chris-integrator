"""The daemon's input side (io/ingest.py, io/sockets.Reader): a mixer that is behind its input, bad and cut lines,
a held-up loop. On 2 December 2026 a dense scene cost the mixer more than a second per second of input: the road
model's reader fell 6 s behind, modeld cut it off in the middle of a line (1 MiB of backlog), 7-8 s of frames were
lost three times, and what was said meanwhile was seconds old with stamps running backwards.

The daemon tests drive `chris_integrator.daemon.Daemon` through its sockets only, with a publisher that behaves as
chris-roadsense's daemons do (tools/ingest_stress.py `Pub`: non-blocking, a client with too much queued is cut)."""
import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest

from . import simrun  # noqa: F401  (path)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from ingest_stress import Pub  # noqa: E402
from chris_integrator.daemon import Daemon  # noqa: E402

PAD = "x" * 15000                # a `road` line has 15 kB on the wire


def camera(seq, pad=PAD):
    return json.dumps({"type": "camera", "seq": seq, "ts_mono_ns": time.monotonic_ns(), "ts_real_ns": time.time_ns(),
                       "fps": 20.0, "pad": pad}, separators=(",", ":")).encode()


class Rig:
    """A daemon reading `camerad.sock` (and `api.sock`) of a scratch run directory, the sockets published from a
    thread of their own; what the mixer was handed is in `got`: (type, seq, age in s when handed)."""

    def __init__(self, case, cost_s=0.0, backlog=1 << 20, socks=("camerad",)):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        rs, run = os.path.join(self.tmp.name, "rs"), os.path.join(self.tmp.name, "chris")
        os.makedirs(rs)
        self.pubs = {n: Pub(os.path.join(rs, n + ".sock"), backlog) for n in socks}
        self.d = Daemon(run, [(rs, list(socks))], {}, self.tmp.name, record=None, mapper=None)
        self.got = []
        deliver = self.d.stack.deliver

        def slow(msg, line=None, instance=None):
            if msg.get("type") in ("camera", "governor"):
                self.got.append((msg["type"], msg.get("seq"), (time.monotonic_ns() - msg["ts_mono_ns"]) / 1e9))
                end = time.perf_counter() + cost_s
                while time.perf_counter() < end:
                    pass
            return deliver(msg, line, instance)
        self.d.stack.deliver = slow
        self.stop = threading.Event()

    def publish(self, fn, seconds):
        """fn(pubs, k, t) for k = 0, 1, ...: tick k is due 5 ms after tick k - 1, from the publisher's thread, for
        `seconds` (a tick that is overdue is made up for: the rate holds whatever the daemon's thread does)."""
        def run():
            t0, k = time.monotonic(), 0
            while not self.stop.is_set() and time.monotonic() - t0 < seconds:
                while k * 0.005 <= time.monotonic() - t0:
                    fn(self.pubs, k, time.monotonic() - t0)
                    k += 1
                for p in self.pubs.values():
                    p.service()
                time.sleep(0.002)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th

    def run(self, fn, seconds, during=None):
        async def go():
            task = asyncio.create_task(self.d.run())
            await asyncio.sleep(0.2)
            th = self.publish(fn, seconds)
            t0 = time.monotonic()
            while th.is_alive():
                await asyncio.sleep(0.02)
                if during is not None:
                    during(time.monotonic() - t0)
            await asyncio.sleep(0.4)
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            asyncio.run(go())
        finally:
            self.stop.set()
            for p in self.pubs.values():
                p.srv.close()


class SlowMixerTest(unittest.TestCase):
    def test_a_mixer_that_is_behind_is_not_cut_off_and_says_nothing_stale(self):
        """50 lines of 15 kB a second into a mixer that manages 25: the producer never has a reason to cut the
        reader, nothing handed to the mixer is older than the bound, and what was not handled is counted."""
        rig = Rig(self, cost_s=0.04, backlog=256 << 10)
        seq = [0]

        def feed(pubs, k, t):
            if k % 4 == 0:                             # every 20 ms
                seq[0] += 1
                pubs["camerad"].publish(camera(seq[0]), t)
        rig.run(feed, 3.0)
        p = rig.pubs["camerad"]
        self.assertEqual(p.cut, [], "the producer cut the reader off")
        self.assertEqual(p.accepted, 1)
        # (while the source goes on: the last 0.3 s it wrote are worked off after it has stopped, with nothing newer
        # to take their place)
        ages = [a for _, s, a in rig.got if s < seq[0] - 20]
        self.assertGreater(len(ages), 50)
        self.assertLess(max(ages), 0.3 + 0.15, "a message this old was handed to the mixer as if fresh")
        seqs = [s for _, s, _ in rig.got]
        self.assertEqual(seqs, sorted(seqs))
        self.assertGreater(seqs[-1], seq[0] - 20)                    # it is with the newest at the end
        h = rig.d.ingest.health()
        st = rig.d.readers["camerad"].status(0.0)
        self.assertEqual(list(st["dropped_by_type"]), ["camera"])
        self.assertIn(st["lines"] - st["delivered"] - st["dropped"], (0, 1, 2))      # (what still waited at the stop)
        self.assertGreater(st["dropped"], 30)
        self.assertEqual((st["bad"], st["partial"], st["reconnects"]), (0, 0, 0))
        self.assertEqual(h["dropped"]["camera"], st["dropped"])
        self.assertGreaterEqual(h["episodes"], 1)
        topic = rig.d.mixer.bus.get("ingest")                         # the topic, once a second
        self.assertEqual((topic["type"], topic["state"]), ("ingest", "shedding"))
        self.assertGreater(topic["load"], 0.8)
        from chris_integrator.io.api import Api                      # ... and /v2/health
        health = Api(rig.d.stack, rig.d.readers, None, None, None, rig.d.ingest).health()
        self.assertEqual(health["ingest"]["sources"]["camerad"]["dropped"], st["dropped"])
        self.assertEqual(health["daemons"]["camerad"]["dropped"], st["dropped"])
        self.assertIn(health["governor"]["integrator"]["state"], ("ok", "shedding"))
        self.assertGreater(health["governor"]["integrator"]["dropped_lately"], 0)

    def test_a_clean_stream_loses_nothing(self):
        rig = Rig(self)
        seq = [0]

        def feed(pubs, k, t):
            if k % 10 == 0:
                seq[0] += 1
                pubs["camerad"].publish(camera(seq[0]), t)
        rig.run(feed, 1.0)
        self.assertEqual([s for _, s, _ in rig.got], list(range(1, seq[0] + 1)))
        h = rig.d.ingest.health()
        self.assertEqual((h["state"], h["dropped"], h["bad"], h["partial"], h["oversized"], h["reconnects"]),
                         ("ok", {}, 0, 0, 0, 0))


class BadLinesTest(unittest.TestCase):
    def test_bad_truncated_and_oversized_lines_do_not_cost_the_stream(self):
        rig = Rig(self)
        seq = [0]
        faults = {20: lambda: b'{"type":"camera","seq":\xff\xfe\x00 garbage',            # not JSON, not UTF-8
                  40: lambda: camera(0)[:700],                                            # half a line, then the newline
                  60: lambda: b'{"type":"camera","blob":"' + b"y" * (3 << 20) + b'"}',    # 3 MiB in one line
                  80: lambda: b"", 81: lambda: b"   "}                                    # empty lines

        def feed(pubs, k, t):
            p = pubs["camerad"]
            if k in faults:
                p.raw(faults[k]() + b"\n", whole=True)
            if k % 4 == 0:
                seq[0] += 1
                p.publish(camera(seq[0], "x" * 100), t)
        rig.run(feed, 1.0)
        self.assertEqual([s for _, s, _ in rig.got], list(range(1, seq[0] + 1)), "the stream lost lines")
        self.assertEqual(rig.pubs["camerad"].accepted, 1, "a bad line cost a reconnect")
        st = rig.d.readers["camerad"].status(0.0)
        self.assertEqual((st["bad"], st["oversized"], st["partial"], st["reconnects"]), (2, 1, 0, 0))
        h = rig.d.ingest.health()
        self.assertEqual((h["bad"], h["oversized"]), (2, 1))
        self.assertEqual(h["sources"]["camerad"]["bad"], 2)

    def test_a_connection_cut_inside_a_line_is_counted_and_the_stream_resumes(self):
        rig = Rig(self)
        seq = [0]

        def feed(pubs, k, t):
            p = pubs["camerad"]
            if k == 40:
                p.raw(camera(0)[:5688], close=True)                  # what a producer's backlog limit does
            if k % 4 == 0:
                seq[0] += 1
                p.publish(camera(seq[0], "x" * 100), t)
        rig.run(feed, 1.5)
        st = rig.d.readers["camerad"].status(0.0)
        self.assertEqual((st["partial"], st["bad"], st["reconnects"]), (1, 0, 1))
        seqs = [s for _, s, _ in rig.got]
        self.assertEqual(seqs, sorted(seqs))
        self.assertNotIn(0, seqs)
        self.assertGreater(seqs[-1], seq[0] - 3)                     # reading again
        self.assertLess(len(set(range(1, seq[0] + 1)) - set(seqs)), 80)      # lost: only what was sent while reconnecting
        self.assertEqual(rig.d.ingest.health()["last_event"]["what"], "partial_line")


class HoldUpTest(unittest.TestCase):
    def test_after_a_held_up_loop_nothing_stale_is_said_and_the_stamps_do_not_run_backwards(self):
        """The event loop stands for 1.5 s (a blocking call) while two sources go on writing: what they buffered
        meanwhile is not handed to the mixer as if fresh, and what is handed comes oldest stamp first."""
        rig = Rig(self, socks=("camerad", "api"))
        seq = [0]
        held = []

        def feed(pubs, k, t):
            if k % 4 == 0:
                seq[0] += 1
                pubs["camerad"].publish(camera(seq[0]), t)
            if k % 10 == 5:                            # (written with spaces after the colons, as json.dumps does)
                pubs["api"].publish(json.dumps({"type": "governor", "seq": k, "ts_mono_ns": time.monotonic_ns(),
                                                "ts_real_ns": time.time_ns(), "level": 0, "caps": {}}).encode(), t)

        def during(t):
            if t > 1.0 and not held:
                held.append(len(rig.got))
                time.sleep(1.5)                                      # the loop is held
        rig.run(feed, 3.5, during)
        after = rig.got[held[0]:]
        self.assertGreater(len(after), 20)
        self.assertLess(max(a for _, _, a in after), 0.3 + 0.25, "a line buffered during the hold-up was said as fresh")
        stamps = [(ty, s) for ty, s, _ in after]
        for ty in ("camera", "governor"):
            seqs = [s for t, s in stamps if t == ty]
            self.assertTrue(seqs and seqs == sorted(seqs), ty)
        h = rig.d.ingest.health()
        self.assertGreaterEqual(h["holdups"], 1)
        self.assertGreater(h["dropped"].get("camera", 0), 40)        # about 1.5 s of 50 a second
        self.assertEqual(rig.pubs["camerad"].cut, [])


class QueueTest(unittest.TestCase):
    """io.ingest.Ingest alone, on a clock of its own."""

    def make(self, **kw):
        from chris_integrator.io.ingest import Ingest
        from chris_integrator.io.sockets import parse_line
        self.t = [100.0]
        self.out = []
        ing = Ingest(lambda m, line, inst: self.out.append((m["type"], m.get("seq"))), clock=lambda: self.t[0],
                     mono_ns=lambda: int(self.t[0] * 1e9), **kw)
        ing._wake = asyncio.Event()                                  # as with the pump running: messages wait
        return ing, ing.source("a", parse=parse_line), ing.source("b", parse=parse_line)

    def line(self, ty, seq, age=0.0):
        return json.dumps({"type": ty, "seq": seq, "ts_mono_ns": int((self.t[0] - age) * 1e9), "lane_lines": [1, 2, 3]},
                          separators=(",", ":")).encode()

    def test_the_oldest_go_when_the_queue_spans_more_than_the_bound(self):
        ing, a, _ = self.make()
        for k in range(20):                                          # 20 frames, 50 ms apart, none taken
            ing.put_line(a, self.line("road", k))
            self.t[0] += 0.05
        self.assertEqual(ing.waiting, 7)                             # 0.3 s of them
        ing.flush()
        self.assertEqual([s for _, s in self.out], list(range(13, 20)))
        self.assertEqual(a.dropped, {"road": 13})
        self.assertEqual(ing.status()["state"], "shedding")

    def test_events_are_never_dropped(self):
        ing, a, _ = self.make()
        for k in range(50):
            ing.put_line(a, self.line("calib", k))
            self.t[0] += 0.05
        ing.flush()
        self.assertEqual(len(self.out), 50)
        self.assertEqual(a.dropped, {})

    def test_what_waits_goes_in_the_order_it_should_have_come(self):
        """Stamp plus the source's usual transit: a frame's lights come 0.2 s after the frame, the car's speed at once."""
        ing, a, b = self.make()
        for k in range(3):                                           # the usual transit times
            ing.put_line(a, self.line("road", k, age=0.05))
            ing.put_line(b, self.line("lights", k, age=0.20))
            ing.put_msg(b, {"type": "ego", "seq": k, "ts_mono_ns": int(self.t[0] * 1e9)})
            ing.flush()
            self.t[0] += 0.05
        del self.out[:]
        self.t[0] += 0.2                                             # a short hold-up; then source by source:
        ing.put_line(a, self.line("road", 11, age=0.20))             # due 0.15 s ago
        ing.put_line(a, self.line("road", 12, age=0.15))             # due 0.10 s ago
        ing.put_line(b, self.line("lights", 13, age=0.37))           # due 0.17 s ago
        ing.put_msg(b, {"type": "ego", "seq": 14, "ts_mono_ns": int((self.t[0] - 0.12) * 1e9)})     # due 0.12 s ago
        ing.put_line(b, self.line("lights", 15, age=0.20))           # on time
        ing.flush()
        self.assertEqual([s for _, s in self.out], [13, 11, 14, 12, 15])

    def test_a_bad_line_is_counted_and_the_next_one_goes_on(self):
        ing, a, _ = self.make()
        ing.put_line(a, self.line("road", 1)[:-9])                   # cut short
        ing.put_line(a, self.line("road", 2))
        ing.flush()
        self.assertEqual((self.out, a.bad, a.last_bad[0]), ([("road", 2)], 1, len(self.line("road", 1)) - 9))

    def test_without_a_pump_a_message_goes_straight_to_the_mixer(self):
        ing, a, _ = self.make()
        ing._wake = None
        ing.put_line(a, self.line("road", 1))
        ing.put_msg(a, {"type": "ego", "seq": 2})
        self.assertEqual(self.out, [("road", 1), ("ego", 2)])

    def test_after_a_hold_up_late_lines_wait_for_a_newer_one(self):
        ing, a, _ = self.make()
        for k in range(5):                                           # the usual transit: 0.1 s
            ing.seen()
            ing.put_line(a, self.line("road", k, age=0.1))
            ing.flush()
            self.t[0] += 0.05
        self.t[0] += 2.0                                             # the loop stood for 2 s
        ing.seen()
        self.assertGreater(ing.catchup_until, self.t[0])
        for k, age in ((10, 1.9), (11, 1.2), (12, 0.9)):             # the producer's buffers, piece by piece
            ing.put_line(a, self.line("road", k, age=age))
            self.assertNotEqual(ing.step(self.t[0]), True)           # held back: nothing is handed on
            self.t[0] += 0.02
        ing.put_line(a, self.line("road", 13, age=0.1))              # a fresh one
        self.assertIs(ing.step(self.t[0]), True)
        self.assertEqual(self.out[-1], ("road", 13))
        self.assertEqual(a.dropped, {"road": 3})
        for _ in range(10):                                          # no hold-up (the watch comes by every 0.1 s):
            self.t[0] += 0.1                                         # a late line is the producer's own lateness
            ing.seen()
        ing.put_line(a, self.line("road", 14, age=0.8))
        self.assertIs(ing.step(self.t[0]), True)


if __name__ == "__main__":
    unittest.main()
