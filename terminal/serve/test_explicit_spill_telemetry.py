"""X32 explicit spill telemetry, including idle polling without a new inference."""
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ConvCacheLog, MockEngine, Service, serve


MIB = 1048576
PREFIX = "strata serve: conversation cache: "
DISK_ON = PREFIX + "SSD tier in /test/cache, up to 32768 MiB, kept across restarts: 4 conversations adopted from the last run, 5242 MiB\n"
PARK = PREFIX + "parked 10000 tokens in 12.0 ms; parked=4 bytes=5496635392 evictions=2\n"
WRITE = PREFIX + "spilled 10000 tokens to the SSD tier (background) in 10.0 ms; on SSD 5, 5500 MiB\n"
READ = PREFIX + "read 10000 tokens back from the SSD tier in 20.0 ms (this prompt starts with 9999 of them); on SSD 9, 10742 MiB\n"
RESTORE = PREFIX + "restored 9999 tokens (live) in 30.0 ms; parked=0 bytes=3871342592\n"


def event(published, parked, ram_bytes, disk_files, disk_mib):
    return PREFIX + (f"explicit spill published={published}; parked={parked} bytes={ram_bytes}; "
                     f"on SSD {disk_files}, {disk_mib} MiB\n")


def append(log, line):
    with log.open("a", encoding="utf-8") as f:
        f.write(line)


class ExplicitSpillTelemetry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.log = Path(self.temp.name) / "engine.log"
        self.log.write_text(DISK_ON + PARK + WRITE, encoding="utf-8")
        self.cache = ConvCacheLog()

    def poll(self, start=0):
        return self.cache.poll(str(self.log), start)

    def test_explicit_spill_refreshes_gauges_and_counts_publications_once(self):
        before = self.poll()
        self.assertEqual((before["parked"], before["disk_files"], before["disk_writes"]), (4, 5, 1))
        append(self.log, event(4, 0, 0, 9, 10742))
        expected = dict(before, parked=0, bytes=0, disk_files=9, disk_mib=10742.0, disk_writes=5)
        self.assertEqual(self.poll(), expected)
        self.assertEqual(self.poll(), expected)
        append(self.log, READ + RESTORE)
        after = self.poll()
        self.assertEqual((after["disk_writes"], after["disk_reads"], after["restores"]), (5, 1, 1))
        self.assertEqual((after["parked"], after["bytes"]), (0, 3871342592))
        self.assertEqual(after["parks"], before["parks"])

    def test_partial_spill_and_retained_ram_use_absolute_gauges(self):
        before = self.poll()
        append(self.log, event(2, 2, 200 * MIB, 7, 6200))
        after = self.poll()
        self.assertEqual(after, dict(before, parked=2, bytes=200 * MIB, disk_files=7,
                                    disk_mib=6200.0, disk_writes=3))
        append(self.log, event(2, 0, 90 * MIB, 9, 6300))
        self.assertEqual(self.poll(), dict(after, parked=0, bytes=90 * MIB, disk_files=9,
                                          disk_mib=6300.0, disk_writes=5))

    def test_durable_copy_counts_even_if_ram_release_is_refused(self):
        before = self.poll()
        append(self.log, event(1, 4, before["bytes"], 6, 5600))
        self.assertEqual(self.poll(), dict(before, disk_files=6, disk_mib=5600.0, disk_writes=2))

    def test_noop_updates_gauges_without_changing_counters(self):
        before = self.poll()
        append(self.log, event(0, 4, before["bytes"], 5, 5500))
        self.assertEqual(self.poll(), before)

    def test_only_complete_exact_lines_are_counted(self):
        before = self.poll()
        line = event(4, 0, 0, 9, 10742)
        append(self.log, "diagnostic: " + line + line.rstrip("\n") + " unexpected\n")
        append(self.log, line[:-1])
        self.assertEqual(self.poll(), before)
        append(self.log, "\n")
        self.assertEqual(self.poll()["disk_writes"], 5)
        self.assertEqual(self.poll()["disk_writes"], 5)

    def test_new_engine_start_does_not_replay_previous_spill_counts(self):
        append(self.log, event(4, 0, 0, 9, 10742))
        self.assertEqual(self.poll()["disk_writes"], 5)
        start = self.log.stat().st_size
        append(self.log, DISK_ON)
        after = self.poll(start)
        self.assertEqual((after["disk_writes"], after["disk_files"], after["parked"]), (0, 4, 0))

    def test_metrics_reflect_spill_without_inference(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 16}
        engine.log_path, engine.log_start = str(self.log), 0
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def metrics():
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                return json.loads(r.read())["conversation_cache"]

        try:
            before = metrics()
            self.assertEqual((before["parked"], before["disk_writes"]), (4, 1))
            append(self.log, event(4, 0, 90 * MIB, 9, 10742))
            after = metrics()
            self.assertEqual((after["parked"], after["bytes"], after["disk_files"], after["disk_mib"],
                              after["disk_writes"], after["parks"], after["restores"]),
                             (0, 90 * MIB, 9, 10742.0, 5, before["parks"], before["restores"]))
            self.assertEqual(metrics()["disk_writes"], 5)
            with urllib.request.urlopen(base + "/metrics/prometheus", timeout=10) as r:
                self.assertIn("strata:conversation_cache_parked 0\n", r.read().decode("utf-8"))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
