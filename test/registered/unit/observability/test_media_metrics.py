"""Multimodal media metrics."""

import unittest
from functools import partial
from unittest import mock

import prometheus_client

from sglang.srt.observability.metrics_collector import TokenizerMetricsCollector
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMediaMetrics(unittest.TestCase):
    class _Observer:
        def __init__(self):
            self.items, self.fetches, self.videos = [], [], []

        def observe_media_item(self, *args):
            self.items.append(args)

        def observe_media_fetch(self, *args):
            self.fetches.append(args)

        def observe_video_decode(self, *args):
            self.videos.append(args)

    def setUp(self):
        from sglang.srt.observability import media_metrics

        self.pm = media_metrics
        self.observer = self._Observer()
        media_metrics.set_media_observer(self.observer)
        self.addCleanup(media_metrics.set_media_observer, None)

    def test_the_media_artifact_snapshot_counts_each_item(self):
        from sglang.srt.multimodal.media_artifacts.base import (
            MediaArtifactCacheMixin,
            Modality,
        )

        payload = b"x" * 1000
        snapshot = MediaArtifactCacheMixin().snapshot_media_source(
            payload, Modality.IMAGE
        )
        self.assertIsNotNone(snapshot)
        ((modality, source, nbytes, seconds),) = self.observer.items
        self.assertEqual((modality, source, nbytes), ("image", "bytes", 1000))
        self.assertGreaterEqual(seconds, 0.0)

    def test_source_and_size_of_each_input_form(self):
        import base64

        payload = b"x" * 1000
        b64 = base64.b64encode(payload).decode()
        cases = [
            ("https://example.com/a.png", "url", None),
            ("data:image/png;base64," + b64, "data_uri", 1000),
            (b64, "base64", 1000),
            (payload, "bytes", 1000),
            ("file:///tmp/a.png", "file", None),
        ]
        for data, source, nbytes in cases:
            self.pm.begin_media_item()
            self.pm.observe_media_item("image", data, 0.5)
            self.assertEqual(self.observer.items[-1], ("image", source, nbytes, 0.5))

    def test_url_size_comes_from_the_download(self):
        self.pm.begin_media_item()
        self.pm.note_media_fetch(4096, 0.25)
        self.pm.observe_media_item("video", "https://example.com/v.mp4", 1.0)
        self.assertEqual(self.observer.fetches, [(4096, 0.25)])
        self.assertEqual(self.observer.items[-1], ("video", "url", 4096, 1.0))
        # The next item starts clean: no stale download size.
        self.pm.begin_media_item()
        self.pm.observe_media_item("image", "https://example.com/b.png", 0.1)
        self.assertEqual(self.observer.items[-1], ("image", "url", None, 0.1))

    def test_no_observer_is_a_no_op(self):
        self.pm.set_media_observer(None)
        self.pm.note_media_fetch(1, 0.1)
        self.pm.observe_media_item("image", b"x", 0.1)
        self.pm.observe_video_decode(8, 4.0, 0.2)
        self.assertEqual(self.observer.items, [])

    def test_loader_reports_each_item(self):
        import base64
        import io

        from PIL import Image

        from sglang.srt.managers.schedule_batch import Modality
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, "PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        BaseMultimodalProcessor._load_single_item(b64, Modality.IMAGE)
        modality, source, nbytes, seconds = self.observer.items[-1]
        self.assertEqual(
            (modality, source, nbytes), ("image", "base64", len(buf.getvalue()))
        )
        self.assertGreaterEqual(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()


def _patched(registry):
    return [
        mock.patch(
            f"prometheus_client.{cls}",
            partial(getattr(prometheus_client, cls), registry=registry),
        )
        for cls in ("Counter", "Gauge", "Histogram", "Summary")
    ]


class TestMediaCollector(CustomTestCase):
    def test_tokenizer_collector_records_media_series(self):
        registry = prometheus_client.CollectorRegistry()
        for p in _patched(registry):
            p.start()
            self.addCleanup(p.stop)
        labels = {"model_name": "test", "moe_ep_rank": "1"}
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            c = TokenizerMetricsCollector(labels=dict(labels))
        c.observe_media_item("image", "url", 4096, 0.5)
        c.observe_media_item("image", "file", None, 0.1)
        c.observe_media_fetch(4096, 0.25)
        c.observe_video_decode(16, 8.0, 0.3)

        def value(name, **extra):
            return registry.get_sample_value(name, {**labels, **extra})

        self.assertEqual(
            value("sglang:mm_items_total", modality="image", source="url"), 1
        )
        self.assertEqual(
            value("sglang:mm_items_total", modality="image", source="file"), 1
        )
        # A size is observed only when known.
        self.assertEqual(
            value("sglang:mm_item_bytes_count", modality="image", source="url"), 1
        )
        self.assertIsNone(
            value("sglang:mm_item_bytes_count", modality="image", source="file")
        )
        self.assertEqual(value("sglang:mm_fetch_bytes_total"), 4096)
        self.assertAlmostEqual(value("sglang:mm_fetch_seconds_sum"), 0.25)
        self.assertEqual(value("sglang:mm_video_frames_sum"), 16)
        self.assertEqual(value("sglang:mm_video_duration_seconds_sum"), 8.0)
        self.assertAlmostEqual(value("sglang:mm_video_decode_seconds_sum"), 0.3)


if __name__ == "__main__":
    unittest.main()
