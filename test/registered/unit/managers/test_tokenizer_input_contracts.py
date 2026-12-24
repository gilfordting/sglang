"""Caller input_ids are checked against the text vocabulary before multimodal
expansion; only the active processor's placeholders for supplied media pass."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")

VOCAB = 16
IMAGE_TOKEN = 100
VIDEO_TOKEN = 101


class _Processor(BaseMultimodalProcessor):
    def __init__(self, hf_config):
        self.hf_config = hf_config

    async def process_mm_data_async(self, **kwargs):
        raise AssertionError("validation must not process media")


def _manager(processor=None):
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(vocab_size=VOCAB)
    )
    manager.mm_processor = processor
    return manager


def _request(input_ids, **media):
    obj = GenerateReqInput(input_ids=input_ids, **media)
    obj.normalize_batch_and_arguments()
    return obj


class TestCallerInputIds(CustomTestCase):
    def test_in_vocab_ids_pass(self):
        _manager()._validate_generation_input_ids(_request([0, 1, VOCAB - 1]))

    def test_out_of_vocab_ids_are_rejected(self):
        for ids in ([0, VOCAB], [-1, 2], [[0, 1], [VOCAB]]):
            with self.subTest(ids=ids):
                with self.assertRaisesRegex(ValueError, "valid range is"):
                    _manager()._validate_generation_input_ids(_request(ids))

    def test_placeholder_needs_matching_media(self):
        processor = _Processor(
            SimpleNamespace(image_token_id=IMAGE_TOKEN, video_token_id=VIDEO_TOKEN)
        )
        manager = _manager(processor)
        manager._validate_generation_input_ids(
            _request([0, IMAGE_TOKEN, 1], image_data="data:image/png;base64,AA==")
        )
        # The image placeholder without an image, or a video placeholder with
        # only an image, is out of vocabulary.
        with self.assertRaisesRegex(ValueError, "valid range is"):
            manager._validate_generation_input_ids(_request([0, IMAGE_TOKEN]))
        with self.assertRaisesRegex(ValueError, "valid range is"):
            manager._validate_generation_input_ids(
                _request([0, VIDEO_TOKEN], image_data="data:image/png;base64,AA==")
            )

    def test_processor_reports_configured_placeholders(self):
        processor = _Processor(
            SimpleNamespace(image_token_index=IMAGE_TOKEN, audio_token_id=7)
        )
        self.assertEqual(processor.get_input_token_ids(Modality.IMAGE), {IMAGE_TOKEN})
        self.assertEqual(processor.get_input_token_ids(Modality.AUDIO), {7})
        self.assertEqual(processor.get_input_token_ids(Modality.VIDEO), set())


if __name__ == "__main__":
    unittest.main()
