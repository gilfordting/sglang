import asyncio
import threading
import unittest
from unittest.mock import Mock

from utils import make_serving

from sglang.srt.entrypoints.openai.protocol import (
    MessageProcessingResult,
    ResponsesRequest,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(1.0, "base-a-test-cpu")


class TestResponsesProcessesMessagesOffTheEventLoop(unittest.TestCase):
    def test_messages_are_processed_on_a_worker_thread(self):
        serving = make_serving()
        threads = []

        def process(chat_request, is_multimodal, **kwargs):
            threads.append(threading.get_ident())
            return MessageProcessingResult(
                prompt="prompt",
                prompt_ids=[1, 2, 3],
                image_data=None,
                audio_data=None,
                video_data=None,
                modalities=[],
                stop=[],
            )

        serving._process_messages = Mock(side_effect=process)
        request = ResponsesRequest(model="x", input="hi", store=False)

        async def make_request():
            await serving._make_request(
                request, None, serving.tokenizer_manager.tokenizer
            )
            return threading.get_ident()

        loop_thread = asyncio.run(make_request())

        self.assertEqual(len(threads), 1)
        self.assertNotEqual(threads[0], loop_thread)


if __name__ == "__main__":
    unittest.main()
