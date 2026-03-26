"""
ElevenLabs API client for ASR evaluation.
"""

from io import BytesIO
from typing import Any, Optional

import numpy as np
from elevenlabs import ElevenLabs
from tenacity import retry, stop_after_attempt, wait_fixed

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory


class ElevenLabsTranscribeClient(BaseAPIClient):
    """ElevenLabs Speech-to-Text (Scribe) API client."""

    def __init__(self, api_key: str):
        self.client = ElevenLabs(api_key=api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0.2), reraise=True)
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript from audio using ElevenLabs Scribe API."""
        try:
            model_id = model_name.strip()
            assert model_id == "scribe_v1" or model_id == "scribe_v2"
            

            if request_payload is not None:
                raise NotImplementedError(
                    "request_payload is unsupported for ElevenLabs STT; pass audio_array."
                )

            assert audio_array is not None, "audio_array must be provided"
            wav_bytes = get_wav_in_memory(audio_array)
            audio_file = BytesIO(wav_bytes)

            supported_kwargs = {}
            for k in (
                "language_code",
                "diarize",
                "tag_audio_events",
                "use_multi_channel",
                "timestamps_granularity",
                "timeout_in_seconds",
            ):
                if k in kwargs and kwargs[k] is not None:
                    supported_kwargs[k] = kwargs[k]

            result = self.client.speech_to_text.convert(
                file=audio_file, model_id=model_id, **supported_kwargs
            )

            text = getattr(result, "text", None)
            if text is None:
                raise ValueError("ElevenLabs API returned no text")
            return text.strip()

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            raise e
