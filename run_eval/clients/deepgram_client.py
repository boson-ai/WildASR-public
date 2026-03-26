"""
Deepgram API clients for ASR evaluation.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import requests
from tenacity import retry, stop_after_attempt, wait_fixed

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory


@dataclass(frozen=True)
class DeepgramV2Config:
    """Configuration for Deepgram V2 API."""

    model: str = "nova-2-general"
    language: Optional[str] = None
    tier: Optional[str] = None
    version: Optional[str] = None
    smart_format: bool = True
    diarize: Optional[bool] = None
    paragraphs: Optional[bool] = None
    utterances: Optional[bool] = None
    detect_language: Optional[bool] = None
    summarize: Optional[str] = None
    endpoint_url: str = "https://api.deepgram.com/v1/listen"
    timeout_seconds: int = 60

    @staticmethod
    def from_kwargs(model_name: str, kwargs: Dict[str, Any]) -> "DeepgramV2Config":
        """Create config from kwargs, ignoring unrecognized keys."""
        keys = {
            "language",
            "tier",
            "version",
            "smart_format",
            "diarize",
            "paragraphs",
            "utterances",
            "detect_language",
            "summarize",
            "endpoint_url",
            "timeout_seconds",
        }
        picked = {k: v for k, v in kwargs.items() if k in keys}
        picked["model"] = model_name if model_name else DeepgramV2Config.model
        return DeepgramV2Config(**picked)


class DeepgramBaseClient(BaseAPIClient):
    """Base class for Deepgram general purpose ASR model and enhanced versions."""

    def __init__(self, api_key: str, language: str):
        assert api_key and isinstance(api_key, str), "DEEPGRAM API key required"
        self.api_key = api_key
        self.language = language

    def _transcribe_wav_bytes(self, wav_bytes: bytes, cfg: DeepgramV2Config) -> str:
        """Internal method to transcribe WAV bytes using Deepgram API."""
        assert isinstance(wav_bytes, (bytes, bytearray)) and len(wav_bytes) > 0, (
            "Non-empty WAV bytes required"
        )

        params = {"model": cfg.model}
        if cfg.language:
            params["language"] = cfg.language
        if cfg.tier:
            params["tier"] = cfg.tier
        if cfg.version:
            params["version"] = cfg.version
        if cfg.smart_format:
            params["smart_format"] = "true"
        if cfg.diarize is not None:
            params["diarize"] = str(cfg.diarize).lower()
        if cfg.paragraphs is not None:
            params["paragraphs"] = str(cfg.paragraphs).lower()
        if cfg.utterances is not None:
            params["utterances"] = str(cfg.utterances).lower()
        if cfg.detect_language is not None:
            params["detect_language"] = str(cfg.detect_language).lower()
        if cfg.summarize is not None:
            params["summarize"] = cfg.summarize

        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav",
        }

        r = requests.post(
            cfg.endpoint_url,
            headers=headers,
            params=params,
            data=wav_bytes,
            timeout=cfg.timeout_seconds,
        )

        if r.status_code != 200:
            raise RuntimeError(f"Deepgram request failed: {r.status_code} {r.text}")

        j = r.json()
        try:
            return j["results"]["channels"][0]["alternatives"][0]["transcript"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Unexpected Deepgram JSON structure: {j}") from e

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0.5), reraise=True)
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript from audio using Deepgram API."""
        if request_payload is not None:
            raise NotImplementedError(
                "Deepgram STT expects raw audio; 'request_payload' is unsupported."
            )
        assert audio_array is not None, "audio_array is required for Deepgram STT"

        wav_bytes = get_wav_in_memory(audio_array)
        kwargs["language"] = self.language
        cfg = DeepgramV2Config.from_kwargs(model_name, kwargs)
        return self._transcribe_wav_bytes(wav_bytes, cfg)


class DeepgramNova2Client(DeepgramBaseClient):
    """Deepgram Nova-2 model client."""

    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript using Nova-2 model."""
        kwargs["model"] = "nova-2"
        return super().generate_w_audio(
            "nova-2", system_message, user_message, audio_array, request_payload, **kwargs
        )


class DeepgramNova3Client(DeepgramBaseClient):
    """Deepgram Nova-3 model client. Supports en, zh, ja languages."""

    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript using Nova-3 model."""
        kwargs["model"] = "nova-3"
        return super().generate_w_audio(
            "nova-3", system_message, user_message, audio_array, request_payload, **kwargs
        )
