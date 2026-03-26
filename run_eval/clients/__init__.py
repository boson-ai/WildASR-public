"""
API Client implementations for closed-source model providers.
"""

import importlib
from typing import Any

from run_eval.clients.base import BaseAPIClient

__all__ = [
    "BaseAPIClient",
    # Lazily imported provider clients (keeps `import refactor.clients` lightweight)
    "OpenAIClient",
    "OpenAITranscribeClient",
    "OpenAIAudioChatClient",
    "GeminiClient",
    "GeminiAudioClient",
    "DeepgramBaseClient",
    "DeepgramNova2Client",
    "DeepgramNova3Client",
    "ElevenLabsTranscribeClient",
    "Qwen3ASRAudioClient",
    "Qwen2AudioClient",
    "ParakeetTDTClient",
    "ParakeetLocalConfig",
    "WhisperLargeV3Client",
    "WhisperLocalConfig",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "OpenAIClient": ("openai_client", "OpenAIClient"),
    "OpenAITranscribeClient": ("openai_client", "OpenAITranscribeClient"),
    "OpenAIAudioChatClient": ("openai_client", "OpenAIAudioChatClient"),
    "GeminiClient": ("gemini_client", "GeminiClient"),
    "GeminiAudioClient": ("gemini_client", "GeminiAudioClient"),
    "DeepgramBaseClient": ("deepgram_client", "DeepgramBaseClient"),
    "DeepgramNova2Client": ("deepgram_client", "DeepgramNova2Client"),
    "DeepgramNova3Client": ("deepgram_client", "DeepgramNova3Client"),
    "ElevenLabsTranscribeClient": ("elevenlabs_client", "ElevenLabsTranscribeClient"),
    "Qwen3ASRAudioClient": ("qwen_client", "Qwen3ASRAudioClient"),
    "Qwen2AudioClient": ("qwen_client", "Qwen2AudioClient"),
    "ParakeetTDTClient": ("parakeet_client", "ParakeetTDTClient"),
    "ParakeetLocalConfig": ("parakeet_client", "ParakeetLocalConfig"),
    "WhisperLargeV3Client": ("whisper_client", "WhisperLargeV3Client"),
    "WhisperLocalConfig": ("whisper_client", "WhisperLocalConfig"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        mod_name, attr = _LAZY_IMPORTS[name]
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
