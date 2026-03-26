"""
Abstract base class for API clients.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class BaseAPIClient(ABC):
    """Abstract base class for all API clients."""

    @abstractmethod
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """
        Generate response from audio input.

        Args:
            model_name: Name of the model to use
            system_message: System prompt for the model
            user_message: User message/prompt
            audio_array: Audio waveform as numpy array (1D, 16kHz)
            request_payload: Optional pre-formatted request payload
            **kwargs: Additional generation parameters

        Returns:
            Generated text response (transcript for ASR)
        """
        pass
