"""
OpenAI API clients for ASR evaluation.
"""

import base64
import tempfile
from typing import Any, Optional

import numpy as np
import openai
from tenacity import retry, stop_after_attempt, wait_fixed

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory


class OpenAIClient(BaseAPIClient):
    """OpenAI chat client with audio input support."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        if base_url is not None:
            self.client = openai.Client(api_key=api_key, base_url=base_url)
        else:
            self.client = openai.Client(api_key=api_key)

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
        """Generate response from audio input using OpenAI API."""
        try:
            if request_payload is None:
                audio_bytes = get_wav_in_memory(audio_array)
                encoded_audio_string = base64.b64encode(audio_bytes).decode("utf-8")
                request_payload = [
                    {"role": "system", "content": system_message},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_message},
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": encoded_audio_string,
                                    "format": "wav",
                                },
                            },
                        ],
                    },
                ]

            if model_name.startswith("gpt-5"):
                extra_args = {
                    "max_completion_tokens": kwargs.get("max_new_tokens", 2048),
                    "temperature": 1.0,
                }
            else:
                extra_args = {
                    "max_tokens": kwargs.get("max_new_tokens", 2048),
                    "temperature": kwargs.get("temperature", 0.2),
                    "top_p": kwargs.get("top_p", 0.9),
                }

            completion = self.client.chat.completions.create(
                model=model_name,
                messages=request_payload,
                **extra_args,
            )
            response = completion.choices[0].message.content
            return response

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            raise e


class OpenAITranscribeClient(BaseAPIClient):
    """OpenAI transcribe client using Whisper API. No system prompt is used."""

    def __init__(
        self,
        api_key: str,
        language: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.language = language
        if base_url is not None:
            self.client = openai.Client(api_key=api_key, base_url=base_url)
        else:
            self.client = openai.Client(api_key=api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0.5))
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript from audio using OpenAI Whisper API."""
        try:
            audio_bytes = get_wav_in_memory(audio_array)
            with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
                tf.write(audio_bytes)
                tf.flush()
                with open(tf.name, "rb") as fh:
                    transcript = self.client.audio.transcriptions.create(
                        file=fh,
                        model=model_name,
                        language=self.language,
                        response_format="text",
                    )
            return transcript

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            raise e


class OpenAIAudioChatClient(BaseAPIClient):
    """OpenAI chat client with audio support. Uses system prompt for ASR instructions."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        if base_url is not None:
            self.client = openai.Client(api_key=api_key, base_url=base_url)
        else:
            self.client = openai.Client(api_key=api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0.5))
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate response from audio using OpenAI Audio Chat API."""
        try:
            if request_payload is None:
                audio_bytes = get_wav_in_memory(audio_array)
                encoded_audio_string = base64.b64encode(audio_bytes).decode("utf-8")
                request_payload = [
                    {"role": "system", "content": system_message},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_message},
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": encoded_audio_string,
                                    "format": "wav",
                                },
                            },
                        ],
                    },
                ]

            if model_name.startswith("gpt-5"):
                extra_args = {
                    "max_completion_tokens": kwargs.get("max_new_tokens", 2048),
                    "temperature": 1.0,
                }
            else:
                extra_args = {
                    "max_tokens": kwargs.get("max_new_tokens", 2048),
                    "temperature": kwargs.get("temperature", 0.1),
                    "top_p": kwargs.get("top_p", 0.9),
                }

            completion = self.client.chat.completions.create(
                model=model_name,
                messages=request_payload,
                **extra_args,
            )
            response = completion.choices[0].message.content
            return response

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            raise e
