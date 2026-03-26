"""
Google Gemini API clients for ASR evaluation.
"""

import os
import tempfile
from typing import Any, Optional

import numpy as np
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_fixed

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory

class GeminiClient(BaseAPIClient):
    """Gemini API client with audio input support and thinking budget."""

    def __init__(
        self,
        api_key: str,
        model_name:str,
        is_file_upload: bool = False,
        thinking_budget: Optional[int] = 128,
    ):
        self.client = genai.Client(api_key=api_key)
        self.is_file_upload = is_file_upload
        self.safety_settings = [
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
        ]
        self.model_name = model_name
        include_thoughts = False
        if "2.5" in model_name:
            self.thinking_config = (
                types.ThinkingConfig(include_thoughts=include_thoughts, thinking_budget=thinking_budget)
            )
        elif "3" in model_name:
            self.thinking_config = types.ThinkingConfig(include_thoughts=include_thoughts, thinking_level="low")
        else:
            self.thinking_config = None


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
        """Generate response from audio input using Gemini API."""
        try:
            generation_config = types.GenerateContentConfig(
                system_instruction=system_message,
                max_output_tokens=kwargs.get("max_new_tokens", 2048),
                temperature=kwargs.get("temperature", 0.2),
                top_p=kwargs.get("top_p", 0.9),
                safety_settings=self.safety_settings,
                thinking_config=self.thinking_config,
            )

            if request_payload is None:
                wav_audio_bytes = get_wav_in_memory(audio_array)

                if self.is_file_upload:
                    with tempfile.NamedTemporaryFile(suffix=".wav") as temp_file:
                        print(f"Saving audio to {temp_file.name}")
                        temp_file.write(wav_audio_bytes)
                        fil_cloud = self.client.files.upload(file=temp_file.name)
                        request_payload = [user_message, fil_cloud]
                else:
                    request_payload = [
                        user_message,
                        types.Part.from_bytes(data=wav_audio_bytes, mime_type="audio/wav"),
                    ]

            response = self.client.models.generate_content(
                model=model_name,
                contents=request_payload,
                config=generation_config,
            )

            if response.text is None:
                raise ValueError("Empty response received from generate_w_audio.")
           
            return response.text

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            if "400 Request payload size exceeds the limit" in str(e):
                self.is_file_upload = True
            raise e


class GeminiAudioClient(BaseAPIClient):
    """Specialized Gemini client for audio processing with robust error handling."""

    def __init__(
        self,
        api_key: str,
        model_name:str,
        is_file_upload: bool = False,
        thinking_budget: Optional[int] = 128,
    ):
        self.client = genai.Client(api_key=api_key)
        self.is_file_upload = is_file_upload
        self.model_name = model_name
        self.safety_settings = [
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
        ]

        include_thoughts = False
        if "2.5-pro" in model_name:
            self.thinking_config = (
                types.ThinkingConfig(include_thoughts=include_thoughts, thinking_budget=thinking_budget)
            )
        elif "3-pro" in model_name:
            self.thinking_config = types.ThinkingConfig(include_thoughts=include_thoughts, thinking_level="low")
        else:
            raise Exception("Thinking config is not set. Only 2.5-pro and 3-pro are supported.")


    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0.2))
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: Optional[np.ndarray],
        request_payload: Optional[Any] = None,
        **kwargs,
    ) -> str:
        """Generate transcript from audio using Gemini API with robust parsing."""
        try:
            generation_config = types.GenerateContentConfig(
                system_instruction=system_message,
                max_output_tokens=kwargs.get("max_new_tokens", 2048),
                temperature=kwargs.get("temperature", 0.2),
                top_p=kwargs.get("top_p", 0.9),
                safety_settings=self.safety_settings,
                thinking_config=self.thinking_config,
            )

            if request_payload is None:
                wav_audio_bytes = get_wav_in_memory(audio_array)

                if self.is_file_upload:
                    with tempfile.NamedTemporaryFile(suffix=".wav") as temp_file:
                        print(f"Saving audio to {temp_file.name}")
                        temp_file.write(wav_audio_bytes)
                        fil_cloud = self.client.files.upload(file=temp_file.name)
                        request_payload = [user_message, fil_cloud]
                else:
                    request_payload = [
                        user_message,
                        types.Part.from_bytes(
                            data=wav_audio_bytes,
                            mime_type=os.getenv("GEMINI_API_EVAL_SAMPLE_MIME", "audio/wav"),
                        ),
                    ]

            response = self.client.models.generate_content(
                model=model_name,
                contents=request_payload,
                config=generation_config,
            )

            for cand in getattr(response, "candidates", []) or []:
                content = getattr(cand, "content", None)
                for part in getattr(content, "parts", None) or []:
                    t = getattr(part, "text", None)

                    return t.strip()
            raise Exception("No response from Gemini API")

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            if "400 Request payload size exceeds the limit" in str(e):
                self.is_file_upload = True
            raise e
