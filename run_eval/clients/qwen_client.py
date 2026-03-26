"""
Alibaba Qwen ASR API client for ASR evaluation.
"""

import os
import tempfile
from typing import Any, Optional

import dashscope
import numpy as np
from dashscope import MultiModalConversation
from tenacity import retry, stop_after_attempt, wait_fixed
import torch

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory

from transformers import AutoProcessor
from transformers.pipelines.audio_utils import ffmpeg_read

TARGET_RATE = 16000

class Qwen3ASRAudioClient(BaseAPIClient):
    """Qwen3 ASR client using DashScope API."""

    def __init__(self, api_key: str, language: Optional[str] = None):
        assert api_key, "QWEN3_ASR_FLASH_API_KEY (api_key) is required"
        self.api_key = api_key
        self.language = language
        dashscope.base_http_api_url = os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/api/v1"
        )

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(8.0))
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
        Generate transcript from audio using Qwen3 ASR API.

        Args:
            model_name: Use "qwen3-asr-flash" (stable) or a snapshot like "qwen3-asr-flash-2025-09-08"
            system_message: Optional context text for contextual enhancement
            user_message: Ignored by the recognizer (kept for signature parity)
            audio_array: Waveform array (1D, 16kHz)
            request_payload: Ignored (ASR is single-turn)
            **kwargs: Additional parameters like language, enable_itn

        Returns:
            Transcript text
        """
        try:
            assert audio_array is not None, "audio_array must be provided"
            wav_bytes = get_wav_in_memory(audio_array)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(wav_bytes)
                tf.flush()
                local_url = f"file://{tf.name}"

            sys_text = system_message or ""
            messages = [
                {"role": "system", "content": [{"text": sys_text}]},
                {"role": "user", "content": [{"audio": local_url}]},
            ]

            asr_opts = {}
            asr_opts["language"] = self.language
            if "enable_itn" in kwargs and kwargs["enable_itn"] is not None:
                asr_opts["enable_itn"] = bool(kwargs["enable_itn"])

            model_id = (model_name or "qwen3-asr-flash").strip()
            assert model_id.startswith("qwen3-asr"), (
                "Use model='qwen3-asr-flash' (or a qwen3-asr snapshot)."
            )

            resp = MultiModalConversation.call(
                api_key=self.api_key,
                model=model_id,
                messages=messages,
                result_format="message",
                asr_options=asr_opts,
            )

            out = getattr(resp, "output", None) or (
                resp.get("output") if isinstance(resp, dict) else None
            )
            if not out:
                raise RuntimeError(f"Empty ASR output. Raw response: {resp}")

            choices = out.get("choices", [])
            msg = choices[0].get("message", {})
            content = msg.get("content", []) or []

            for part in content:
                if "text" in part and part["text"]:
                    return part["text"].strip()

            raise RuntimeError(f"No transcript text found. Message: {msg}")

        except Exception as e:
            print(f"Retrying after error: {str(e)}")
            raise e

'''
1. we need to load models in bf16
2. Use autocast to prevent auto type promotions due to input in fp32
3. Use flash attentions ?
'''
class Qwen2AudioClient():
    def __init__(self, model_name, accelerator=None):
        from transformers import Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_name, 
                                                                        device_map=accelerator.device, 
                                                                        trust_remote_code=True,
                                                                        torch_dtype=torch.bfloat16,
                                                                        attn_implementation="sdpa"
                                                                        )
        self.model.eval()

  

    @torch.inference_mode()
    def generate_w_audio(self, system_message, user_message, audio_array, accelerator, **GENERATION_CONFIG):
        """
        Single turn audio understanding task, audio in -> text out
        """
        conversation = [
            {'role': 'system', 'content': system_message}, 
            {"role": "user", "content": [
                {"type": "text", "text": user_message},
                {"type": "audio", "audio_url": "placeholder"},
            ]},
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios = [audio_array]
        inputs = self.processor(text=text, audio=audios, return_tensors="pt", padding=True, sampling_rate = TARGET_RATE)
        for k,v in inputs.items():
            inputs[k] = v.to(accelerator.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generate_ids = self.model.generate(**inputs,
                                            temperature=GENERATION_CONFIG["temperature"],
                                            max_new_tokens=GENERATION_CONFIG["max_new_tokens"],
                                            top_p = GENERATION_CONFIG["top_p"],)
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return response

    


class Qwen2AudioPretrainedClient():
    def __init__(self, model_name, accelerator=None):
        from transformers import Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_name,
                                                                        device_map=accelerator.device,
                                                                        trust_remote_code=True,
                                                                        torch_dtype=torch.bfloat16,
                                                                        attn_implementation="sdpa"
                                                                        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = 'left'
        self.sampling_rate = self.processor.feature_extractor.sampling_rate

    def _extract_language_code(self, user_message: str, generation_config: dict) -> str:
        """Extract language code from generation_config or user_message."""
        # Try from generation config first
        lang = generation_config.get("language_code") or generation_config.get("language")
        if lang:
            return lang

        # Try to parse from user_message (e.g., "Please transcribe the audio in english.")
        import re
        lang_patterns = {
            r'\benglish\b': 'en',
            r'\bchinese\b': 'zh',
            r'\bjapanese\b': 'ja',
            r'\bkorean\b': 'ko',
        }
        user_msg_lower = user_message.lower() if user_message else ""
        for pattern, code in lang_patterns.items():
            if re.search(pattern, user_msg_lower):
                return code

        # Default fallback
        return 'en'

    @torch.inference_mode()
    def generate_w_audio(self, system_message=None, user_message=None, audio_array=None, accelerator=None, **GENERATION_CONFIG):
        """
        Single turn audio understanding task, audio in -> text out
        Uses audio_array directly instead of audio_path.

        Compatible with both direct calls and eval_asr.py framework.
        """
        # Handle model_name being passed (from eval_asr.py)
        # It ends up in GENERATION_CONFIG as a kwarg
        _ = GENERATION_CONFIG.pop("model_name", None)

        # Extract language code from various sources
        lang = self._extract_language_code(user_message, GENERATION_CONFIG)
        prompt = "<|audio_bos|><|AUDIO|><|audio_eos|>" + f"Detect the language and recognize the speech: <|{lang}|>"

        input_texts = [prompt]

        # Use audio_array directly - ensure it's float32
        assert audio_array is not None, "audio_array must be provided"
        audio = np.array(audio_array, dtype=np.float32)

        inputs = self.processor(text=input_texts, audios=[audio], sampling_rate=self.sampling_rate, return_tensors="pt", padding=True)

        for k, v in inputs.items():
            inputs[k] = v.to(accelerator.device)

        # Get generation params with defaults
        temperature = GENERATION_CONFIG.get("temperature", 0.2)
        max_new_tokens = GENERATION_CONFIG.get("max_new_tokens", 256)
        top_p = GENERATION_CONFIG.get("top_p", 0.9)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generate_ids = self.model.generate(
                **inputs,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                top_p=top_p,
            )
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return response

    



class Qwen2AudioClient():
    def __init__(self, model_name, accelerator=None):
        from transformers import Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_name, 
                                                                        device_map=accelerator.device, 
                                                                        trust_remote_code=True,
                                                                        torch_dtype=torch.bfloat16,
                                                                        attn_implementation="sdpa"
                                                                        )
        self.model.eval()

  

    @torch.inference_mode()
    def generate_w_audio(self, system_message, user_message, audio_array, accelerator, **GENERATION_CONFIG):
        """
        Single turn audio understanding task, audio in -> text out
        """
        conversation = [
            {'role': 'system', 'content': system_message}, 
            {"role": "user", "content": [
                {"type": "text", "text": user_message},
                {"type": "audio", "audio_url": "placeholder"},
            ]},
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios = [audio_array]
        inputs = self.processor(text=text, audio=audios, return_tensors="pt", padding=True, sampling_rate = TARGET_RATE)
        for k,v in inputs.items():
            inputs[k] = v.to(accelerator.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generate_ids = self.model.generate(**inputs,
                                            temperature=GENERATION_CONFIG["temperature"],
                                            max_new_tokens=GENERATION_CONFIG["max_new_tokens"],
                                            top_p = GENERATION_CONFIG["top_p"],)
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return response

    
