from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from run_eval.clients.base import BaseAPIClient


@dataclass
class WhisperLocalConfig:
    language: str
    model_id: str = "openai/whisper-large-v3"

    revision: Optional[str] = None  # pin commit hash for publications
    device: Optional[str] = None    # e.g. "cuda", "cuda:0", "cpu"
    dtype: Optional[str] = None     # "float16" | "float32"
    task: str = "transcribe"        # "transcribe" | "translate"


class WhisperLargeV3Client(BaseAPIClient):
    def __init__(self, cfg: WhisperLocalConfig):
        self.cfg = cfg

        if self.cfg.device is None:
            self.device = "cuda:0"
        else:
            self.device = self.cfg.device

        torch_dtype = torch.bfloat16
        

        self.processor = AutoProcessor.from_pretrained(
            self.cfg.model_id,
            revision=self.cfg.revision,
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.cfg.model_id,
            revision=self.cfg.revision,
            torch_dtype=torch_dtype,
            use_safetensors=True,
            attn_implementation="sdpa"

        ).to(self.device)
        self.model.eval()

        self.sampling_rate = int(self.processor.feature_extractor.sampling_rate)

    @torch.inference_mode()
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: np.ndarray,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> str:
        # NOTE: model_name is accepted for compatibility.

        inputs = self.processor(
            audio_array,
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs = {
            "task": self.cfg.task,
        }
        # we need to pass language
        gen_kwargs["language"] = self.cfg.language
        temperature = kwargs["temperature"]
        top_p = kwargs["top_p"]

        assert temperature == 0.2
        assert top_p == 0.9
        
        if temperature and temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": float(temperature), "top_p": float(top_p)})
        else:
            gen_kwargs.update({"do_sample": False})
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_ids = self.model.generate(**inputs, **gen_kwargs)
        text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        return text
