
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from run_eval.clients.base import BaseAPIClient
from run_eval.utils import get_wav_in_memory


@dataclass
class ParakeetLocalConfig:
    model_id: str = "nvidia/parakeet-tdt-0.6b-v3"
    device: Optional[str] = "cuda:0"  # "cuda:0" recommended
    # NeMo models are typically managed by torch internally; dtype tuning is less uniform than HF.
    batch_size: int = 1


class ParakeetTDTClient(BaseAPIClient):
    """
    NeMo-based Parakeet client implementing BaseAPIClient.generate_w_audio.
    """

    def __init__(self, cfg: ParakeetLocalConfig = ParakeetLocalConfig()):
        self.cfg = cfg

        if self.cfg.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.cfg.device

        import nemo.collections.asr as nemo_asr
        
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.cfg.model_id)
        self.model.eval()

        # Move to device if possible
        try:
            self.model = self.model.to(self.device)
        except Exception:
            # Some NeMo wrappers manage device differently; eval() + CUDA availability often suffices.
            pass

    @torch.inference_mode()
    def generate_w_audio(
        self,
        model_name: str,
        system_message: str,
        user_message: str,
        audio_array: np.ndarray,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> str:

        # NeMo transcribe supports numpy arrays directly (single sample or batched). :contentReference[oaicite:10]{index=10}
        out = self.model.transcribe([audio_array], batch_size=int(self.cfg.batch_size))

        if not out:
            return ""

        first = out[0]
        # Common return types: string OR object with `.text`
        if isinstance(first, str):
            return first.strip()
        if hasattr(first, "text"):
            return str(first.text).strip()
        return str(first).strip()
