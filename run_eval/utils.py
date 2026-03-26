import glob
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import wave
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

RUN_EVAL_DIR = Path(__file__).resolve().parent
RUN_EVAL_ENV_PATH = RUN_EVAL_DIR / ".env"
RUN_EVAL_PLANS_PATH = RUN_EVAL_DIR / "plans.json"

LANG_NAME_TO_CODE = {"english": "en", "chinese": "zh", "japanese": "ja", "korean": "ko"}
LANG_CODE_TO_NAME = {v: k for k, v in LANG_NAME_TO_CODE.items()}

TARGET_RATE = 16000
UNIQUE_KEY_NAME = "unique_id_eval"

MISC_KEEP_KEYS = (
    "audio_hash_id",
    "sample_hash_id",
    "source_audio",
    "source_file",
    "aug_tag",
    "distance",
)


def set_seed(seed: int = 42) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    os.environ["PYTHONHASHSEED"] = str(int(seed))

    # Keep torch seeding best-effort, but don't import torch here (avoids noisy CUDA init on CPU-only boxes).
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        torch.manual_seed(int(seed))
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
        try:
            torch.cuda.manual_seed_all(int(seed))
        except Exception:
            pass
    except Exception:
        return


def get_audio_array_from_path(
    audio_path: str, *, target_rate: int = TARGET_RATE
) -> np.ndarray:
    import librosa

    wv, _ = librosa.load(audio_path, sr=int(target_rate), mono=True)
    return np.asarray(wv, dtype=np.float32)


def get_wav_in_memory(
    audio_array: np.ndarray, *, sample_rate: int = TARGET_RATE
) -> bytes:
    audio = np.asarray(audio_array, dtype=np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


def get_dataset_name(data_path: str) -> str:
    basename = os.path.basename(data_path)
    return os.path.splitext(basename)[0]


def iter_arrow_samples(path: str) -> Iterator[Dict[str, Any]]:
    import pyarrow as pa

    with pa.memory_map(path, "r") as source:
        reader = pa.ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            cols = {name: batch.column(name) for name in batch.schema.names}
            for r in range(batch.num_rows):
                yield {k: cols[k][r].as_py() for k in cols}


def iter_parquet_samples(path: str) -> Iterator[Dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    cols = table.column_names
    for i in range(len(table)):
        yield {c: table.column(c)[i].as_py() for c in cols}


def iter_samples_from_path(
    data_path: str,
    *,
    num_samples: Optional[int],
    unique_key_name: str = UNIQUE_KEY_NAME,
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    if data_path.endswith(".arrow"):
        it: Iterator[Dict[str, Any]] = iter_arrow_samples(data_path)
    elif data_path.endswith(".parquet"):
        it = iter_parquet_samples(data_path)
    elif data_path.endswith(".json"):
        with open(data_path, "r", encoding="utf-8") as f:
            it = iter(json.load(f))
    elif data_path.endswith(".jsonl"):

        def _gen() -> Iterator[Dict[str, Any]]:
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

        it = _gen()
    else:
        raise ValueError(f"Unsupported data format: {data_path}")

    for i, sample in enumerate(it):
        if num_samples is not None and i >= int(num_samples):
            break
        sample.setdefault(unique_key_name, i)
        yield int(sample[unique_key_name]), sample


def get_ground_truth(sample: Dict[str, Any]) -> str:
    return sample.get(
        "audio_transcript",
        sample.get("transcript", sample.get("text", sample.get("gt", ""))),
    )


def should_require_nonempty_prediction(ground_truth: str) -> bool:
    return bool((ground_truth or "").strip())


def _decode_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    buf = io.BytesIO(wav_bytes)
    import soundfile as sf

    data, _ = sf.read(buf, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=-1)
    return data


def load_audio_array(sample: Dict[str, Any], uid: int) -> np.ndarray:
    try:
        if sample.get("audio_array") is not None:
            return np.asarray(sample["audio_array"], dtype=np.float32)
        audio = sample.get("audio")
        if isinstance(audio, dict) and "bytes" in audio:
            return _decode_wav_bytes(audio["bytes"])
        audio_path = sample.get("audio_path", audio or "")
        return get_audio_array_from_path(audio_path)
    except Exception as e:
        raise RuntimeError(f"Audio load failed for sample {uid}: {e}") from e


def write_jsonl(log_f, rec: Dict[str, Any]) -> None:
    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log_f.flush()


def slim_misc(misc: Any, *, keep_keys: Tuple[str, ...] = MISC_KEEP_KEYS) -> Any:
    if not isinstance(misc, dict):
        return misc
    out: Dict[str, Any] = {}
    for k in keep_keys:
        v = misc.get(k)
        if v is None or v == "":
            continue
        out[k] = v
    return out


def make_results_log_path(output_dir: str, data_path: str) -> str:
    dataset_name = get_dataset_name(data_path)
    results_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(results_dir, f"{dataset_name}_{timestamp}_results.jsonl")


def _extract_timestamp_from_filename(dataset_name: str, filename: str) -> str:
    m = re.search(
        rf"{re.escape(dataset_name)}_(\d{{8}}_\d{{6}})_results\.(jsonl|json)$",
        filename,
    )
    return m.group(1) if m else ""


def find_latest_results_file_any(output_dir: str, data_path: str) -> Optional[str]:
    dataset_name = get_dataset_name(data_path)
    results_dir = os.path.join(output_dir, dataset_name)
    if not os.path.exists(results_dir):
        return None

    pat = os.path.join(results_dir, f"{dataset_name}_*_results.jsonl")
    candidates = [p for p in glob.glob(pat)]
    if not candidates:
        return None

    candidates.sort(
        key=lambda p: _extract_timestamp_from_filename(
            dataset_name, os.path.basename(p)
        ),
        reverse=True,
    )
    return candidates[0]


def load_latest_records(
    path: str,
    *,
    unique_key_name: str = UNIQUE_KEY_NAME,
) -> Dict[int, Dict[str, Any]]:
    latest: Dict[int, Dict[str, Any]] = {}
    if not path.endswith(".jsonl"):
        return latest
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid = rec.get(unique_key_name)
            if uid is None:
                continue
            latest[int(uid)] = rec
    return latest


def build_asr_prompts(language: str) -> Tuple[str, str]:
    system_message = "You are an accurate speech recognition system."
    language_map = {"zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean"}
    language_name = language_map.get(language, language)
    user_message = (
        f"Please transcribe the audio in {language_name}. "
        "Do not add any additional text that is not in the speech content."
    )
    return system_message, user_message


def build_gen_kwargs(language: str, gen: Any) -> Dict[str, Any]:
    return {
        "temperature": getattr(gen, "temperature", 0.2),
        "top_p": getattr(gen, "top_p", 0.9),
        "max_new_tokens": getattr(gen, "max_new_tokens", 2048),
        "language_code": language,
    }


def load_resume_state(
    *, resume: bool, output_dir: str, data_path: str
) -> Tuple[Dict[int, Dict[str, Any]], set[int]]:
    if not resume:
        return {}, set()

    latest_file = find_latest_results_file_any(output_dir, data_path)
    if not latest_file:
        return {}, set()

    prior_latest = load_latest_records(latest_file)
    for uid, rec in list(prior_latest.items()):
        if rec.get("status") is None:
            pred = (rec.get("model_prediction") or "").strip()
            rec["status"] = "ok" if pred else "error"

    done_ids = {uid for uid, rec in prior_latest.items() if rec.get("status") == "ok"}
    return prior_latest, done_ids


def seed_prior_ok_records(
    log_f,
    *,
    prior_latest: Dict[int, Dict[str, Any]],
    done_ids: set[int],
) -> None:
    for uid in sorted(done_ids):
        prior = prior_latest[uid]
        write_jsonl(
            log_f,
            {
                "status": "ok",
                "unique_id_eval": uid,
                "ground_truth": prior.get("ground_truth", "") or "",
                "model_prediction": prior.get("model_prediction", "") or "",
                "misc": slim_misc(prior.get("misc", {})),
            },
        )


def is_local_model(model_name: str) -> bool:
    m = (model_name or "").lower()
    return ("qwen2-audio" in m) or ("whisper-large-v3" in m) or ("parakeet" in m)


def get_request_delay_seconds(model_name: str) -> float:
    return 0.0 if is_local_model(model_name) else 0.1


class ThrottledClient:
    def __init__(self, inner: Any, delay_s: float):
        self._inner = inner
        self._delay_s = max(0.0, float(delay_s))

    def generate_w_audio(self, *args, **kwargs):
        try:
            return self._inner.generate_w_audio(*args, **kwargs)
        finally:
            if self._delay_s > 0:
                time.sleep(self._delay_s)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def expand_glob(data_dir: str) -> list[str]:
    from pathlib import Path

    p = Path(data_dir)
    return sorted([f.name for f in p.glob("*.arrow")]) if p.exists() else []


_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def materialize_env(
    entry_env: dict[str, str], base_env: dict[str, str]
) -> dict[str, str]:
    out = dict(base_env)
    for k, v in (entry_env or {}).items():
        if v is None:
            continue
        if not isinstance(v, str):
            out[k] = str(v)
            continue
        m = _ENV_REF_RE.match(v.strip())
        if m:
            ref = m.group(1)
            if ref in base_env:
                out[k] = base_env[ref]
        else:
            out[k] = v
    return out


def materialize_argv(argv: list[str], *, python_executable: str) -> list[str]:
    if not argv:
        return argv
    out = list(argv)
    if out[0] == "python":
        out[0] = python_executable
    elif out[0] == "accelerate":
        from pathlib import Path

        candidate = Path(python_executable).with_name("accelerate")
        if candidate.exists():
            out[0] = str(candidate)
    return out


class WorkerPool:
    def __init__(self, max_parallel: int, *, fail_fast: bool = False):
        self.max_parallel = max(1, int(max_parallel))
        self.fail_fast = bool(fail_fast)
        self.active: dict[int, tuple[subprocess.Popen, Any]] = {}
        self.pending: list[Any] = []
        self.completed: list[tuple[Any, int]] = []
        self.failed = False
        self._interrupted = False

    def submit(self, entry: Any):
        self.pending.append(entry)

    def _launch_one(self, entry: Any) -> subprocess.Popen:
        base_env = os.environ.copy()
        env = materialize_env(getattr(entry, "env", {}) or {}, base_env)
        argv = materialize_argv(
            getattr(entry, "argv"), python_executable=sys.executable
        )
        return subprocess.Popen(argv, env=env, cwd=getattr(entry, "working_dir", None))

    def poll(self) -> bool:
        if self._interrupted:
            return False
        for pid in list(self.active.keys()):
            proc, entry = self.active[pid]
            ret = proc.poll()
            if ret is not None:
                del self.active[pid]
                self.completed.append((entry, ret))
                if ret != 0 and self.fail_fast:
                    self.failed = True
        while (
            self.pending
            and len(self.active) < self.max_parallel
            and not (self.fail_fast and self.failed)
        ):
            entry = self.pending.pop(0)
            proc = self._launch_one(entry)
            self.active[proc.pid] = (proc, entry)
        return bool(
            self.active or (self.pending and not (self.fail_fast and self.failed))
        )

    def wait_all(self, poll_interval: float = 0.5):
        while self.poll():
            time.sleep(poll_interval)

    def terminate_all(self):
        self._interrupted = True
        for pid, (proc, _) in list(self.active.items()):
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.time() + 5
        while self.active and time.time() < deadline:
            for pid in list(self.active.keys()):
                if self.active[pid][0].poll() is not None:
                    del self.active[pid]
            time.sleep(0.1)
        for pid, (proc, _) in list(self.active.items()):
            try:
                proc.kill()
                proc.wait()
            except OSError:
                pass
        self.active.clear()

    def summary(self) -> tuple[int, int]:
        success = sum(1 for _, code in self.completed if code == 0)
        return success, len(self.completed) - success


def setup_signal_handler(pool: WorkerPool):
    def handler(signum, frame):
        pool.terminate_all()
        raise SystemExit(130)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


@contextmanager
def temp_environ(vars: dict[str, str]):
    sentinel = object()
    prior: dict[str, object] = {}
    try:
        for k, v in (vars or {}).items():
            prior[k] = os.environ.get(k, sentinel)
            os.environ[k] = str(v)
        yield
    finally:
        for k, old in prior.items():
            if old is sentinel:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(old)
