"""
ASR evaluation CLI.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Set

import click
from dotenv import load_dotenv
from tqdm import tqdm

from run_eval.utils import (
    LANG_CODE_TO_NAME,
    LANG_NAME_TO_CODE,
    RUN_EVAL_DIR,
    RUN_EVAL_ENV_PATH,
    RUN_EVAL_PLANS_PATH,
    ThrottledClient,
    WorkerPool,
    expand_glob,
    get_ground_truth,
    get_request_delay_seconds,
    is_local_model,
    iter_samples_from_path,
    load_audio_array,
    load_resume_state,
    make_results_log_path,
    materialize_env,
    seed_prior_ok_records,
    set_seed,
    setup_signal_handler,
    should_require_nonempty_prediction,
    slim_misc,
    temp_environ,
    write_jsonl,
)


load_dotenv(RUN_EVAL_ENV_PATH)


@dataclass(frozen=True)
class ASREvalConfig:
    model_name: str
    data_path: str
    output_dir: str
    num_samples: Optional[int] = None
    seed: int = 42
    language: str = "en"
    wer_method: str = "cv17"
    resume: bool = True


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 0.2
    top_p: float = 0.9
    max_new_tokens: int = 2048


@dataclass(frozen=True)
class ManifestEntry:
    argv: list[str]
    env: dict[str, str]
    working_dir: Optional[str]
    data_path: str
    output_dir: str
    metadata: dict


def parse_filename(
    parser_type: str, filename: str
) -> tuple[str, str, str, Optional[str]]:
    base = filename.replace(".arrow", "")
    if parser_type == "standard":
        parts = base.split("_", 1)
        if len(parts) != 2:
            raise ValueError(f"Cannot parse: {filename}")
        aug, lang = parts
        return aug, lang, LANG_NAME_TO_CODE.get(lang, lang), None

    if parser_type == "semantic_ood":
        parts = base.split("_")
        if len(parts) < 2:
            raise ValueError(f"Cannot parse: {filename}")
        suffix = "_".join(parts[2:]) if len(parts) > 2 else None
        return parts[0], parts[1], LANG_NAME_TO_CODE.get(parts[1], parts[1]), suffix

    if parser_type == "fleurs":
        match = re.match(r"^([^_]+)_fleurs_([^_]+)_test$", base)
        if not match:
            raise ValueError(f"Cannot parse: {filename}")
        aug, lang_code = match.group(1), match.group(2)
        return aug, LANG_CODE_TO_NAME.get(lang_code, lang_code), lang_code, None

    raise KeyError(f"Unknown parser_type: {parser_type}")


def load_plans() -> dict[str, Any]:
    return json.load(open(RUN_EVAL_PLANS_PATH))


def _resolve_accelerate_config(path_str: str) -> str:
    p = Path(path_str)
    if p.exists():
        return str(p)
    fallback = RUN_EVAL_DIR / "default-accelerate.yml"
    return str(fallback) if fallback.exists() else path_str


def build_command(
    plan_id: str, plan: dict[str, Any], filename: str, parser_type: str
) -> ManifestEntry:
    aug, lang, lang_code, suffix = parse_filename(parser_type, filename)
    data_path = f"{plan['data_dir']}/{filename}"
    output_dir = f"{plan['result_root']}/{aug}_{lang}" + (
        f"_{suffix}" if suffix else ""
    )

    runner_script = str(RUN_EVAL_DIR / "eval.py")
    if plan.get("accelerate"):
        cfg = _resolve_accelerate_config(plan["accelerate"]["config_file"])
        argv = ["accelerate", "launch", "--config_file", cfg, runner_script, "run"]
    else:
        argv = ["python", runner_script, "run"]

    argv.extend(["--plan_id", plan_id, "--filename", filename, "--max_parallel", "1"])
    if plan.get("num_samples") is not None:
        argv.extend(["--num_samples", str(plan["num_samples"])])
    argv.extend(["--result_root", str(plan["result_root"])])

    env = dict(plan.get("env_exports", {}))
    for var_name, source in (plan.get("inline_env_vars") or {}).items():
        if source == "LANGUAGE":
            env[var_name] = lang_code

    return ManifestEntry(
        argv=argv,
        env=env,
        working_dir=str(Path.cwd()),
        data_path=data_path,
        output_dir=output_dir,
        metadata={
            "augmentation": aug,
            "language": lang,
            "language_code": lang_code,
            "suffix": suffix,
        },
    )


def create_client(
    model_name: str, language: str | None = None, accelerator: Any = None
):
    if "gemini" in model_name:
        from run_eval.clients.gemini_client import GeminiAudioClient, GeminiClient

        if model_name in ("gemini-2.5-pro", "gemini-2.5-flash", "gemini-3-pro-preview"):
            return GeminiAudioClient(
                model_name=model_name, api_key=os.getenv("GEMINI_API_KEY")
            )
        return GeminiClient(model_name=model_name, api_key=os.getenv("GEMINI_API_KEY"))

    if "gpt" in model_name or "whisper" in model_name:
        from run_eval.clients.openai_client import (
            OpenAIAudioChatClient,
            OpenAIClient,
            OpenAITranscribeClient,
        )
        from run_eval.clients.whisper_client import WhisperLargeV3Client, WhisperLocalConfig

        if model_name in ("gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"):
            assert os.getenv("OPENAI_ASR_LANGUAGE") is not None, (
                "OPENAI_ASR_LANGUAGE must be set"
            )
            return OpenAITranscribeClient(
                api_key=os.getenv("OPENAI_API_KEY"),
                language=os.getenv("OPENAI_ASR_LANGUAGE", language),
            )
        if model_name in ("gpt-audio", "gpt-audio-preview"):
            return OpenAIAudioChatClient(api_key=os.getenv("OPENAI_API_KEY"))
        if model_name in ("whisper-large-v3",):
            model_id = os.getenv("WHISPER_MODEL_ID", "openai/whisper-large-v3")
            return WhisperLargeV3Client(WhisperLocalConfig(language=language or "en", model_id=model_id))
        return OpenAIClient(api_key=os.getenv("OPENAI_API_KEY"))

    if model_name == "deepgram_v2":
        from run_eval.clients.deepgram_client import DeepgramNova2Client

        return DeepgramNova2Client(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            language=os.getenv("DEEPGRAM_LANGUAGE", language or "en"),
        )

    if model_name in ("deepgram_v3", "deepgram_nova_v3"):
        from run_eval.clients.deepgram_client import DeepgramNova3Client

        return DeepgramNova3Client(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            language=os.getenv("DEEPGRAM_LANGUAGE", language or "en"),
        )

    if model_name in ("scribe_v1", "scribe_v2"):
        from run_eval.clients.elevenlabs_client import ElevenLabsTranscribeClient

        return ElevenLabsTranscribeClient(api_key=os.getenv("ELEVENLABS_API_KEY"))

    if "qwen3-asr-flash" in model_name:
        from run_eval.clients.qwen_client import Qwen3ASRAudioClient

        return Qwen3ASRAudioClient(
            api_key=os.getenv("QWEN3_ASR_FLASH_API_KEY"), language=language
        )

    if "qwen2-audio" in model_name:
        from run_eval.clients.qwen_client import Qwen2AudioPretrainedClient

        hf_model_id = "Qwen/Qwen2-Audio-7B"
        offline = bool(os.getenv("HF_HUB_OFFLINE") or os.getenv("TRANSFORMERS_OFFLINE"))
        model_ref = hf_model_id
        try:
            from huggingface_hub import snapshot_download

            model_ref = snapshot_download(repo_id=hf_model_id, local_files_only=offline)
        except Exception as e:
            if offline:
                raise RuntimeError(
                    f"Offline mode enabled but model not available in cache: {hf_model_id}"
                ) from e
        return Qwen2AudioPretrainedClient(model_ref, accelerator)

    if "parakeet" in model_name:
        from run_eval.clients.parakeet_client import ParakeetTDTClient

        return ParakeetTDTClient()

    raise ValueError(f"Unknown model: {model_name}")


def run_asr_evaluation(
    *,
    client: Any,
    config: ASREvalConfig,
    generation_config: Optional[GenerationConfig] = None,
    max_attempts_per_sample: int = 3,
    max_passes: int = 3,
    sleep_between_passes_seconds: float = 0.2,
    accelerator: Any = None,
) -> None:
    set_seed(config.seed)
    gen = generation_config or GenerationConfig()
    language = config.language or "en"

    system_message = "You are an accurate speech recognition system."
    language_map = {"zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean"}
    if language not in language_map:
        raise NotImplementedError(f"Language not supported: {language}")
    user_message = (
        f"Please transcribe the audio in {language_map.get(language, language)}. "
        "Do not add any additional text that is not in the speech content."
    )
    base_gen_kwargs = {
        "temperature": gen.temperature,
        "top_p": gen.top_p,
        "max_new_tokens": gen.max_new_tokens,
        "language_code": language,
    }

    results_log_path = make_results_log_path(config.output_dir, config.data_path)
    prior_latest, done_ids = load_resume_state(
        resume=bool(config.resume),
        output_dir=config.output_dir,
        data_path=config.data_path,
    )

    retry_ids: Optional[Set[int]] = None
    with open(results_log_path, "w", encoding="utf-8") as log_f:
        seed_prior_ok_records(log_f, prior_latest=prior_latest, done_ids=done_ids)

        for pass_idx in range(1, max_passes + 1):
            next_retry: Set[int] = set()
            for uid, sample in tqdm(
                iter_samples_from_path(
                    config.data_path, num_samples=config.num_samples
                ),
                desc=f"Evaluating {config.model_name} (pass {pass_idx}/{max_passes})",
            ):
                if uid in done_ids:
                    continue
                if retry_ids is not None and uid not in retry_ids:
                    continue

                ground_truth = get_ground_truth(sample)
                misc_slim = slim_misc(sample.get("misc") or {})
                audio_array = load_audio_array(sample, uid)
                gen_kwargs = dict(base_gen_kwargs)
                gen_kwargs["audio_path"] = sample.get("audio_path")

                pred = ""
                status = "error"
                for attempt in range(int(max_attempts_per_sample)):
                    try:
                        pred = client.generate_w_audio(
                            model_name=config.model_name,
                            system_message=system_message,
                            user_message=user_message,
                            audio_array=audio_array,
                            accelerator=accelerator,
                            **gen_kwargs,
                        )
                        pred = "" if pred is None else str(pred)
                        if (
                            should_require_nonempty_prediction(ground_truth)
                            and not pred.strip()
                        ):
                            raise ValueError("Empty prediction for non-empty reference")
                        status = "ok"
                        break
                    except Exception:
                        if attempt + 1 < int(max_attempts_per_sample):
                            time.sleep(0.2)

                rec = {
                    "status": status,
                    "unique_id_eval": uid,
                    "ground_truth": ground_truth or "",
                    "model_prediction": pred if status == "ok" else "",
                    "misc": misc_slim,
                }
                write_jsonl(log_f, rec)
                if status == "ok":
                    done_ids.add(uid)
                else:
                    next_retry.add(uid)

            if not next_retry:
                break
            retry_ids = next_retry
            if pass_idx < max_passes:
                time.sleep(sleep_between_passes_seconds * pass_idx)

    # --- compute metrics from the results file ---
    _compute_and_save_metrics(results_log_path, language, config.wer_method)


def _compute_and_save_metrics(
    results_log_path: str, language: str, wer_method: str
) -> None:
    from run_eval.metrics.corpus_error_rate import get_wer_calculator

    results_path = Path(results_log_path)
    if not results_path.exists():
        return

    records = []
    for line in results_path.read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))

    ok_records = [r for r in records if r.get("status") == "ok"]
    if not ok_records:
        print("No successful predictions — skipping metrics.")
        return

    refs = [r["ground_truth"] for r in ok_records]
    preds = [r["model_prediction"] for r in ok_records]

    calc = get_wer_calculator(wer_method)
    total_dist = 0.0
    total_ref_len = 0.0
    for gt, pred in zip(refs, preds):
        dist, ref_len = calc(gt, pred, language)
        total_dist += dist
        total_ref_len += ref_len

    wer_score = total_dist / total_ref_len if total_ref_len > 0 else 0.0

    metrics = {
        "wer_method": wer_method,
        "language": language,
        "wer": round(wer_score * 100, 2),
        "total_samples": len(records),
        "ok_samples": len(ok_records),
        "error_samples": len(records) - len(ok_records),
    }

    # --- Hallucination Error Rate (HER) via LLM judge ---
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            from run_eval.metrics.hallucination_rate import compute_corpus_hallucination_rate

            print("Computing Hallucination Error Rate (HER) ...")
            her_result = compute_corpus_hallucination_rate(
                predictions=preds, references=refs, api_key=openai_key,
            )
            metrics["her"] = round(her_result.hallucination_rate * 100, 2)
            metrics["her_details"] = {
                "n_hallucination": her_result.n_hallucination,
                "n_non_hallucination": her_result.n_non_hallucination,
                "n_no_error": her_result.n_no_error,
                "n_api_errors": her_result.n_api_errors,
            }
        except Exception as e:
            print(f"HER computation failed: {e}")
    else:
        print("Skipping HER (OPENAI_API_KEY not set).")

    metrics_path = results_path.with_name(
        results_path.name.replace("_results.jsonl", "_metrics.json")
    )
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")

    wer_str = f"WER={metrics['wer']}%"
    her_str = f", HER={metrics['her']}%" if "her" in metrics else ""
    print(f"\nMetrics: {wer_str}{her_str} ({wer_method}, {language}) "
          f"[{len(ok_records)}/{len(records)} samples OK]")
    print(f"Saved to: {metrics_path}")


def _run_single_eval(
    *,
    model_name: str,
    data_path: str,
    output_dir: str,
    num_samples: Optional[int],
    language: str,
    wer_method: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    resume: bool,
    is_local: bool,
) -> None:
    accelerator = None
    if is_local:
        from accelerate import Accelerator
        from accelerate.utils import InitProcessGroupKwargs
        from datetime import timedelta

        accelerator = Accelerator(
            kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=3600000))]
        )

    client = create_client(model_name, language, accelerator)
    delay_s = get_request_delay_seconds(model_name)
    if delay_s > 0:
        client = ThrottledClient(client, delay_s)

    cfg = ASREvalConfig(
        model_name=model_name,
        data_path=data_path,
        output_dir=output_dir,
        num_samples=num_samples,
        seed=seed,
        language=language,
        wer_method=wer_method,
        resume=resume,
    )
    gen = GenerationConfig(
        temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens
    )
    run_asr_evaluation(
        client=client, config=cfg, generation_config=gen, accelerator=accelerator
    )


def _eval_one_file(plan: dict[str, Any], filename: str) -> None:
    model_name = plan["model_name"]
    aug, lang, lang_code, suffix = parse_filename(plan["parser_type"], filename)
    data_path = f"{plan['data_dir']}/{filename}"
    output_dir = f"{plan['result_root']}/{aug}_{lang}" + (
        f"_{suffix}" if suffix else ""
    )

    env_updates: dict[str, str] = {}
    env_updates.update(materialize_env(plan.get("env_exports", {}), os.environ.copy()))
    for var_name, source in (plan.get("inline_env_vars") or {}).items():
        if source == "LANGUAGE":
            env_updates[var_name] = lang_code

    with temp_environ(env_updates):
        _run_single_eval(
            model_name=model_name,
            data_path=data_path,
            output_dir=output_dir,
            num_samples=plan.get("num_samples"),
            language=lang_code,
            wer_method=plan["wer_method"],
            seed=int(plan.get("seed", 42)),
            temperature=0.2,
            top_p=0.9,
            max_new_tokens=2048,
            resume=True,
            is_local=is_local_model(model_name),
        )


@click.group()
def cli():
    pass


@cli.command("list")
def list_plans():
    for plan_id, p in sorted(load_plans().items()):
        print(f"{plan_id}: {p['model_name']} ({p['parser_type']})")


@cli.command()
@click.option("--plan_id", required=True)
@click.option("--max_parallel", type=int)
@click.option("--dry_run", is_flag=True)
@click.option("--limit", type=int)
@click.option("--fail_fast", is_flag=True)
@click.option("--num_samples", type=int, default=None)
@click.option("--result_root", type=str, default=None)
@click.option("--filename", type=str, default=None)
def run(
    plan_id: str,
    max_parallel: Optional[int],
    dry_run: bool,
    limit: Optional[int],
    fail_fast: bool,
    num_samples: Optional[int],
    result_root: Optional[str],
    filename: Optional[str],
):
    plans = load_plans()
    if plan_id not in plans:
        raise SystemExit(1)
    plan = dict(plans[plan_id])
    if result_root:
        plan["result_root"] = result_root
    if num_samples is not None:
        plan["num_samples"] = int(num_samples)

    if filename:
        if dry_run:
            print(f"{plan_id}: {filename}")
            return
        _eval_one_file(plan, filename)
        return

    files = expand_glob(plan["data_dir"])
    if limit:
        files = files[:limit]
    if not files:
        return

    if dry_run:
        for f in files:
            print(f"{plan_id}: {f}")
        return

    parallel = int(max_parallel or plan.get("max_parallel", 1))
    if parallel <= 1:
        for f in files:
            try:
                _eval_one_file(plan, f)
            except Exception:
                if fail_fast:
                    raise
        return

    commands = [
        ManifestEntry(
            argv=build_command(plan_id, plan, f, plan["parser_type"]).argv,
            env=dict(plan.get("env_exports", {})),
            working_dir=str(Path.cwd()),
            data_path=f"{plan['data_dir']}/{f}",
            output_dir="",
            metadata={},
        )
        for f in files
    ]
    pool = WorkerPool(max_parallel=parallel, fail_fast=fail_fast)
    setup_signal_handler(pool)
    for cmd in commands:
        pool.submit(cmd)
    pool.wait_all()
    success, failed = pool.summary()
    print(f"Done: {success} success, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    cli()
