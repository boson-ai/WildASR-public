<h1 align="center">WildASR</h1>

<p align="center">
  Official repository for <em>Back to Basics: Revisiting ASR in the Age of Voice Agents</em>
</p>

## About

WildASR is a multilingual (four-language) diagnostic benchmark that provides systematic, factor-isolated evaluation of ASR robustness under real-world out-of-distribution (OOD) conditions. All source audio comes from **real human speech** rather than TTS-generated data. To systematically isolate failure modes, we decompose robustness into three axes: **Environmental Degradation** (the *where*), **Demographic Shift** (the *who*), and **Linguistic Diversity** (the *what*). We observe large, uneven robustness failures and frequent **hallucinated (unspoken) content** under partial/degraded inputs, posing safety risks for downstream voice agents.

**Dataset**: [bosonai/WildASR on Hugging Face](https://huggingface.co/datasets/bosonai/WildASR)

<p align="center">
  <img src="figure/fig1_robustness.png" width="90%" alt="Figure 1: Multilingual ASR robustness under real-world distribution shifts">
</p>

**Figure 1**: Multilingual ASR robustness under real-world distribution shifts in WildASR. We evaluate seven ASR systems across four languages and aggregate performance over three OOD dimensions. The horizontal line denotes the in-distribution human-parity reference (5.7%), defined as the average WER on the FLEURS test set across all models and languages. The sharp and uneven degradation across OOD conditions shows that human-parity performance on in-distribution data does not reliably transfer to real-world settings.

<p align="center">
  <img src="figure/fig2_heatmap.png" width="90%" alt="Figure 2: Error heatmap for seven ASR models">
</p>

**Figure 2**: Error heatmap for seven ASR models on WildASR. Each cell visualizes error rate (WER for EN and CER for CJK), with lighter colors indicating lower error. This patchy landscape reveals that ASR systems still exhibit large performance degradation and uneven robustness gaps.

## Evaluation Dimensions

| Dimension | Examples |
|-----------|----------|
| Environmental Degradation | Reverberation, far-field, phone codec, noise gap, clipping |
| Demographic Shift | Children, older adults, accented speech |
| Linguistic Diversity | Short utterances, incomplete audio, code-switching |

## Supported Models

| Model | Type | Required Env Vars |
|-------|------|-------------------|
| `whisper-large-v3` | Local (HuggingFace) | GPU, optionally `WHISPER_MODEL_ID` for local path |
| `qwen2-audio` | Local (HuggingFace) | GPU |
| `parakeet` | Local (NeMo) | GPU |
| `gpt-4o-transcribe` | OpenAI API | `OPENAI_API_KEY`, `OPENAI_ASR_LANGUAGE` |
| `gpt-audio` | OpenAI API | `OPENAI_API_KEY` |
| `gemini-2.5-pro` | Google API | `GEMINI_API_KEY` |
| `gemini-3-pro-preview` | Google API | `GEMINI_API_KEY` |
| `deepgram_v2` | Deepgram API | `DEEPGRAM_API_KEY` |
| `scribe_v1` / `scribe_v2` | ElevenLabs API | `ELEVENLABS_API_KEY` |
| `qwen3-asr-flash` | DashScope API | `QWEN3_ASR_FLASH_API_KEY` |

## Quick Start

### 1. Install

```bash
pip install -e ".[all]"
```

Or with Docker:

```bash
docker build -t wildasr-eval .
```

### 2. Download the dataset

```python
from datasets import load_dataset

ds = load_dataset("bosonai/WildASR")
```

Or download parquet files directly from the [dataset page](https://huggingface.co/datasets/bosonai/WildASR).

### 3. Run evaluation

**Directly with Python** (e.g., Whisper with a local model):

```bash
export WHISPER_MODEL_ID=/path/to/whisper-large-v3  # optional, defaults to HF hub

python -c "
from run_eval.eval import create_client, run_asr_evaluation, ASREvalConfig, GenerationConfig

client = create_client('whisper-large-v3', 'en')
cfg = ASREvalConfig(
    model_name='whisper-large-v3',
    data_path='path/to/environment_degradation__en__fleurs_clean_en-00000-of-00001.parquet',
    output_dir='results/whisper-large-v3',
    num_samples=None,  # None = all samples
    seed=42,
    language='en',
    wer_method='qwen',
)
run_asr_evaluation(client=client, config=cfg)
"
```

**With an API model** (e.g., GPT-4o Transcribe):

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_ASR_LANGUAGE=en

python -c "
from run_eval.eval import create_client, run_asr_evaluation, ASREvalConfig

client = create_client('gpt-4o-transcribe', 'en')
cfg = ASREvalConfig(
    model_name='gpt-4o-transcribe',
    data_path='path/to/your_data.parquet',
    output_dir='results/gpt-4o-transcribe',
    language='en',
    wer_method='qwen',
)
run_asr_evaluation(client=client, config=cfg)
"
```

**With Docker**:

```bash
docker run --rm --gpus device=0 \
  -v /path/to/data:/data:ro \
  -v /path/to/output:/output \
  -v /path/to/whisper-large-v3:/models/whisper-large-v3:ro \
  -e WHISPER_MODEL_ID=/models/whisper-large-v3 \
  -e OPENAI_API_KEY=sk-... \
  -e GEMINI_API_KEY=... \
  wildasr-eval python -c "
from run_eval.eval import create_client, run_asr_evaluation, ASREvalConfig
client = create_client('whisper-large-v3', 'en')
cfg = ASREvalConfig(
    model_name='whisper-large-v3',
    data_path='/data/environment_degradation__en__fleurs_clean_en-00000-of-00001.parquet',
    output_dir='/output/results/whisper-large-v3',
    language='en',
    wer_method='qwen',
)
run_asr_evaluation(client=client, config=cfg)
"
```

## Output

Each evaluation run produces two files per data split:

- `*_results.jsonl` — per-sample predictions:
  ```json
  {"status": "ok", "unique_id_eval": 0, "ground_truth": "...", "model_prediction": "...", "misc": {...}}
  ```

- `*_metrics.json` — aggregated metrics:
  ```json
  {
    "wer_method": "qwen",
    "language": "en",
    "wer": 10.34,
    "her": 40.0,
    "total_samples": 5,
    "ok_samples": 5,
    "error_samples": 0,
    "her_details": {
      "n_hallucination": 2,
      "n_non_hallucination": 1,
      "n_no_error": 2,
      "n_api_errors": 0
    }
  }
  ```

### Metrics

- **WER** (Word Error Rate): Computed per-sample then aggregated. Three normalization methods available: `qwen`, `cv17`, `seed_tts`.
- **HER** (Hallucination Error Rate): Uses an LLM judge (GPT-4o-mini by default) to classify each prediction as *Hallucination Error*, *Non-Hallucination Error*, or *No Error*. Requires `OPENAI_API_KEY`.

## Project Structure

```
WildASR-public/
├── figure/                  # Paper figures
├── run_eval/
│   ├── eval.py              # Main evaluation entry point
│   ├── utils.py             # Data loading, audio processing utilities
│   ├── plans.json           # Pre-configured evaluation plans
│   ├── clients/             # ASR model client implementations
│   │   ├── openai_client.py
│   │   ├── gemini_client.py
│   │   ├── deepgram_client.py
│   │   ├── elevenlabs_client.py
│   │   ├── qwen_client.py
│   │   ├── whisper_client.py
│   │   └── parakeet_client.py
│   └── metrics/
│       ├── corpus_error_rate.py    # WER/CER/MER computation
│       └── hallucination_rate.py   # LLM-based hallucination detection
├── Dockerfile
├── pyproject.toml
├── LICENSE
└── README.md
```

## Data Format

WildASR uses HuggingFace-compatible parquet files with the following schema:

| Column | Type | Description |
|--------|------|-------------|
| `audio` | `Audio` (sampling_rate=16000) | WAV audio bytes |
| `transcript` | `string` | Ground-truth transcription |
| `audio_hash_id` | `string` | Unique sample identifier |
| `duration` | `float` | Audio duration in seconds |
| `gender` | `string` | Speaker gender |
| `speaker_id` | `string` | Speaker identifier |
| `category` | `string` | `environment_degradation` / `demographic_shift` / `linguistic_diversity` |
| `subset` | `string` | Specific test condition (e.g., `fleurs_noise_gap`) |
| `language` | `string` | Language code (e.g., `en`, `zh`, `ja`, `ko`) |

## Reference

```bibtex
@misc{wildasr2026,
  title   = {Back to Basics: Revisiting ASR in the Age of Voice Agents},
  author  = {Geeyang Tay and Wentao Ma and Jaewon Lee and Yuzhi Tang and Daniel Lee and Weisu Yin and Dongming Shen and Silin Meng and Yi Zhu and Mu Li and Alex Smola},
  year    = {2026},
  note    = {arXiv:2603.25727}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
