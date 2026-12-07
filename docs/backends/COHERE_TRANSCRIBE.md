# Cohere Transcribe

hyprwhspr runs two generations of Cohere's speech model as separate backends:

- **Cohere Transcribe 2.0** (`cohere-transcribe-2`): Nano or full, language auto-detection, no Hugging Face token. [Details below](#cohere-transcribe-20).
- **Cohere Transcribe 03-2026** (`cohere-transcribe`): the original release, described first.

`hyprwhspr setup` → **Cohere** offers both. They need different transformers releases, so switching between them rebuilds the backend environment.

## Cohere Transcribe 03-2026

A 2B-parameter speech model for 14 languages. Runs on CPU or NVIDIA GPU; a GPU is recommended for faster transcription. See Cohere’s [release benchmarks](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release) for measured accuracy and throughput.

**Supported languages:** English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

This model has no language detection, so `language` must be set: `null` transcribes as English, and
any code outside the list above is refused rather than transcribed. `hyprwhspr status` shows which
language is in effect.

**Model weights:** roughly 4 GB at bfloat16 on GPU, or 8 GB at float32 on CPU. Allow additional memory for inference.

### Setup

Cohere Transcribe is a **gated model** on Hugging Face — you must accept the license before downloading.

1. Accept the license agreement at: [huggingface.co/CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
2. Generate a read token at: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Run `hyprwhspr setup`, select **Cohere**, then **Cohere 03-2026** — you will be prompted for your token

The model (~4 GB) is downloaded during setup. Your token is stored in `~/.config/hyprwhspr/credentials.json` with owner-only permissions and used to authenticate downloads from Hugging Face.

### Configuration

```jsonc
{
    "transcription_backend": "cohere-transcribe",
    "cohere_transcribe_device": "auto",      // auto | cuda | cpu
    "cohere_transcribe_dtype": "bfloat16",   // bfloat16 (GPU default) | float32 (CPU)
    "cohere_transcribe_compile": false       // torch.compile for faster throughput (adds warmup on first call)
}
```

On GPU the model defaults to **bfloat16** (its native precision). A `float16` setting is accepted but coerced to bfloat16 — true float16 (IEEE half) overflows the model's attention mask, so it is not usable here. Use `float32` (default on CPU) to force full precision.

Model stored in: `~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-03-2026/`

## Cohere Transcribe 2.0

Cohere's second-generation models, released under Apache-2.0 and not gated, so no Hugging Face token is needed. Both support the same 14 languages as 03-2026 and can detect the language themselves.

| Variant | `cohere_transcribe_2_model` | Hugging Face model | Download | Runs well on |
|---------|-----------------------------|--------------------|---------:|--------------|
| Nano (default) | `nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | ~0.9 GB | CPU or GPU |
| Full | `full` | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | ~4.3 GB | NVIDIA GPU |

Nano transcribes at roughly a tenth of real time on a laptop CPU and loads in a couple of seconds. Silence and noise come back empty, so no separate voice-activity filter is needed.

**Language:** leave `language` unset (`null`) to auto-detect, or set one of `ar de el en es fr it ja ko nl pl pt vi zh`. Cohere advises setting it when you know it, since detection is less reliable on clips under about 4 seconds. Any other code is refused rather than transcribed.

**Memory:** weights are stored in bfloat16, which the GPU uses as is. On CPU the model runs in float32, about twice the download size in RAM: ~1.8 GB for Nano, ~8.6 GB for full.

### Setup

Run `hyprwhspr setup`, select **Cohere**, then **Cohere 2.0 Nano** or **Cohere 2.0**. Setup installs the backend and downloads the chosen variant.

The backend pins a development build of transformers from GitHub (the first release with Cohere 2.0 support had not shipped yet), so setup needs `git` on `PATH`. PyTorch comes from PyPI as for 03-2026: the default Linux x86_64 wheel includes CUDA and also runs on CPU.

### Configuration

```jsonc
{
    "transcription_backend": "cohere-transcribe-2",
    "cohere_transcribe_2_model": "nano",                // nano | full
    "cohere_transcribe_2_transcript_mode": "verbatim",  // verbatim | clean
    "cohere_transcribe_device": "auto",                 // auto | cuda | cpu
    "cohere_transcribe_dtype": "bfloat16"               // bfloat16 (GPU default) | float32 (CPU)
}
```

- `cohere_transcribe_2_model` picks the variant. After changing it, fetch the weights with `hyprwhspr model download` and restart hyprwhspr. `hyprwhspr model download full` (or `nano`) fetches a variant without selecting it.
- `cohere_transcribe_2_transcript_mode`: `verbatim` keeps fillers and repetitions; `clean` removes them.
- `cohere_transcribe_device` and `cohere_transcribe_dtype` apply to both Cohere backends, with the same meaning. `cohere_transcribe_compile` applies to 03-2026 only.

Models stored in: `~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/` and `~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/`
