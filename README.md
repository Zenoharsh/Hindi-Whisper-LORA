# Hindi Whisper: LoRA fine-tuning on a 4-bit base

**Question:** can `whisper-small` quantised to 4-bit NF4 and fine-tuned with LoRA on a small Hindi dataset beat the full-precision zero-shot model, while using much less GPU memory?

This applies the idea from my VLM paper (4-bit Mixture-of-LoRA-experts distillation of Qwen2-VL-2B, IEEE IITCEE 2027) to speech: a low-memory base plus a small adapter, trained on little data.

## Setup

| | |
|---|---|
| Model | `openai/whisper-small` (244M params) |
| Data | Google FLEURS Hindi (`hi_in`), read speech: train / validation / test |
| Quantisation | bitsandbytes NF4 with double quantisation, fp16 compute (int8 as a baseline too) |
| LoRA | r = 32, alpha = 64, dropout 0.05, on `q/k/v/out_proj` in both encoder and decoder |
| Training | 5 epochs, lr 1e-3, effective batch 16, fp16, gradient checkpointing, single T4 |
| Metrics | WER and CER on the test set, peak GPU memory during inference, real-time factor (RTF) |

## Results

<!-- Paste the summary table printed by section 7 of the notebook. Real numbers only. -->

_To be filled from the Colab run._

| Model | WER % | CER % | Peak GPU GB | RTF |
|---|---|---|---|---|
| Zero-shot fp16 | | | | |
| Zero-shot int8 | | | | |
| Zero-shot NF4 | | | | |
| **LoRA on NF4 (ours)** | | | | |
| Same adapter on fp16 base | | | | |

Paired bootstrap over test utterances (zero-shot fp16 vs ours, 10,000 resamples): _to be filled_.

Peak training memory on the NF4 base: _to be filled_.

## Why a custom Hindi normaliser

Whisper's `BasicTextNormalizer` removes Unicode combining marks. In Devanagari those are the vowel signs (matras) and the virama, so `नमस्ते` and `नमस्त` would score as the same word, and Hindi WER looks better than it is. This repo's normaliser only applies NFC, strips punctuation (including the danda `।` and `॥`) and collapses whitespace, so a wrong matra counts as a word error.

## Two Whisper-specific details

- **Use non-reentrant gradient checkpointing.** With the default reentrant checkpointing, two things break for Whisper. First, PEFT's `enable_input_require_grads` hooks only the token embeddings, so no checkpointed encoder layer sees an input that requires grad and the encoder adapters never train (a forward hook on `model.model.encoder.conv1` fixes that). Second, each decoder layer receives the encoder output as a keyword argument, which reentrant checkpointing does not detach, so the backward pass tries to run through the encoder graph once per decoder layer and crashes with "Trying to backward through the graph a second time". `gradient_checkpointing_kwargs={"use_reentrant": False}` fixes both.
- **Clean memory numbers.** Each trained adapter is reloaded onto a fresh base before evaluation, so peak memory counts only inference, not optimizer state left over from training. A short warm-up generate runs before timing, so the first model evaluated is not charged for CUDA start-up.

## Reproduce

Open `hindi_whisper_lora_4bit.ipynb` in Colab, choose a T4 GPU runtime, and Run all (about an hour for one seed). The notebook saves results, transcripts, adapters and per-epoch training checkpoints to `MyDrive/hindi-whisper-lora/`; after a Colab disconnect, Run all again and it skips finished steps and resumes training. Set `SEEDS = [42, 43, 44]` for the multi-seed table. Versions are pinned: `transformers==4.57.6`, `peft==0.17.1`, `datasets==3.6.0` (datasets 4.x changed audio decoding).

## Limits

- One small, clean read-speech test set. This says nothing yet about telephony audio (8 kHz, noisy) or Hindi-English code-mixing.
- RTF is batched offline decoding (batch 16) on a T4, not streaming latency. LoRA rows use unmerged adapters.
- bitsandbytes 4-bit saves memory but is not necessarily faster than fp16; speed would need a dedicated inference kernel or engine.

## Next

Evaluate on noisy, 8 kHz, code-mixed call audio, and compare against merging the adapter into an fp16 or int8 base for deployment.
