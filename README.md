# Hindi Whisper: LoRA fine-tuning on a 4-bit base

**Question:** can `whisper-small` quantised to 4-bit NF4 and fine-tuned with LoRA on a small Hindi dataset beat the full-precision zero-shot model, while training within a small GPU memory budget?

**Answer (3 seeds):** yes on accuracy, WER 66.22% → 28.71 ± 0.55% with about 3.1 GB peak training memory, and the adapter transfers to fp16. But 4-bit does not lower peak inference memory or speed up decoding at this model size.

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

FLEURS Hindi test set (418 utterances), 3 seeds (42, 43, 44; mean ± std), single T4 on Kaggle. Peak GPU memory and RTF are for batched decoding at batch size 16.

| Model | WER % | CER % | Weights GB | Peak inference GPU GB | RTF |
|---|---|---|---|---|---|
| Zero-shot fp16 | 66.22 | 33.74 | 0.48 | 1.64 | 0.024 |
| Zero-shot int8 | 68.88 | 34.81 | 0.29 | 1.45 | 0.115 |
| Zero-shot NF4 | 73.32 | 40.70 | 0.19 | 2.41 | 0.038 |
| **LoRA on NF4 (ours)** | **28.71 ± 0.55** | **12.21 ± 1.03** | **0.21** | 2.45 | 0.062 |
| Same adapter on fp16 base | 28.94 ± 0.30 | 12.29 ± 0.74 | 0.51 | 1.68 | 0.046 |

Per seed (WER % / CER %):

| Seed | LoRA on NF4 | Adapter on fp16 base |
|---|---|---|
| 42 | 28.39 / 12.04 | 28.92 / 12.28 |
| 43 | 29.35 / 13.32 | 29.25 / 13.03 |
| 44 | 28.39 / 11.28 | 28.65 / 11.55 |

- **Accuracy:** LoRA on the 4-bit base cuts WER from 66.22% to 28.71 ± 0.55% (−37.5 points) and CER from 33.74% to 12.21%. The spread across seeds is tiny next to the gain. Paired bootstrap over test utterances, with each utterance's errors averaged over the 3 seeds (10,000 resamples): WER gain 37.51 points, 95% CI [33.77, 41.75], p < 0.0001.
- **Transfer:** the adapter trained on NF4 works on an fp16 base with no meaningful loss (28.94 ± 0.30% WER), so 4-bit training does not lock the adapter to the quantised weights.
- **Training memory:** peak 3.09 GB during training on the NF4 base (seed 42, about 38 minutes on a T4), so the fine-tune fits on a 4 GB GPU.
- **Model size:** NF4 base plus adapter is 0.21 GB of weights against 0.48 GB for fp16 (−55%).
- **What did not improve:** peak inference memory at batch 16 is *higher* for NF4 (2.45 vs 1.64 GB) and decoding is about 2.6x slower. At this model size the weights are a small part of inference memory, so activations and the decoder's key/value cache set the peak, and bitsandbytes 4-bit adds per-layer dequantisation overhead. The gain is in model size and training memory, not inference speed or peak.
- bitsandbytes int8 is not bit-for-bit reproducible across machines (67.22% WER on Colab, 68.88% on Kaggle); the fp16 and NF4 zero-shot rows matched exactly.

## Why a custom Hindi normaliser

Whisper's `BasicTextNormalizer` removes Unicode combining marks. In Devanagari those are the vowel signs (matras) and the virama, so `नमस्ते` and `नमस्त` would score as the same word, and Hindi WER looks better than it is. This repo's normaliser only applies NFC, strips punctuation (including the danda `।` and `॥`) and collapses whitespace, so a wrong matra counts as a word error.

## Two Whisper-specific details

- **Use non-reentrant gradient checkpointing.** With the default reentrant checkpointing, two things break for Whisper. First, PEFT's `enable_input_require_grads` hooks only the token embeddings, so no checkpointed encoder layer sees an input that requires grad and the encoder adapters never train (a forward hook on `model.model.encoder.conv1` fixes that). Second, each decoder layer receives the encoder output as a keyword argument, which reentrant checkpointing does not detach, so the backward pass tries to run through the encoder graph once per decoder layer and crashes with "Trying to backward through the graph a second time". `gradient_checkpointing_kwargs={"use_reentrant": False}` fixes both.
- **Clean memory numbers.** Each trained adapter is reloaded onto a fresh base before evaluation, so peak memory counts only inference, not optimizer state left over from training. A short warm-up generate runs before timing, so the first model evaluated is not charged for CUDA start-up, and RTF counts GPU decode time only.

## Reproduce

On Kaggle (best for several seeds): import the notebook, set Accelerator to GPU T4 x2 and Internet on, then Save Version → Save & Run All; it runs in the background and results land in the Output tab. On Colab: choose a T4 GPU runtime and Run all (about an hour for one seed). The notebook saves results, transcripts, adapters and per-epoch training checkpoints to `MyDrive/hindi-whisper-lora/`; after a Colab disconnect, Run all again and it skips finished steps and resumes training. Set `SEEDS = [42, 43, 44]` for the multi-seed table. Versions are pinned: `transformers==4.57.6`, `peft==0.17.1`, `datasets==3.6.0` (datasets 4.x changed audio decoding).

## Limits

- Three seeds is a small sample of training variance; the bootstrap covers sampling of test utterances.
- Most of the WER gain is likely adaptation to FLEURS-style read Hindi (vocabulary, numerals, spelling conventions), not general Hindi ASR. Zero-shot WER here is high partly because the normaliser is strict about matras.
- One small, clean read-speech test set. This says nothing yet about telephony audio (8 kHz, noisy) or Hindi-English code-mixing.
- RTF is batched offline decoding (batch 16) on a T4, not streaming latency. LoRA rows use unmerged adapters.
- bitsandbytes 4-bit saves weight memory but not peak inference memory here, and it is slower than fp16; speed would need a dedicated inference kernel or engine.

## Next

Evaluate on noisy, 8 kHz, code-mixed call audio; and for deployment, merge the adapter into an fp16 base (same WER, faster, lower peak) so 4-bit is used only where it helps, in training.
