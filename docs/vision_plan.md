# Vision extension: plan to Dec 11

Owner: Yidian Chen. Code: `scripts/vision_eval.py`, `scripts/vision_compare.py`,
`scripts/vision_damage_map_kaggle.ipynb`. Results: `results/vision/<model>/`.
Compute: Kaggle 2x T4 (16 GB each, fp16, about 30 GPU-hours a week). Runs are eval only; no training on Kaggle.

**Status (Dec 2).** P1, P2 and P3 are done; the write-up with all results is `docs/vision.md`. P4: the image-text
calibration ablation (3B, width 20 / 30%) and the 8B 2:4 rerun are running (round 3); Gemma 4 is not planned.
The sections below are the plan as written on Dec 1.

## Done (Dec 1)

- Ministral 3 3B, language model pruned with the team recipes (chat calibration, all 7 settings), vision encoder
  dense. POPE, MMBench and TextVQA, 300 questions each. The Kaggle re-pruned models match `results/pruning/`
  perplexity within 3% (depth to two decimals).
- Kept on dense-correct items, text (7 capabilities) vs. vision (3 tasks): width 20% 0.56 vs. 0.83, width 30%
  0.36 vs. 0.67, depth 10% 0.55 vs. 0.57, 2:4 0.16 vs. 0.31.
- Reading text in images (TextVQA) falls with the text skills; object questions (POPE) barely move.
- Depth 10% keeps reading but loses the short answer: 72% of TextVQA answers contain the right text, 46% pass
  exact match, 62% are four words or fewer (dense 99%).

## To do

### P1. Does text-only recovery bring vision back? (must)

The question promised in the proposal and the talk. The team already has text-only LoRA runs on both
Ministral models (`results/recovery/summary.md`):

| model | setting | text kept before | after 1k / 2k / 4k |
|---|---|---|---|
| Ministral-3-3B | width_0.2 | 0.56 | 0.63 / 0.66 / 0.68 |
| Ministral-3-8B | width_0.3 | 0.61 | 0.68 / 0.66 / 0.69 |

- Evaluate the recovered models on the same 900 image questions. Three outcomes are possible and all are
  reportable: vision rises with text, stays flat, or drops (text-only LoRA overwrites what vision needed).
- Code: add `--adapter <dir>` to `vision_eval.py`; after `apply_recipe`, call
  `kdcore.recovery.train.load_recovered(model, adapter_dir, recipe)`. Output tag
  `<setting>+<rule>_<budget>`, for example `width_0.2+proportional_4000.json`.
- **Needs from Ruibo:** the adapter folders `checkpoints/recovered/<model>/<setting>/<run>/` for the two rows
  above (LoRA only, small), shared as a zip. Alternative: run `vision_eval.py --adapter` on the 4090 when it is idle
  (about 20 minutes per 3B run).
- Kaggle cost: 3B, 3 runs x ~20 min; 8B, 3 runs x ~45 min.

### P2. Ministral 3 8B vision damage map (should)

The text study finds 8B far more robust than 3B. Check whether that holds for vision, and give P1's 8B runs a
baseline.

- Settings: dense, width 20 / 30 / 40%, depth 10 / 20%, 2:4 (skip a level once it collapses, as the text map does).
- 8B fp16 is about 16 GB, so it spans both T4s (`--device auto`); about 45 minutes per setting, 5 to 6 hours in all.
- Check perplexity against `results/pruning/mistralai__Ministral-3-8B-Instruct-2512-BF16/` before trusting a run.

### P3. Scoring fixes and error bars (must, small)

- **TextVQA normalization bug.** `vqa_normalize` keeps a period after a digit, so "4." does not match "4". Fix the
  regex to drop any period not followed by a digit (as the official VQA script does) and rescore from the stored
  predictions; no regeneration needed. Effect on the 3B map: only depth 10% TextVQA, 0.43 to 0.46 kept.
- **Content vs. format for TextVQA.** Add two fields to every result: the answer contains a gold answer as whole
  words, and the answer is four words or fewer. These back the depth finding.
- **Error bars.** 95% bootstrap intervals for kept, as in the text damage map (200 to 240 dense-correct items per task,
  roughly ±5 to ±7 points).

### P4. Optional, only if P1 to P3 are done

- Gemma 4 E2B / E4B vision (a second family; text recovery exists for both). First check that the image path loads
  in our transformers version; drop it if it does not within an hour.
- Calibration with image-text inputs instead of chat text, at width 20%.

## Report (vision section, about 0.75 page)

1. Setup: what is pruned, the three tasks, the kept metric.
2. Vision vs. text by setting (figure: grouped bars, 3B and 8B).
3. Which vision skill breaks: reading vs. objects; chance floors.
4. Format vs. content under depth pruning.
5. Text-only recovery and vision (figure: kept vs. budget, text and vision on one axis).

Each figure gets its numbers from `results/vision/` through `vision_compare.py`.

## Timeline

| dates | work |
|---|---|
| Dec 1 - 3 | P3 fixes and rescoring; `--adapter` support; start P2 on Kaggle |
| Dec 3 - 6 | P1 as soon as the adapters arrive; finish P2 |
| Dec 7 - 9 | figures, vision section draft |
| Dec 10 - 11 | merge into the team report |
