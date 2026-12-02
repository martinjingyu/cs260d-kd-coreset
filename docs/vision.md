# Vision extension: what pruning the language model does to a VLM's vision, and what brings it back

Proposal §2.6, owned by Yidian Chen. The text study prunes only the language model of the two multimodal model
families. This extension asks what that does to the models' vision, and whether text-only recovery brings vision back.

Code: `scripts/vision_eval.py` (prune + evaluate), `scripts/vision_kept.py` (kept table per model),
`scripts/vision_compare.py` (accuracy table and per-task plots per model), `scripts/vision_report.py` (all tables and
figures below). Kaggle notebooks: `scripts/vision_damage_map_kaggle.ipynb` (round 1, 3B damage map),
`scripts/vision_recovery_kaggle.ipynb` (round 2, recovery and 8B), `scripts/vision_round3_kaggle.ipynb` (round 3,
calibration and 8B 2:4). Results: `results/vision/<model>/`, `results/vision/summary.md`,
`results/figures/vision_*.png`.

## Setup

- **Models.** Ministral 3 3B and 8B (Instruct-2512-BF16): a Pixtral-style vision encoder and projector in front of a
  Mistral language model. Only the language model is pruned, with the group's 7 settings (`GRID`: width 20 / 30 / 40%,
  depth 10 / 20 / 30%, 2:4) and chat calibration. The vision encoder and projector stay dense.
- **Same pruned models as the text study.** 8B uses the group's recipes (the `.pt` for width 30%, the JSON copies in
  `results/pruning/` otherwise, with the FLAP bias recomputed on the same calibration data; 2:4, whose masks the JSON
  does not store, was pruned again with the group's code). 3B width 20% uses the `.pt` that recovery was trained on;
  the other 3B settings were re-pruned on Kaggle with the group's code. WikiText-2 perplexity matches
  `results/pruning/` within 0.6% for every 8B setting (within 0.2% except 2:4: 21.29 vs. 21.42) and within 2.4% for
  3B (width 30%: 29.8 vs. 29.1; 2:4: 149.7 vs. 152.6; all others within 0.6%).
- **Three image tasks, 300 questions each** (fixed random subsets, seed 0; images capped at 1,024 px):

  | task | what it tests | answer | scored by |
  |---|---|---|---|
  | POPE (test, 100 per split: adversarial / popular / random) | is an object in the image (COCO) | yes / no | next-token logits of the two answers |
  | MMBench (English dev) | general perception and reasoning | A-D | next-token logits of the options |
  | TextVQA (validation) | reading text in the image | a few words | greedy generation (16 tokens), VQA accuracy |

  POPE and MMBench need no answer parsing: the model's preferred option is read from the logits of one forward pass.
  TextVQA uses the standard VQA normalization. We fixed one bug in our first version (a period after a number was
  kept, so "4." did not match "4") and rescored from the stored answers; only 3B depth 10% changed visibly (kept 43 →
  46). Each TextVQA answer also records whether it contains a gold answer as whole words (`contains`) and whether it
  is four words or fewer (`short`).
- **Measure.** The group's `kept`: of the questions the dense model answers correctly, the share the pruned model
  still answers correctly. Vision kept is the mean over the three tasks; text kept is the mean over the 7 capabilities
  of the 1,000-question suite (`results/eval/`, bf16 on the 4090). Dense-correct questions: 3B 246 / 239 / 201, 8B
  250 / 255 / 213 (POPE / MMBench / TextVQA). Intervals are 95% bootstrap intervals over these questions; differences
  between two runs of one model are paired (the same resampled questions for both).
- **Dense accuracy.** 3B: POPE 0.820, MMBench 0.797, TextVQA 0.722. 8B: 0.833, 0.850, 0.754.
- **Compute.** Kaggle, 2× T4, float16; 8B is split over both GPUs. About 17 minutes per setting for 3B and 25 for 8B.
  Each setting runs in its own process (the first 8B run ran out of memory on its second setting when they shared one).

## Results

### 1. Under width pruning, vision outlasts text; under depth pruning, both fall together

![text vs. vision kept](../results/figures/vision_1_text_vs_vision.png)

| setting | 3B text | 3B vision | 8B text | 8B vision |
|---|---|---|---|---|
| width 20% | 56 | 84 [81, 86] | 77 | 88 [85, 90] |
| width 30% | 36 | 67 [63, 70] | 61 | 78 [76, 81] |
| width 40% | 26 | 46 [42, 50] | 42 | 65 [62, 68] |
| depth 10% | 55 | 57 [54, 61] | 71 | 77 [74, 80] |
| depth 20% | 23 | 31 [28, 35] | 43 | 46 [43, 49] |
| depth 30% | skipped | 28 [25, 30] | 21 | 33 [30, 36] |
| 2:4 | 16 | 31 [28, 33] | 33 | 63 [59, 66] |

Width pruning keeps 20-31 points more vision than text on 3B and 11-23 on 8B. Depth pruning hits both about equally
at 10-20% (2-8 points apart); at depth 30% (8B: 12) and under 2:4 (3B: 15, 8B: 30) vision again keeps clearly more.
Perplexity again says little: 3B depth 10% has the lowest perplexity of any pruned 3B setting (10.0) yet keeps less
vision (57) than width 30% (67, perplexity 29.8).

### 2. Which vision skill breaks: reading goes with the text skills, object questions hold

![kept by skill](../results/figures/vision_2_skills.png)

- **POPE** stays highest everywhere (3B: 56-92; 8B: 62-95). Part of this is the floor: a yes/no guess keeps about half
  of the dense-correct answers, so POPE near 50-60 means the model no longer looks at the image.
- **TextVQA** has no guessing floor and falls into the range of the text skills: on 3B at width 20% it keeps 71
  (text capabilities 26-76), at width 30% 44 (4-56), at 2:4 0. Reading text in an image needs the language model to
  produce the exact string, which is what pruning damages.
- **MMBench** sits in between (multiple choice: 25-50% by guessing).

### 3. Depth pruning breaks the answer format before the ability to read

| setting | TextVQA kept (exact) | answer contains the right text | answers of ≤ 4 words |
|---|---|---|---|
| 3B dense | 100 | 100 | 99 |
| 3B width 30% | 44 | 48 | 99 |
| 3B depth 10% | 46 | 74 | 62 |
| 3B depth 20% | 14 | 39 | 37 |
| 8B depth 10% | 65 | 74 | 89 |
| 8B depth 20% | 16 | 52 | 29 |

After width pruning the model still answers in a few words, and exact match and containment agree. After depth
pruning it answers in sentences: at 8B depth 20%, 52% of the answers to dense-correct questions contain the right
text but only 16% count under exact match. This matches the text study, where many lost answers were a lost answer
format rather than lost knowledge (`summary.md`): it is a property of the language model, not of vision.

### 4. 8B is more robust than 3B, for vision as for text

At every setting 8B keeps more vision (width 30%: 78 vs. 67; width 40%: 65 vs. 46; depth 10%: 77 vs. 57) and even
more text (width 30%: 61 vs. 36). The gap between vision and text is smaller on 8B because its text holds up better.

### 5. Text-only recovery brings vision back, mostly the reading part

The group recovered 3B width 20% and 8B width 30% with LoRA on 1k / 2k / 4k teacher answers to text prompts
(`results/recovery/`). The adapters touch only the language model's decoder layers; there are no images in the
training data. We merged them into the same pruned models and ran the same 900 image questions.

![recovery](../results/figures/vision_3_recovery.png)

| model | recovery | text kept (Δ) | vision kept (Δ) | TextVQA (Δ) | MMBench | POPE |
|---|---|---|---|---|---|---|
| 3B width 20% | none | 56 | 84 | 71 | 89 | 92 |
| | 1k | 63 (+7 [+3, +10]) | 85 (+1 [-1, +3]) | 77 (+6 [+1, +11]) | 86 | 91 |
| | 2k | 66 (+10 [+6, +14]) | 87 (+3 [+1, +5]) | 80 (+9 [+4, +14]) | 87 | 94 |
| | 4k | 68 (+12 [+7, +16]) | 86 (+3 [+0, +5]) | 80 (+9 [+4, +15]) | 90 | 89 |
| 8B width 30% | none | 61 | 78 | 64 | 82 | 90 |
| | 1k | 68 (+7 [+4, +10]) | 83 (+5 [+2, +7]) | 75 (+11 [+5, +16]) | 83 | 91 |
| | 2k | 66 (+5 [+2, +9]) | 83 (+5 [+2, +7]) | 76 (+12 [+6, +18]) | 84 | 90 |
| | 4k | 69 (+9 [+5, +12]) | 85 (+7 [+4, +9]) | 79 (+14 [+9, +20]) | 85 | 91 |

- **Text-only recovery does not hurt vision**; it helps it. No task falls by more than 3 points, which is within
  noise.
- **The gain is in reading.** TextVQA rises by 9 (3B) and 14 (8B) points, a third to two fifths of what pruning took
  away (29 and 36 points). POPE and MMBench were barely damaged and stay within a few points.
- **On 8B, vision gains about as much as text** (+7 vs. +9 at 4k); on 3B much less (+3 vs. +12), because 3B lost
  less vision to begin with at its recovered setting.
- **Most of the gain comes from the first 1k-2k examples**, as for text.

The likely reason: what recovery repairs is the shared language model. Image tasks that depend on it (writing the
exact text read from an image) recover with the text skills; tasks that depend on the vision features and a one-token
decision were not broken by language-model pruning in the first place.

### 6. Calibrating the pruning with images

The text study found that the calibration text decides much of what pruning keeps (C4 vs. chat). Here 3B was
width-pruned again with image-text calibration: 128 Flickr30k photos (disjoint from the evaluation images), each with a
caption written by the dense model in its chat template (`--calib image`). Text and vision were both scored on the Kaggle T4 for this comparison
(`results/eval_t4*/`, `results/vision_image/`); the chat-calibrated models keep 57 and 35 of their text there, within
1 point of the group's 4090 runs (56 and 36), so the two setups agree.

![calibration](../results/figures/vision_4_calibration.png)

| setting | calibration | text kept | vision kept | POPE | MMBench | TextVQA | TextVQA ≤ 4 words |
|---|---|---|---|---|---|---|---|
| width 20% | chat | 57 [53, 62] | 84 [81, 86] | 92 | 89 | 71 | 100 |
| | image-text | 41 [38, 44] | 84 [81, 87] | 97 | 86 | 69 | 99 |
| width 30% | chat | 35 [32, 39] | 67 [63, 70] | 83 | 72 | 44 | 99 |
| | image-text | 26 [23, 29] | 65 [62, 68] | 96 | 72 | 28 | 68 |

Paired intervals of image − chat: text -21 to -12 (width 20%) and -14 to -6 (30%); vision -3 to +3 and -5 to +2;
TextVQA -9 to +5 and -23 to -9.

- **Mean vision kept does not change**, but its content moves: POPE rises (97 and 96 against 92 and 83).
- **Text and reading pay for it**: text kept falls by 16 and 9 points, TextVQA by 16 points at width 30%, where a
  third of the answers also stop being short (68% of four words or fewer, against 99%). Perplexity is worse at 30%
  (44.2 vs. 29.8) and slightly better at 20% (18.5 vs. 19.8).
- **Reading.** Calibration decides which channels count as important. Photos with captions favor what object
  recognition uses and give up what the language side needs, the same trade as C4 text against chat in the text
  study. Calibrating on images does not protect vision; it protects one part of it at the cost of text.

## Limitations

- 300 questions per task. Single differences of under about 4 points are within noise; paired intervals are given
  where runs are compared.
- POPE and MMBench kept are not chance-corrected, as in the text damage map; a model that guesses keeps about 50% of
  POPE.
- Text kept comes from the group's bf16 runs on the 4090, vision from float16 on the T4. The calibration comparison
  scores both on the T4 to avoid this.
- Only the language model is pruned. Pruning the vision encoder or the visual tokens (proposal §2.6) was not run.
- One model family. Gemma 4 E2B / E4B were planned as a second family but not run.

## Reproduce

```bash
# Kaggle, 2x T4, internet on: run the notebooks above with Save & Run All (inputs: the recipes and adapters zip)
python scripts/vision_eval.py --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --configs dense width_0.2
python scripts/vision_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --device auto \
    --recipes_dir <pruned dir> --adapter_root <recovered dir> --configs width_0.3+proportional_4000_kd0.5
python scripts/vision_eval.py --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --rescore
# local, no GPU
python scripts/vision_kept.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16
python scripts/vision_report.py
```
