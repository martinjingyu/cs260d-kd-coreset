**mistralai/Ministral-3-8B-Instruct-2512-BF16**: accuracy, with the retained fraction of the dense score in parentheses.

| setting | block params (M) | WikiText ppl | POPE | MMBench | TextVQA | vision retained (mean) | text suite |
|---|---|---|---|---|---|---|---|
| dense | 7415.8 | 6.102 | 0.833 | 0.850 | 0.754 | 100% | 0.772 |
| width 20% | 5945.3 | 10.808 | 0.777 (93%) | 0.793 (93%) | 0.636 (84%) | 90% | 0.649 (84%) |
| width 30% | 5196.6 | 16.279 | 0.793 (95%) | 0.717 (84%) | 0.509 (67%) | 82% | 0.534 (69%) |
| width 40% | 4448.0 | 32.99 | 0.750 (90%) | 0.597 (70%) | 0.380 (50%) | 70% | 0.400 (52%) |
| depth 10% | 6543.4 | 7.792 | 0.827 (99%) | 0.650 (76%) | 0.518 (69%) | 81% | 0.613 (79%) |
| depth 20% | 5889.0 | 12.035 | 0.653 (78%) | 0.457 (54%) | 0.124 (16%) | 50% | 0.415 (54%) |
| depth 30% | 5016.6 | 21.308 | 0.550 (66%) | 0.347 (41%) | 0.010 (1%) | 36% | 0.238 (31%) |
| 2:4 | 7415.8 | 21.293 | 0.823 (99%) | 0.453 (53%) | 0.376 (50%) | 67% | 0.332 (43%) |

300 questions per task, float16, images up to 1024 px. Chance level: POPE 50%, MMBench 25% (2-4 options), TextVQA 0%. Retained fractions are not chance-corrected, as in the text damage map; a POPE score near 0.5 means the model no longer looks at the image.

Answers in the expected format (share of questions whose top next token is an answer option):

- dense: POPE 100%, MMBench 100%
- width 20%: POPE 100%, MMBench 100%
- width 30%: POPE 100%, MMBench 92%
- width 40%: POPE 99%, MMBench 76%
- depth 10%: POPE 100%, MMBench 15%
- depth 20%: POPE 100%, MMBench 0%
- depth 30%: POPE 93%, MMBench 0%
- 2:4: POPE 100%, MMBench 0%
