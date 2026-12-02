**mistralai/Ministral-3-3B-Instruct-2512-BF16**: accuracy, with the retained fraction of the dense score in parentheses.

| setting | block params (M) | WikiText ppl | POPE | MMBench | TextVQA | vision retained (mean) | text suite |
|---|---|---|---|---|---|---|---|
| dense | 3026.4 | 7.647 | 0.820 | 0.797 | 0.722 | 100% | 0.706 |
| width 20% | 2428.3 | 19.8 | 0.797 (97%) | 0.750 (94%) | 0.544 (75%) | 89% | 0.468 (66%) |
| width 30% | 2121.6 | 29.782 | 0.767 (94%) | 0.623 (78%) | 0.351 (49%) | 73% | 0.335 (47%) |
| width 40% | 1814.9 | 81.353 | 0.553 (67%) | 0.487 (61%) | 0.176 (24%) | 51% | 0.250 (35%) |
| depth 10% | 2677.2 | 9.969 | 0.607 (74%) | 0.517 (65%) | 0.340 (47%) | 62% | 0.470 (67%) |
| depth 20% | 2328.0 | 17.322 | 0.527 (64%) | 0.267 (33%) | 0.109 (15%) | 38% | 0.228 (32%) |
| depth 30% | 2095.2 | 36.955 | 0.507 (62%) | 0.240 (30%) | 0.019 (3%) | 32% | n/a |
| 2:4 | 3026.4 | 149.701 | 0.637 (78%) | 0.240 (30%) | 0.004 (1%) | 36% | 0.174 (25%) |

300 questions per task, float16, images up to 1024 px. Chance level: POPE 50%, MMBench 25% (2-4 options), TextVQA 0%. Retained fractions are not chance-corrected, as in the text damage map; a POPE score near 0.5 means the model no longer looks at the image.

Answers in the expected format (share of questions whose top next token is an answer option):

- dense: POPE 100%, MMBench 100%
- width 20%: POPE 99%, MMBench 93%
- width 30%: POPE 91%, MMBench 50%
- width 40%: POPE 60%, MMBench 52%
- depth 10%: POPE 100%, MMBench 0%
- depth 20%: POPE 100%, MMBench 1%
- depth 30%: POPE 0%, MMBench 2%
- 2:4: POPE 47%, MMBench 25%
