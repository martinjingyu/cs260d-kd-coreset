# Vision vs. text kept: mistralai/Ministral-3-8B-Instruct-2512-BF16

Kept = of the questions the dense model gets right, the share the run still gets right; 95% bootstrap interval over those questions. TextVQA contains = the right text in any phrasing; short = answers of four words or fewer.

| config | text kept | vision kept [95% CI] | POPE | MMBench | TextVQA | TextVQA contains | short |
|---|---|---|---|---|---|---|---|
| width_0.2 | 77 | 88 [85–90] | 91 | 91 | 81 | 85 | 99 |
| width_0.3 | 61 | 78 [76–81] | 90 | 82 | 64 | 69 | 98 |
| width_0.3+proportional_1000_kd0.5 | 68 | 83 [80–86] | 91 | 83 | 75 | 80 | 97 |
| width_0.3+proportional_2000_kd0.5 | 66 | 83 [80–86] | 90 | 84 | 76 | 79 | 99 |
| width_0.3+proportional_4000_kd0.5 | 69 | 85 [82–88] | 91 | 85 | 79 | 82 | 98 |
| width_0.4 | 42 | 65 [62–68] | 82 | 66 | 46 | 49 | 93 |
| depth_0.1 | 71 | 77 [74–80] | 95 | 72 | 65 | 74 | 89 |
| depth_0.2 | 43 | 46 [43–49] | 74 | 49 | 16 | 52 | 29 |
| depth_0.3 | 21 | 33 [30–36] | 62 | 35 | 1 | 18 | 10 |
| 24 | 33 | 63 [59–66] | 91 | 49 | 48 | 56 | 89 |
