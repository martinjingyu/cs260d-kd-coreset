# Vision vs. text kept: mistralai/Ministral-3-3B-Instruct-2512-BF16

Kept = of the questions the dense model gets right, the share the run still gets right; 95% bootstrap interval over those questions. TextVQA contains = the right text in any phrasing; short = answers of four words or fewer.

| config | text kept | vision kept [95% CI] | POPE | MMBench | TextVQA | TextVQA contains | short |
|---|---|---|---|---|---|---|---|
| width_0.2 | 56 | 84 [81–86] | 92 | 89 | 71 | 72 | 100 |
| width_0.2+proportional_1000_kd0.5 | 63 | 85 [82–87] | 91 | 86 | 77 | 77 | 100 |
| width_0.2+proportional_2000_kd0.5 | 66 | 87 [84–89] | 94 | 87 | 80 | 80 | 100 |
| width_0.2+proportional_4000_kd0.5 | 68 | 86 [84–89] | 89 | 90 | 80 | 82 | 99 |
| width_0.3 | 36 | 67 [63–70] | 83 | 72 | 44 | 48 | 99 |
| width_0.4 | 26 | 46 [42–50] | 63 | 56 | 20 | 31 | 75 |
| depth_0.1 | 55 | 57 [54–61] | 70 | 56 | 46 | 74 | 62 |
| depth_0.2 | 23 | 31 [28–35] | 56 | 25 | 14 | 39 | 37 |
| depth_0.3 | – | 28 [25–30] | 57 | 23 | 3 | 8 | 14 |
| 24 | 16 | 31 [28–33] | 70 | 22 | 0 | 8 | 19 |
