# Vision vs. text kept: mistralai/Ministral-3-3B-Instruct-2512-BF16

Kept = of the questions the dense model gets right, the share the run still gets right; 95% bootstrap interval over those questions. TextVQA contains = the right text in any phrasing; short = answers of four words or fewer.

| config | text kept | vision kept [95% CI] | POPE | MMBench | TextVQA | TextVQA contains | short |
|---|---|---|---|---|---|---|---|
| width_0.2 | 41 | 84 [81–87] | 97 | 86 | 69 | 73 | 99 |
| width_0.3 | 26 | 65 [62–68] | 96 | 72 | 28 | 48 | 68 |
