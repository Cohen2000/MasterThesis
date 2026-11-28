# Numbers in the thesis

Written by `python scripts/thesis.py`. Each line is a number from the text,
next to the value computed from `data/`. "About" allows 5%.

| Section | What | Thesis | Computed | |
|---|---|---|---|---|
| 1.2 | Email EU: true persistence, under the random walk, under event sampling (%) | 51, 92, 26 | 51, 92, 26 | ✓ |
| 3.1 | hospital ward: nodes, pairs, events | 75, 1,139, 32,424 | 75, 1,139, 32,424 | ✓ |
| 3.1 | one-off pairs: online platforms, other graphs (%) | 38 to 99, 14 to 33 | 38 to 99, 14 to 33 | ✓ |
| 3.2 | persistence: hospital, Digg, Linux mailing list (%) | 45, 0.3, 15 | 45, 0.3, 15 | ✓ |
| 3.2 | persistence of the sensor and email graphs (%) | 29 to 61 | 29 to 61 | ✓ |
| 3.2 | window length: hospital (hours), Linux mailing list (months) | 19, 19 | 19, 19 | ✓ |
| 3.2 | mean persistence: graphs, time-shuffled copies (%) | 35, 61 | 35, 61 | ✓ |
| 3.3 | Email EU, first walk: steps, pairs, active pair windows | 1,362, about 900, about 3,250 | 1,362, 918, 3,259 | ✓ |
| 3.3 | samples: twelve graphs, with copies | 144, 288 | 144, 288 | ✓ |
| 3.4 | hospital sample (event sampling): p (%), pairs, events | 0.8, 163, 250 | 0.8, 163, 250 | ✓ |
| 3.4 | row 01000: pairs, events | 36, 40 | 36, 40 | ✓ |
| 3.4 | persistent pairs, observed persistence (%) | 21 of 163, 13 | 21 of 163, 13 | ✓ |
| 3.4 | pairs with one visible window | 142 of 163 | 142 of 163 | ✓ |
| 3.4 | walk example, hospital: row 00011 | 00011,3,381,0.164,6,0.219 | 00011,3,381,0.164,6,0.219 | ✓ |
| 4.2 | Copenhagen sample: pairs in more than one window (%), events per visible window | 25, 1.36 | 25, 1.36 | ✓ |
| 4.2 | Copenhagen sample: λ (events), δ (%), MLE estimate (%) | about 80, about 49, 45 | 80, 48, 45 | ✓ |
| 4.3 | LLM answers, invalid | 3,672, 2 | 3,672, 2 | ✓ |
| 4.4 | ExtraTrees: real training graphs (of them test graphs), training samples per sampler | 16 (9), about 2,000 | 16 (9), 2,080 | ✓ |
| 4.5 | standard error of a mean error: usually, at most (pp) | about 2, 4 | 2, 4 | ✓ |
| 5.1 | mean signed error of the observed persistence: node, walk, truncation, event (pp) | −0.9, +28.4, −5.3, −16.4 | −0.9, +28.4, −5.3, −16.4 | ✓ |
| 5.1 | node sampling: hospital, Village (pp) | 7.8, 8.1 | 7.8, 8.1 | ✓ |
| 5.1 | random walk: error on the eight other graphs, online platforms (pp) | 33 to 43, 0.5 to 21 | 33 to 43, 0.5 to 21 | ✓ |
| 5.1 | random walk: the eight other graphs look this persistent (%) | 67 to 94 | 67 to 94 | ✓ |
| 5.1 | time truncation: persistent pairs losing their return, pairs hidden (%) | 51, 40 | 51, 40 | ✓ |
| 5.1 | time truncation: graphs that look too persistent | Radoslaw, CollegeMsg | Radoslaw, CollegeMsg | ✓ |
| 5.1 | event sampling: error on the eight other graphs, online platforms (pp) | 12 to 33, below 8 | 12 to 33, 7.2 | ✓ |
| 5.1 | Reality Mining: under the random walk, under event sampling, true (%) | 93, 28, 61 | 93, 28, 61 | ✓ |
| 5.1 | event sampling: pairs still seen are persistent, all pairs, seen as persistent (%) | 64, 35, 19 | 64, 35, 19 | ✓ |
| 5.2 | node sampling: LLM answers equal to the observed persistence | 318 of 324 | 318 of 324 | ✓ |
| 5.2 | node sampling: ExtraTrees, MLE, observed persistence (pp) | 2.8, 3.7, 2.7 | 2.8, 3.7, 2.7 | ✓ |
| 5.2 | random walk: GPT-6 Sol, with Python matches the textbook correction | 97 of 108, 100 of 108 | 97 of 108, 100 of 108 | ✓ |
| 5.2 | random walk: GPT-6 Sol with Python, MLE, ExtraTrees (pp) | 8.1, 6.9, 5.0 | 8.1, 6.9, 5.0 | ✓ |
| 5.2 | random walk: pairs found on Village, Hospital and Reality Mining | 11 to 170 | 11 to 170 | ✓ |
| 5.2 | Village walk with 11 pairs: textbook correction, MLE (%) | 100, 85 | 100, 85 | ✓ |
| 5.2 | GPT-6 Sol answers off the textbook correction, closer to the truth, of these on Village | 11, 7, 5 | 11, 7, 5 | ✓ |
| 5.2 | GPT-6 Sol on the Village walk with 11 pairs: answers off the formula, range (%) | 3, 74 to 86 | 3, 74 to 86 | ✓ |
| 5.2 | without walk log: answers below the sample, of answers where the sample looks too persistent | 90 of 90 | 90 of 90 | ✓ |
| 5.2 | without walk log: error of the sample, of GPT-6 Sol (pp); share of the improvement (%) | 30.1, 10.7, 90 | 30.1, 10.7, 90 | ✓ |
| 5.2 | DeepSeek V4.1: textbook correction, weighted by events only | 73, 29 | 73, 29 | ✓ |
| 5.2 | DeepSeek V4.1, random walk: error (pp), highest answer on Email EU (%) | 9.0, 92 | 9.0, 92 | ✓ |
| 5.2 | Qwen3.6: textbook correction, no correction, weighted by events only | 22, 37, 39 | 22, 37, 39 | ✓ |
| 5.2 | Qwen3.6 without correction: mean error of these answers (pp) | 34 | 34 | ✓ |
| 5.3 | MLE: event sampling (pp), time truncation signed (pp) | 7.6, +6.8 | 7.6, +6.8 | ✓ |
| 5.3 | time truncation, MLE vs observed: graphs, copies (pp) | 7.1 vs 6.4, 4.9 vs 9.4 | 7.1 vs 6.4, 4.9 vs 9.4 | ✓ |
| 5.3 | GPT-6 Sol: time truncation, event sampling (pp) | 5.4, 10.8 | 5.4, 10.8 | ✓ |
| 5.3 | graphs where GPT-6 Sol beats the MLE: truncation, event | 6, 6 | 6, 6 | ✓ |
| 5.3 | event sampling, Copenhagen: MLE, GPT-6 Sol (pp) | 0.5, 17.5 | 0.5, 17.5 | ✓ |
| 5.3 | answer spread of GPT-6 Sol: event, walk, node (pp) | 8.2, 0.2, 0.0 | 8.2, 0.2, 0.0 | ✓ |
| 5.3 | GPT-6 Sol, three answers to one Copenhagen sample, event sampling (%) | [40, 67, 80] | [40, 67, 80] | ✓ |
| 5.3 | GPT-6 Sol, mean of three: event, truncation (pp) | 8.2, 4.6 | 8.2, 4.6 | ✓ |
| 5.3 | GPT-6 Sol with Python: truncation, event (pp) | 6.1, 15.1 | 6.1, 15.1 | ✓ |
| 5.3 | DeepSeek V4.1 and Qwen3.6 worse than the observed persistence (truncation, event) | yes | yes | ✓ |
| 5.3 | Qwen3.6, time truncation: answers equal to the sample, error of the others (pp) | 76 of 108, 39 | 76 of 108, 39 | ✓ |
| 5.3 | DeepSeek V4.1, three answers to one CollegeMsg sample, event sampling (%) | [13, 14, 99] | [13, 14, 99] | ✓ |
| 5.3 | event sampling: answer spread of DeepSeek V4.1 relative to GPT-6 Sol | two and a half times | two and a half times | ✓ |
| 5.3 | DeepSeek V4.1, event sampling: one answer, mean of three (pp) | 17.2, 10.9 | 17.2, 10.9 | ✓ |
| 5.4 | properties per graph | 99 | 99 | ✓ |
| 5.4 | rank correlation, graphs: node, walk, truncation, event | −0.87, +0.77, +0.78, +0.85 | −0.87, +0.77, +0.78, +0.85 | ✓ |
| 5.4 | smallest |r| when one graph is left out | 0.7 or higher | 0.70 | ✓ |
| 5.4 | rank correlation, copies: node, walk, truncation, event | −0.80, +0.69, +0.91, +0.13 | −0.80, +0.69, +0.91, +0.13 | ✓ |
| 5.4 | copies above 45% persistence; their error under event sampling without Village (pp) | 10 of 12, 16 to 25 | 10 of 12, 16 to 25 | ✓ |
| 5.4 | Reality Mining, MLE and GPT-6 Sol: node and truncation, walk and event (pp) | 2 to 5, 10 to 17 | 2 to 5, 10 to 17 | ✓ |
| 5.4 | same graph: errors of two samplers vs. of two methods differ by (pp) | 5.0 vs 2.9 | 5.0 vs 2.9 | ✓ |
| 5.4 | graphs where the sampler matters more, per method | 8 to 10 of 12 | 8 to 10 of 12 | ✓ |
| 5.4 | MLE overshoots the Linux mailing list by (pp) | 11 | 11 | ✓ |
| 5.4 | online platforms: largest gap of GPT-6 Sol to the best, smallest such gap of any other method (pp) | 0.7, at least 4 | 0.7, 4.1 | ✓ |
| 5.5 | 3 to 20 windows: largest mean change (pp), smallest rank correlation | no more than 6, at least 0.97 | 6.0, 0.97 | ✓ |
| 5.5 | two windows: mean change (pp), rank correlation | 10.4, 0.88 | 10.4, 0.88 | ✓ |
| 5.5 | copies, event sampling: signed error of the observed persistence (pp) | −32.5 | −32.5 | ✓ |
| 6.1 | node sampling uncorrected vs. best method without training data under another sampler (pp) | 2.7 vs 5.4 | 2.7 vs 5.4 | ✓ |
