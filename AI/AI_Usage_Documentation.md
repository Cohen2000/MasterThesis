# AI Use in the Master’s Thesis

My supervisors suggested extending EstGraph to temporal graphs. Within that direction I set the research question and the scientific requirements, chose persistence as the target, and decided which design and analyses to carry forward. I supplied the initial experimental templates, had the idea of using an MLE as the statistical reference, set the constraints for the model runs, and chose the comparisons and their interpretation. I used ChatGPT and Claude Web to discuss design decisions and check my reasoning. I used Codex and Claude Code to write and revise large parts of the code to my specifications, to run and validate experiments, and to prepare analysis material.

## My role and the AI contribution

| Area | My role | AI contribution |
|---|---|---|
| Study design | Defined the scope and requirements, chose persistence and its window-based definition as the target, chose the four samplers, and set the acceptance criteria for the interaction walk. | Compared alternatives, checked the literature, and flagged assumptions. |
| Code and experiments | Specified the pipeline, the graph panel, the reference methods, and when model calls or reruns were allowed; had the idea of using an MLE and designed the walk-log ablation. | Generated and revised sampling, estimation, and evaluation code; prepared, ran, and checked model jobs. |
| Experimental prompts | Supplied the starting templates and decided what information and response format the models receive. | Refined the shared wording and generated or revised sampler-specific rules (Appendix A). |
| Results | Chose the questions and comparisons, interpreted the results, and gave feedback on figures. | Wrote analysis and plotting code, checked my claims against the stored results, and kept working notes in the repository. |

**Categories.** Following the Tübingen declaration of 17 July 2026: 3.2 spelling and grammar, 3.3 software-development assistance, 3.5 code generation, and 3.6 text generation for the experimental prompts shown in Figure 3.2 and Appendix A. “Advice” is methodological consultation; the decisions were mine. “Agent instructions”, “working notes”, and “repository docs” are AI-written texts outside the thesis.

**Sources.** For transparency: this record was compiled from the ChatGPT data exports (latest of 30 November 2026), the Claude data exports (latest of 5 December 2026) and the local Claude Code and Codex logs, with the help of ChatGPT, Codex and Claude Code. Dates and versions come from these logs; the Claude web export does not record the model.

**Prompt records.** The exact requests used in the experiments are in [data/samples](../data/samples/). The recovered prompts used to direct AI assistants are available on request.

<details>
<summary>Research design</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Temporal extension of EstGraph | 2026-05-01–2026-06-01 · ChatGPT Web `gpt-5-5-thinking`; Claude Web | Advice | Discussed my supervisors' suggestion to extend EstGraph to temporal graphs, compared candidate tasks and baselines, and reviewed related literature. |
| Persistence as target | 2026-06-09–2026-06-22 · ChatGPT Web `gpt-5-5-thinking` | Advice | Compared candidate targets and persistence definitions. I chose persistence and the window-based definition. |
| Partial observation and use of LLMs | 2026-06-26–2026-09-11 · Claude Web; ChatGPT Web `gpt-5-6-thinking` | Advice | Reviewed what can be inferred from partial observations and checked my rationale for LLM estimators against the literature. |
| Sampler choice and released information | 2026-09-17–2026-09-22 · ChatGPT Web `gpt-5-6-thinking`, `gpt-6-astra-wm` | Advice | Compared practical analogues for the four samplers, event sampling, and which design information the methods receive. |
| Interaction walk | 2026-09-23 · Claude Web | Advice / agent instructions | After my question whether to adapt the walk sampler, compared walk variants by the bias they cause. I chose the walk along events, set its acceptance criteria, and had it draft the implementation instructions. |
| Statistical methods and final design | 2026-09-29–2026-10-07 · ChatGPT Web `gpt-5-6-thinking`, `gpt-6-astra-wm`; Claude Code `2.1.292` `claude-opus-5-5` | Advice | Explained the Beta–Binomial correction, ExtraTrees setup, and effects of event loss; reviewed the final design and its links to the literature. |

</details>

<details>
<summary>Code: graphs, samplers, and reference estimators</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Dataset census | 2026-06-16–2026-09-11 · Claude Web; Claude Code `2.1.267` `claude-opus-5`; Codex `0.154.0` `gpt-6-astra` | 3.3 / 3.5 | Census code, graph statistics, timestamp handling, and checks of persistence across 2–20 windows (now `pipeline/windows.py`, Figure 5.6). |
| Offline pipeline | 2026-09-16–2026-09-17 · Codex `0.154.0` `gpt-6-astra`; Claude Code `2.1.273`, `2.1.274` `claude-opus-5` | 3.3 / 3.5 | Data preparation, R/S/H/B sampling, observation table, synthetic graphs, training pool, and reference estimators to my specification. |
| Time-shuffled controls | 2026-09-21 · Codex `0.155.1` `gpt-6-astra` | 3.5 | Timestamp-shuffled copies, source exclusion in training and testing, paired comparisons. |
| MLE and ExtraTrees | 2026-09-21–2026-09-22 · Claude Code `2.1.278` `claude-opus-5`, `claude-sonnet-5`; Codex `0.155.1` `gpt-5.6-luna` | 3.3 / 3.5 | Event-sampling fixes, residual ExtraTrees, and training-pool fix. The idea of using an MLE was mine; the AI implemented the shared MLE and proposed specific adaptations, which I reviewed and accepted. |
| Interaction walk | 2026-09-23 · Codex `0.156.0` `gpt-6-sol`, `gpt-6-luna` | 3.3 / 3.5 | Implemented the walk and its traversal fields and revalidated the affected outputs. |
| Checks and expanded panel | 2026-09-27–2026-09-28 · Claude Code `2.1.283` `claude-opus-5-5` | 3.3 / 3.5 | Independent estimator checks, the four added real graphs with their shuffled copies, and repeated ExtraTrees fits. |
| Refactoring | 2026-10-09 · Claude Code `2.1.295` `claude-opus-5-5` | 3.3 / 3.5 / repository docs | Reworked the code into `src/study/` and verified that all stored results were unchanged. |
| Slimmer repository for the thesis | 2026-11-09 · Claude Web | 3.3 / 3.5 / repository docs | Reduced the repository to what the final thesis uses (removed the synthetic test graphs, Qwen without thinking, the training median and the old analysis scripts and documents), added `data/` with the frozen samples and estimates, and rewrote the README; no new runs (`bf2544b`, `fc37aca`). |

</details>

<details>
<summary>Experimental prompts</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Shared prompt and response format | 2026-09-11–2026-09-21 · Codex `0.154.0` `gpt-6-astra`; ChatGPT Web `gpt-6-astra-wm`, `gpt-5-6-thinking` | 3.6 (experimental prompts) | Helped turn my template into the shared prompt: four thresholds, sample table, missingness markers, and JSON answer. |
| Sampler rules | 2026-09-23 · Codex `0.156.0` `gpt-6-sol`, `gpt-6-luna` | 3.6 (experimental prompts) | Wrote the interaction-walk rule and revised the R and H rules to state the released panel information (`config/prompts/`). |
| Appendix example | 2026-10-08, 2026-11-19 · Claude Code `2.1.292` and version not recorded · `claude-opus-5-5` | 3.6 (experimental prompts) | Revised the example input shown in the appendix. |
| Implementation briefs | 2026-09-21–2026-10-21 · ChatGPT Web `gpt-5-6-thinking`; Claude Web | Agent instructions | Briefs for coding agents (MLE, ExtraTrees, panel metadata, API requests, walk-log ablation). |

</details>

<details>
<summary>Model runs</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Runners | 2026-09-16–2026-09-23 · Claude Code `2.1.273` `claude-opus-5`; Codex `0.154.0` `gpt-6-astra`, `0.156.0` `gpt-6-sol` | 3.3 / 3.5 | Qwen cluster runner, API batching, output parsing, and provenance checks. |
| Runs and final evaluation | 2026-09-23–2026-09-29 · Claude Code `2.1.280`, `2.1.283`, `2.1.284` `claude-opus-5-5`; Codex `0.157.1` `gpt-6-sol` | 3.3 / 3.5 | Ran and collected GPT, DeepSeek, and Qwen answers including repeats and the Python ablation, and checked the final evaluation (`c0f0251`). |
| Walk-log ablation | 2026-10-21–2026-10-23 · Codex `0.162.1`, `0.163.0` `gpt-6.1-sol` | 3.5 | Script and runs for the ablation I designed (`pipeline/ablation_walk_log.py`, `c4b75e4`). |

</details>

<details>
<summary>Analysis and figures</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Sampling bias and method errors | 2026-09-30–2026-10-04 · Claude Code `2.1.284`, `2.1.285`, `2.1.287` `claude-opus-5-5`; Codex `0.160.0` `gpt-6.1-sol`; Claude Web | 3.3 / 3.5 / working notes | Code for the error comparisons I specified: observed vs. true persistence, error by sampler and method, error per threshold, time-shuffled copies, per-graph errors (Fig. 5.1, 5.3, 5.7; Tables 5.1, 5.3, 5.4, B.1). |
| Walk correction and GPT tool use | 2026-10-02–2026-10-07 · Codex `0.159.3` `gpt-6-astra`; Claude Code `2.1.292` `claude-opus-5-5` | 3.3 / 3.5 / working notes | Code that classifies how the LLMs corrected the walk sample and compares GPT with and without the Python tool (Fig. 5.2, Table 5.1). |
| Answer variability | 2026-10-04–2026-10-07 · Codex `0.160.0` `gpt-6.1-sol`; Claude Code `2.1.287`, `2.1.289`, `2.1.292` `claude-opus-5-5` | 3.3 / 3.5 | Separated variability from sample draws and repeated answers and computed the mean of three answers (Table 5.2). |
| Graph difficulty | 2026-09-27–2026-10-07 · Claude Web; Codex `0.160.0` `gpt-6-astra`; Claude Code `2.1.287`–`2.1.292` `claude-opus-5-5` | 3.3 / 3.5 | Ran the searches I asked for on which graph properties go with estimation error, per sampler and across samplers (Fig. 5.4, 5.5). |
| Event loss and window count | 2026-09-11–2026-10-05 · Codex `0.154.0`, `0.159.3`, `0.160.0` `gpt-6-astra` | 3.5 | Code separating lost pairs from missed returns under event sampling, and persistence across 2–20 windows (Fig. 5.6). |
| Checking my interpretations | 2026-09-30–2026-10-08 · ChatGPT Web `gpt-6.1-sol-wm`; Claude Web; Claude Code `2.1.292` `claude-opus-5-5` | Advice | Checked my claims and the calculations behind them against the stored results. |
| Chapter structure | 2026-10-19 · Claude Web | Advice | Feedback on the structure of Chapter 2 without changing its text. |
| Review of my full draft | 2026-11-28–2026-11-29 · ChatGPT Web `gpt-6.2-astra-wm`, `gpt-6.2-sol-wm` | Advice | At my request, checked my English draft against the repository and the cited papers and listed in the chat where numbers, claims or citations did not match, where text was repeated, and how the title and length compare with similar theses; it also gave an overall assessment. It did not write or change thesis text; I decided which points to act on. |
| Final figures and tables | 2026-11-09–2026-12-03 · Claude Web (9–12 November); Claude Code (version not recorded) `claude-opus-5-5` | 3.3 / 3.5 / repository docs | Final figure and table code (`scripts/figures.py`, `scripts/thesis.py`), the overview Figures 1.1 and 3.1 (drawn in code from my concepts), and Table 3.1, aligned with the draft; on 3 December a colour and marker per graph in Figures 5.1 and 5.7 (`fc37aca`–`8668d36`). |

</details>

<details>
<summary>Language</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Spelling and grammar | 2026-10–2026-12 · Claude Web; ChatGPT Web; Claude Code (desktop app) `claude-opus-5-5` | 3.2 | Correction of spelling and grammar in my English text. Claude Code applied such corrections directly in the Word file at my request (30 November, 2 December). |

</details>

<details>
<summary>This record</summary>

| Topic | Date and tool | Category | Contribution |
|---|---|---|---|
| Compiling the record | 2026-08-28–2026-12-03 · ChatGPT Web `gpt-5-6-thinking`, `gpt-5.6-sol-wm`, `gpt-6.1-sol-wm`, `gpt-6.2-sol-wm`; Codex `0.162.1` `gpt-6.1-sol`; Claude Code (desktop app) `claude-opus-5-5` | 3.5 / record drafting | Planned the retrospective audit with me and wrote the audit questions for the coding sessions; extraction scripts for the session logs; drafted, shortened and restructured this record and checked the categories. I supplied the agreement with my supervisor and the declaration rules and gave the instructions. |

</details>
