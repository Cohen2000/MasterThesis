# Do they come back?

Code and data of the Master's thesis *Evaluating Large Language Models for Edge Persistence Estimation in
Temporal Graphs under Partial Observation* (Albert Borchardt, University of Tübingen, 2026).

**Persistence** is the share of pairs in a temporal graph that are active in at least two of five equal
time windows. Researchers rarely see a whole graph, only a sample, and the sampler distorts what they see.
We draw samples from 12 fully recorded graphs with four samplers and let three LLMs, an MLE and
ExtraTrees estimate the persistence of the whole graph.

| Sampler | Like | Problem |
|---|---|---|
| node sampling (`R`) | a user panel | none |
| random walk (`S`) | a crawler | sampling bias |
| time truncation (`H`) | a search API for recent posts | lost history |
| event sampling (`B`) | a 1% stream | both |

## Check the thesis in two commands

No raw data, no model, about ten seconds.

```bash
pip install -r requirements.txt
python scripts/thesis.py     # all tables + checks every number in the text -> thesis/numbers.md
python scripts/figures.py    # all figures -> thesis/figures/
python -m pytest             # optional: samples, prompts and estimates fit together
```

`thesis/` holds the result, named as in the thesis: `tables/table_5_1.csv` is Table 5.1,
`figures/fig_5_1.png` is Figure 5.1.

## What is where

| Path | What |
|---|---|
| `data/samples/` | the 288 samples (12 graphs and their time-shuffled copies × 4 samplers × 3 draws), each with the exact prompt |
| `data/predictions.csv` | all 4,536 estimates of the study |
| `data/truth.json` | the true persistence of every graph and copy |
| `data/networks.csv`, `*_properties.csv` | facts and the 99 properties per graph (Section 5.4) |
| `data/windows.csv` | true persistence for 2 to 20 windows (Section 5.5) |
| `config/prompts/` | the prompt texts (Appendix A) |
| `src/study/` | the method: graphs, samplers, sample table and prompt, estimators |
| `scripts/` | tables, numbers and figures of the thesis |
| `pipeline/` | how `data/` was made (below) |
| `tests/` | checks of the frozen data |

Methods in `data/predictions.csv`: `observed` (observed persistence), `mle`, `extratrees`, `gpt_6_sol`,
`deepseek_v4_1_flash`, `qwen3_6`, and the two ablations `gpt_6_sol_python` and `gpt_6_sol_no_walk_log`.
In file and column names, *network* means graph.

## How data/ was made

LLM answers cannot be repeated exactly, so every estimate is frozen in `data/`. These scripts made it.
Each writes to `results/` and compares its output with `data/`.

```bash
python pipeline/samples.py              # the 288 samples from the raw graphs (needs data/raw)
python pipeline/estimates.py            # observed persistence and MLE (--extratrees: also ExtraTrees, about 1 hour)
python pipeline/api.py ...              # GPT-6 Sol and DeepSeek V4.1 Flash (paid APIs)
python pipeline/qwen.py ...             # Qwen3.6-35B-A3B on one GPU (qwen.sbatch for the cluster)
python pipeline/ablation_walk_log.py    # GPT-6 Sol without the walk log
python pipeline/score.py                # raw answers -> rows of data/predictions.csv
python pipeline/networks.py             # data/networks.csv
python pipeline/properties.py           # the property files
python pipeline/windows.py              # data/windows.csv
```

The raw graphs are not included. Their sources and fingerprints are in `config/networks.yaml`; the rights
stay with the providers. Model settings and dates are in Appendix C of the thesis.

## License

MIT, see `LICENSE`. The datasets keep the licenses of their providers.
