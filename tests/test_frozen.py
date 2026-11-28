"""Checks that the frozen data in data/ fit together. Run with: python -m pytest"""
import csv
import json
import subprocess
import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from study.common import DATA, digest, read_json, sha  # noqa: E402
from study.estimators import mle, plugin  # noqa: E402
from study.sample import parse, prompt  # noqa: E402

SAMPLES = sorted((DATA/'samples').glob('*.json'))
PRED = list(csv.DictReader((DATA/'predictions.csv').open()))


def test_samples_match_checksums():
    assert len(SAMPLES) == 288
    assert {p.name: sha(p) for p in SAMPLES} == read_json(DATA/'checksums.json')


@pytest.mark.parametrize('path', SAMPLES, ids=lambda p: p.stem)
def test_prompt_files_rebuild_every_prompt(path):
    s = json.loads(path.read_text())
    assert digest(s['block']) == s['block_sha256']
    assert prompt(s['block']) == s['messages']
    assert digest(s['messages']) == s['prompt_sha256']


def test_observed_persistence_and_mle_give_the_frozen_estimates():
    frozen = {(r['sample_id'], r['method']): [float(r[f'rho_{k}']) for k in range(2, 6)]
              for r in PRED if r['method'] in ('observed', 'mle')}
    for path in SAMPLES:
        s = json.loads(path.read_text())
        o = parse(s['block'])
        assert plugin(o) == pytest.approx(frozen[s['id'], 'observed'], abs=1e-12)
        assert mle(o) == pytest.approx(frozen[s['id'], 'mle'], abs=1e-3)      # a numerical fit: tiny differences between machines


def test_predictions_are_complete():
    count = {}
    for r in PRED: count[r['method']] = count.get(r['method'], 0) + 1
    assert count == {'observed': 288, 'mle': 288, 'extratrees': 288, 'gpt_6_sol': 864, 'deepseek_v4_1_flash': 864,
                     'qwen3_6': 864, 'gpt_6_sol_python': 864, 'gpt_6_sol_no_walk_log': 216}
    assert sum(r['valid'] == 'False' for r in PRED) == 2


def test_thesis_numbers():
    run = subprocess.run([sys.executable, str(ROOT/'scripts/thesis.py')], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout
