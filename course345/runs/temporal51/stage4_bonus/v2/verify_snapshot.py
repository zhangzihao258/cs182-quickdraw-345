"""Verify the published aggregates without private data, a GPU, or third-party packages."""
from pathlib import Path
import csv
import json
from math import isclose
from statistics import mean

D = Path(__file__).resolve().parent
H = D / 'quick_exit/extend/history'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def verify():
    seeds = {'5511', '5512', '5513'}
    counts = json.loads((D / 'roles_audit.json').read_bytes())['counts']
    check(counts == dict(fit=34500, cal=13800, eval=12075), 'role counts')
    execution = rows(D / 'execution.csv')
    check(len(execution) == 6 and {(x['seed'], x['model']) for x in execution} ==
          {(s, m) for s in seeds for m in ('spn', 'trn')}, 'missing head')
    for x in execution:
        check(float(x['suffix99']) == float(x['end_to_end_diff']) == 0 and
              x['state_reset'] == 'True', 'TRN/SPN causality')
    detail = rows(H / 'metrics.csv')
    summary = rows(H / 'summary.csv')
    check(len(detail) == 132 and len(summary) == 44, 'incomplete comparison')
    groups = {}
    for row in detail:
        check(int(row['N']) == counts['eval'], 'evaluation size')
        groups.setdefault((row['budget'], row['method']), []).append(row)
    check(set(groups) == {(r['budget'], r['method']) for r in summary}, 'summary coverage')
    for r in summary:
        group = groups[r['budget'], r['method']]
        check(len(group) == 3 and {x['seed'] for x in group} == seeds, 'seed coverage')
        for k in ('acc_pct', 'mean', 'early_correct_pct', 'early_wrong_pct'):
            check(isclose(mean(float(x[k]) for x in group), float(r[k]), abs_tol=1e-9), k)
    target = [x for x in rows(H / 'paired.csv') if
              (x['budget'], x['method'], x['base']) == ('3', 'HistoryMori', 'Mori')]
    check(len(target) == 3 and {x['seed'] for x in target} == seeds, 'missing pairs')
    check(all(x['strict'] == 'True' and abs(float(x['gap'])) <= .01 for x in target), 'budget')
    scores = {m: mean(float(x['acc_pct']) for x in groups['3', m]) for m in ('HistoryMori', 'Mori')}
    delta = scores['HistoryMori'] - scores['Mori']
    check(isclose(delta, mean(float(x['delta_pp']) for x in target), abs_tol=1e-9), 'paired gain')
    audit = json.loads((H.parent / 'checked.json').read_bytes())
    check(audit['real_trajectory']['max_diff'] == 0 and set(audit['suffix99']) == seeds
          and all(v == [0, 0] for v in audit['suffix99'].values()), 'history causality')
    print(f"PASS | 6 heads, 132 rows, 3/3 aligned | HistoryMori {scores['HistoryMori']:.2f}%"
          f" vs Mori {scores['Mori']:.2f}% | {delta:+.2f} pp")


if __name__ == '__main__':
    verify()
