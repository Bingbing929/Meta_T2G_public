"""Collect outputs/runs into Tables II-IV: mean +- std over seeds of MAE and RMSE (seconds).
FT-TGCN is first averaged over the 10 source intersections within each seed.

    python make_table.py          # prints the tables and writes outputs/tables/{target}_{metric}.csv
"""
import json

import pandas as pd

from t2g import utils

ORDER = ['mlp', 'gru', 'lstm', 't-gcn', 'ft-tgcn', 'joint-tgcn', 'meta-lstm', 'reptile-tgcn', 'meta-tgcn']


def main():
    rows = [json.loads(f.read_text()) for f in utils.RUNS.glob('*/*/*/metrics.json')]
    if not rows:
        raise SystemExit('no results in outputs/runs; run run_main.py first')
    df = pd.DataFrame(rows)
    df['method'] = df['method'].replace({'tgcn': 't-gcn'})
    per_seed = df.groupby(['target', 'method', 'n_shot', 'seed'])[['mae', 'rmse']].mean().reset_index()
    out = utils.ROOT / 'outputs' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    for target, d in per_seed.groupby('target'):
        for metric in ('mae', 'rmse'):
            g = d.groupby(['method', 'n_shot'])[metric]
            cell = (g.mean().map('{:.2f}'.format) + '±' + g.std().fillna(0).map('{:.2f}'.format) + ' (n=' + g.count().astype(str) + ')')
            tab = cell.unstack('n_shot').reindex([m for m in ORDER if m in set(d.method)])
            tab.to_csv(out / f'{target}_{metric}.csv')
            print(f'\n===== {target} {metric.upper()} (mean±std over seeds)\n{tab.fillna("--").to_string()}')


if __name__ == '__main__':
    main()
