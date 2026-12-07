"""Run every fine-tuning / evaluation job behind Tables II-IV (5 seeds x 6 sample sizes x 3 targets).
Finished runs are skipped, so the script can be interrupted and restarted.

    python run_main.py                                   # everything (FT-TGCN alone is 10 sources x 90 runs)
    python run_main.py --targets zurich --methods meta-tgcn joint-tgcn
"""
import argparse

import finetune
from t2g import data, utils

SHOTS = [0, 10, 20, 50, 100, 1000]
PRETRAINED = {'meta-tgcn', 'reptile-tgcn', 'meta-lstm', 'joint-tgcn', 'ft-tgcn'}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', nargs='*', default=list(finetune.TARGETS), choices=list(finetune.TARGETS))
    ap.add_argument('--methods', nargs='*', default=list(finetune.METHODS), choices=list(finetune.METHODS))
    ap.add_argument('--seeds', nargs='*', type=int, default=utils.SEEDS)
    ap.add_argument('--shots', nargs='*', type=int, default=SHOTS)
    a = ap.parse_args(argv)
    for target in a.targets:
        for method in a.methods:
            for seed in a.seeds:
                for k in a.shots:
                    if k == 0 and method not in PRETRAINED:
                        continue  # models trained from scratch have no zero-shot result
                    for src in (data.SOURCE_TLS if method == 'ft-tgcn' else [None]):
                        args = ['--target', target, '--method', method, '--n_shot', str(k), '--seed', str(seed)]
                        finetune.main(args + (['--source', src] if src else []))


if __name__ == '__main__':
    main()
