"""Fine-tune (or train from scratch) on a target intersection and evaluate on its test set.

    python finetune.py --target zurich --method meta-tgcn --n_shot 10 --seed 0
    python finetune.py --target zurich --method meta-tgcn --n_shot 0  --seed 0          # zero-shot
    python finetune.py --target j2     --method ft-tgcn   --source 115 --n_shot 10 --seed 0
    python finetune.py --target hamburg --method lstm     --n_shot 100 --seed 0

Results: outputs/runs/{target}/{method}/shot{k}_seed{s}/metrics.json
"""
import argparse

import numpy as np
import torch

from t2g import data, models, train, utils

# target -> (dataset, intersection, batch size, weight decay, fraction of valid/test kept)
TARGETS = {
    'j2': ('pneuma', data.PNEUMA_TARGET, 256, 1e-3, 0.9),
    'zurich': ('zurich', 'zurich', 512, 1e-4, 0.6),
    'hamburg': ('hamburg', data.HAMBURG_TARGET, 512, 1e-4, 0.6),
}
# method -> (model, initialisation checkpoint folder in checkpoints/ or None for training from scratch)
METHODS = {
    'meta-tgcn': ('tgcn', 'meta_tgcn'),
    'reptile-tgcn': ('tgcn', 'reptile_tgcn'),
    'meta-lstm': ('lstm', 'meta_lstm'),
    'joint-tgcn': ('tgcn', 'joint_tgcn'),
    'ft-tgcn': ('tgcn', 'source_tgcn'),
    'tgcn': ('tgcn', None),
    'mlp': ('mlp', None),
    'gru': ('gru', None),
    'lstm': ('lstm', None),
}
META_LSTM_PAD = 9  # Meta-LSTM pads every intersection to 9 signals (the largest source intersection)


def init_checkpoint(method, seed, source=None):
    folder = METHODS[method][1]
    if folder is None:
        return None
    if method == 'ft-tgcn':
        assert source in data.SOURCE_TLS, f'ft-tgcn needs --source, one of {data.SOURCE_TLS}'
        return utils.CKPT / folder / source / f'seed{seed}.pt'
    return utils.CKPT / folder / f'seed{seed}.pt'


def fit(dataset, name, method, n_shot, seed, batch_size, weight_decay, eval_frac, epochs=200, lr=5e-4,
        init_path=None, h=5, p=5, verbose=True):
    """Shared by fine-tuning and by the single-source pretraining of FT-TGCN (n_shot = -1)."""
    model_name = METHODS[method][0]
    pad_q = META_LSTM_PAD if method == 'meta-lstm' else None
    utils.seed_everything(seed)
    device = utils.get_device()
    graph = models.is_graph(model_name)

    task = data.load_task(dataset, name, h, p, eval_frac=eval_frac, pad_q=pad_q)
    loaders = data.make_loaders(task, batch_size, n_shot=None if n_shot < 0 else n_shot, graph=graph, seed=seed)
    edge_index = task.edge_index.to(device)
    model = models.build_model(model_name, task.n_signals, p, n_features=task.n_features).to(device)
    if init_path is not None:
        model.load_state_dict(torch.load(init_path, map_location=device)['state_dict'])
    elif n_shot == 0:
        raise ValueError('zero-shot evaluation needs a pretrained initialisation')

    history = []
    if n_shot != 0:
        model, history = train.train(model, loaders, edge_index, graph, device, epochs=epochs, lr=lr,
                                     weight_decay=weight_decay, log_every=20 if verbose else 0)
    metrics, pred, label = train.evaluate(model, loaders['test'], edge_index, graph, task.scaler_y,
                                          len(task.signals), device)
    return model, metrics, pred, label, history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', choices=list(TARGETS), required=True)
    ap.add_argument('--method', choices=list(METHODS), required=True)
    ap.add_argument('--n_shot', type=int, default=10, help='number of target training samples; 0 = zero-shot')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--source', default=None, help='source intersection for ft-tgcn')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)

    method = a.method + (f'_src{a.source}' if a.method == 'ft-tgcn' else '')
    out = utils.RUNS / a.target / method / f'shot{a.n_shot}_seed{a.seed}'
    if (out / 'metrics.json').exists() and not a.overwrite:
        print(f'[skip] {out}')
        return utils.load_json(out / 'metrics.json')

    dataset, name, batch_size, weight_decay, eval_frac = TARGETS[a.target]
    init_path = init_checkpoint(a.method, a.seed, a.source)
    if init_path is not None and not init_path.exists():
        raise FileNotFoundError(f'{init_path} not found (see README: checkpoints / pretrain.py)')
    _, metrics, pred, label, _ = fit(dataset, name, a.method, a.n_shot, a.seed, batch_size, weight_decay, eval_frac,
                                     a.epochs, a.lr, init_path)
    metrics.update({'target': a.target, 'method': a.method, 'source': a.source, 'n_shot': a.n_shot, 'seed': a.seed})
    utils.save_json(metrics, out / 'metrics.json')
    np.savez_compressed(out / 'preds.npz', pred=pred, label=label)
    print(f'[{a.target} {method} {a.n_shot}-shot seed {a.seed}] MAE {metrics["mae"]:.3f}  RMSE {metrics["rmse"]:.3f}')
    return metrics


if __name__ == '__main__':
    main()
