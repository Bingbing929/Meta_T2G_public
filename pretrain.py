"""Pretrain on the 10 simulated source intersections. Writes checkpoints/{method}/seed{s}.pt
(the released checkpoints were produced with exactly this script).

    python pretrain.py --method meta-tgcn    --seed 0   # FOMAML (proposed)
    python pretrain.py --method reptile-tgcn --seed 0   # Reptile
    python pretrain.py --method meta-lstm    --seed 0   # FOMAML with an LSTM backbone
    python pretrain.py --method joint-tgcn   --seed 0   # joint training on all sources
    python pretrain.py --method ft-tgcn      --seed 0   # one T-GCN per source intersection
"""
import argparse
import copy
import csv

import numpy as np
import torch
import torch.nn as nn

import finetune
from t2g import data, models, train, utils

META = {'meta-tgcn': ('tgcn', 'fomaml'), 'reptile-tgcn': ('tgcn', 'reptile'), 'meta-lstm': ('lstm', 'fomaml')}
FOLDER = {'meta-tgcn': 'meta_tgcn', 'reptile-tgcn': 'reptile_tgcn', 'meta-lstm': 'meta_lstm',
          'joint-tgcn': 'joint_tgcn', 'ft-tgcn': 'source_tgcn'}


def meta_pretrain(a, ckpt):
    """FOMAML / Reptile. Support = first 3% of each source's training split, query = its validation split."""
    model_name, algo = META[a.method]
    graph = models.is_graph(model_name)
    pad_q = None if graph else finetune.META_LSTM_PAD
    utils.seed_everything(a.seed)
    device = utils.get_device()
    tasks = {}
    for tls in data.SOURCE_TLS:
        task = data.load_task('pneuma', tls, pad_q=pad_q)
        n_support = int(len(task.x['train']) * a.support_frac)
        loaders = data.make_loaders(task, 256, n_shot=n_support, graph=graph, shuffle_train=False, seed=a.seed)
        tasks[tls] = {'support': loaders['train'], 'query': loaders['valid'], 'edge_index': task.edge_index}
    utils.seed_everything(a.seed)
    model = models.build_model(model_name, n_signals=pad_q, p=5).to(device)
    model, best = train.meta_train(model, tasks, device, epochs=a.epochs, inner_lr=a.inner_lr, outer_lr=a.outer_lr,
                                   inner_steps=a.inner_steps, algo=algo, graph=graph,
                                   log_path=ckpt.parent / f'meta_loss_seed{a.seed}.csv')
    return model, best


def joint_pretrain(a, ckpt):
    """Joint training: batches of all sources are interleaved in random order, each with its own graph."""
    utils.seed_everything(a.seed)
    device = utils.get_device()
    tasks = {}
    for tls in data.SOURCE_TLS:
        task = data.load_task('pneuma', tls)
        loaders = data.make_loaders(task, 256, n_shot=None, graph=True, seed=a.seed)
        tasks[tls] = {'train': loaders['train'], 'valid': loaders['valid'], 'edge_index': task.edge_index.to(device)}
    model = models.build_model('tgcn', None, 5).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=25, factor=0.8, min_lr=1e-7, eps=1e-8)
    loss_fn = nn.MSELoss()
    best, best_state, history = float('inf'), None, []
    for e in range(200):
        model.train()
        iters = {k: iter(v['train']) for k, v in tasks.items()}
        order = [k for k in tasks for _ in range(len(tasks[k]['train']))]
        np.random.shuffle(order)
        losses = []
        for k in order:
            x, y = next(iters[k])
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x, tasks[k]['edge_index']), y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())
        val = float(np.mean([train.predict(model, t['valid'], t['edge_index'], True, device)[2] for t in tasks.values()]))
        sched.step(val)
        if val < best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), e + 1
        history.append({'epoch': e + 1, 'train_loss': float(np.mean(losses)), 'mean_valid_loss': val})
        if (e + 1) % 20 == 0:
            print(f'epoch {e + 1} | train {history[-1]["train_loss"]:.5f} | valid {val:.5f}')
    with open(ckpt.parent / f'loss_seed{a.seed}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    model.load_state_dict(best_state)
    return model, {'best_epoch': best_epoch, 'best_valid_loss': best}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=list(FOLDER), required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=100, help='meta-training epochs')
    ap.add_argument('--inner_lr', type=float, default=5e-5)
    ap.add_argument('--outer_lr', type=float, default=6e-3)
    ap.add_argument('--inner_steps', type=int, default=5)
    ap.add_argument('--support_frac', type=float, default=0.03)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)

    if a.method == 'ft-tgcn':  # one model per source, trained on all of its training data
        for tls in data.SOURCE_TLS:
            ckpt = utils.CKPT / FOLDER[a.method] / tls / f'seed{a.seed}.pt'
            if ckpt.exists() and not a.overwrite:
                print(f'[skip] {ckpt}')
                continue
            model, metrics, *_ = finetune.fit('pneuma', tls, 'tgcn', -1, a.seed, 256, 1e-3, 1.0)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'info': {'method': a.method, 'source': tls, 'seed': a.seed}}, ckpt)
            print(f'[saved] {ckpt}')
        return

    ckpt = utils.CKPT / FOLDER[a.method] / f'seed{a.seed}.pt'
    if ckpt.exists() and not a.overwrite:
        print(f'[skip] {ckpt}')
        return
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model, info = joint_pretrain(a, ckpt) if a.method == 'joint-tgcn' else meta_pretrain(a, ckpt)
    torch.save({'state_dict': model.state_dict(), 'info': {'method': a.method, 'seed': a.seed, **info}}, ckpt)
    print(f'[saved] {ckpt}')


if __name__ == '__main__':
    main()
