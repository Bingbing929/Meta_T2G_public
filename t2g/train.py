"""Training / evaluation and first-order meta-learning (FOMAML, Reptile)."""
import copy
import csv

import numpy as np
import torch
import torch.nn as nn

from . import utils


def forward(model, x, edge_index, graph):
    return model(x, edge_index) if graph else model(x)


@torch.no_grad()
def predict(model, loader, edge_index, graph, device):
    """Scaled predictions and labels, and the mean batch loss."""
    model.eval()
    loss_fn = nn.MSELoss()
    preds, labels, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = forward(model, x, edge_index, graph)
        losses.append(loss_fn(out, y).item())
        preds.append(out.cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(labels), float(np.mean(losses))


def evaluate(model, loader, edge_index, graph, scaler_y, n_signals, device):
    """Metrics in seconds; padded signals (Meta-LSTM) are dropped. Returns metrics, pred, label."""
    pred, label, _ = predict(model, loader, edge_index, graph, device)
    pred = scaler_y.inverse_transform(pred[:, :n_signals])
    label = scaler_y.inverse_transform(label[:, :n_signals])
    return utils.calculate_metrics(pred, label), pred, label


def train(model, loaders, edge_index, graph, device, epochs=200, lr=5e-4, weight_decay=1e-4, log_every=20):
    """Adam + ReduceLROnPlateau; returns the model with the lowest validation loss."""
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=25, factor=0.8, min_lr=1e-7, eps=1e-8)
    best_model, best_valid = copy.deepcopy(model), float('inf')
    history = []
    for e in range(epochs):
        model.train()
        train_losses = []
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(forward(model, x, edge_index, graph), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        _, _, valid_loss = predict(model, loaders['valid'], edge_index, graph, device)
        if valid_loss < best_valid:
            best_valid, best_model = valid_loss, copy.deepcopy(model)
        scheduler.step(valid_loss)
        history.append({'epoch': e + 1, 'train_loss': float(np.mean(train_losses)), 'valid_loss': valid_loss,
                        'lr': optimizer.param_groups[0]['lr']})
        if log_every and (e + 1) % log_every == 0:
            print(f'epoch {e + 1}/{epochs} | train {history[-1]["train_loss"]:.5f} | valid {valid_loss:.5f}')
    return best_model, history


def meta_train(model, tasks, device, epochs=100, inner_lr=5e-5, outer_lr=6e-3, inner_steps=5, eta_min=6e-4,
               algo='fomaml', graph=True, log_path=None):
    """First-order meta-learning over source intersections (Algorithm 1 of the paper).

    tasks: {name: {'support': DataLoader, 'query': DataLoader, 'edge_index': Tensor}}
    Each epoch, for every task: copy phi, take `inner_steps` Adam(inner_lr) steps on the support set, then
      fomaml:  accumulate the gradient of the query loss at the adapted parameters;
      reptile: accumulate phi - theta (the query set is only used for logging).
    The averaged update is applied with Adam(outer_lr) and a cosine-annealed outer learning rate.
    Returns the phi with the lowest mean query loss over epochs.
    """
    loss_fn = nn.MSELoss()
    meta_optim = torch.optim.Adam(model.parameters(), lr=outer_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(meta_optim, T_max=epochs, eta_min=eta_min)
    names = list(tasks)
    history = []
    best_loss, best_epoch, best_state = float('inf'), 0, None
    for e in range(epochs):
        grad_sum = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        query_losses = {}
        for name in names:
            task = tasks[name]
            edge_index = task['edge_index'].to(device)
            temp = copy.deepcopy(model).to(device)
            temp_optim = torch.optim.Adam(temp.parameters(), lr=inner_lr)
            support = []  # support batches are reused cyclically if there are fewer than inner_steps
            for batch in task['support']:
                support.append(batch)
                if len(support) >= inner_steps:
                    break
            temp.train()
            for step in range(inner_steps):
                x, y = support[step % len(support)]
                x, y = x.to(device), y.to(device)
                loss = loss_fn(forward(temp, x, edge_index, graph), y)
                temp_optim.zero_grad()
                loss.backward()
                temp_optim.step()
            temp_optim.zero_grad()
            n_batches, total = 0, 0.0
            for x, y in task['query']:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(forward(temp, x, edge_index, graph), y)
                loss.backward()
                total += loss.item()
                n_batches += 1
            query_losses[name] = total / n_batches
            if algo == 'reptile':
                params = dict(model.named_parameters())
                for n, p in temp.named_parameters():
                    grad_sum[n] += (params[n].detach() - p.detach())
                continue
            for n, p in temp.named_parameters():
                if p.grad is not None:
                    grad_sum[n] += p.grad.detach() / n_batches
        # the query loss of this epoch evaluates phi before the update: keep it if it is the best so far
        mean_q = float(np.mean(list(query_losses.values())))
        if mean_q < best_loss:
            best_loss, best_epoch = mean_q, e + 1
            best_state = copy.deepcopy(model.state_dict())
        meta_optim.zero_grad()
        for n, p in model.named_parameters():
            p.grad = grad_sum[n] / len(names)
        meta_optim.step()
        sched.step()
        history.append({'epoch': e + 1, 'mean_query_loss': mean_q, **{f'query_{k}': v for k, v in query_losses.items()}})
        if (e + 1) % 20 == 0 or e == 0:
            print(f'meta epoch {e + 1}/{epochs} | mean query loss {mean_q:.5f}')
    if log_path is not None:
        with open(log_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    model.load_state_dict(best_state)
    return model, {'best_epoch': best_epoch, 'best_query_loss': best_loss}
