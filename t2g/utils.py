"""Paths, seeding and metrics."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PROCESSED = DATA / 'processed'
CKPT = ROOT / 'checkpoints'
RUNS = ROOT / 'outputs' / 'runs'

SEEDS = [929, 0, 1, 2, 3]  # the five seeds reported in the paper


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def calculate_metrics(pred, label):
    """pred, label: (N, Q) in seconds. MAE and RMSE over all signals and time steps."""
    pred, label = np.asarray(pred), np.asarray(label)
    return {'mae': float(mean_absolute_error(label, pred)),
            'rmse': float(np.sqrt(mean_squared_error(label, pred)))}
