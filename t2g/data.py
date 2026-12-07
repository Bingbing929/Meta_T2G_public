"""Data: raw loaders -> cached samples -> shuffled / split / scaled tasks and DataLoaders.

Datasets
  pneuma   SUMO simulations of 11 pNEUMA intersections in Athens (10 sources + target J2 = 1001)
  zurich   fully-actuated intersection in Zurich, 2019-02-02 07:30-09:30 (Genser et al., 2023)
  hamburg  traffic-actuated intersection 1209 in Hamburg, 2023-09-19 07:30-09:30 (Jeschor et al., 2024)
"""
import pickle
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from . import feature, utils

FEATURES = ['red_time', 'green_time', 'flow_red', 'flow_green', 'occupancy', 'signal', 'detector', 't2r']

SOURCE_TLS = ['115', '1002', '1006', '1007', '10011', '95663385', '95663422', '95663423', '250691665', '250691670']
PNEUMA_TARGET = '1001'  # J2
PNEUMA_ROWS = 5000      # simulated seconds used per intersection

ZURICH_FILE = 'zurich_20190202_0730-0930.csv'
ZURICH_MAPPING = {'sg2': 'd4', 'sg3': 'd4', 'sg4': 'd5', 'sg5': 'd5', 'sg6': 'd6'}  # signal group -> detector
ZURICH_ORDER = ['sg2', 'sg3', 'sg5', 'sg4', 'sg6']  # order used to direct edges within a group

HAMBURG_TARGET = '1209'
HAMBURG_FILE = '{}_20230919_0730-0930.csv'

# target name per dataset (pneuma: any intersection id)
TARGETS = {'pneuma': PNEUMA_TARGET, 'zurich': 'zurich', 'hamburg': HAMBURG_TARGET}


# ======================= raw data =======================
def edges_from_groups(signals, groups):
    """Connect every pair of signals within a group (both directions)."""
    index = {s: i for i, s in enumerate(signals)}
    edges = set()
    for group in groups:
        for i, a in enumerate(group):
            for j, b in enumerate(group):
                if i != j:
                    edges.add((index[a], index[b]))
    return torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()


def pneuma_dir(tls):
    return utils.DATA / 'pNEUMA' / tls


def reorder_pneuma_columns(sg, tls):
    """The SUMO exporter writes signal states in link order but labels the columns in detector order.
    Rename the columns by the link order in the network file, then restore the header order so that
    every signal column is paired with the detector on the same lane. The yellow interval is recorded
    as green by the simulator and is kept as such."""
    root = ET.parse(pneuma_dir(tls) / 'sumo' / f'intersection_{tls}.net.xml').getroot()
    tl = root.find('tlLogic')
    lane_links = {}
    for c in root.findall('connection'):
        if c.get('tl') == tl.get('id'):
            lane_links.setdefault(f'{c.get("from")}_{c.get("fromLane")}', []).append(int(c.get('linkIndex')))
    header = list(sg.columns[1:])
    link_order = [lane for lane in sorted(lane_links, key=lambda l: min(lane_links[l])) if lane in header]
    assert sorted(link_order) == sorted(header), f'{tls}: signal columns do not match the controlled lanes'
    sg = sg.copy()
    sg.columns = [sg.columns[0]] + link_order
    return sg[[sg.columns[0]] + header]


def load_raw_pneuma(tls):
    """Nodes = controlled lanes; lanes released in the same phase are connected."""
    folder = pneuma_dir(tls)
    with open(folder / 'phase_dict.pkl', 'rb') as f:
        phase_to_lane = pickle.load(f)['phase_to_lane']
    sg = reorder_pneuma_columns(pd.read_csv(folder / f'{tls}_traffic_signals_state.csv'), tls).iloc[:PNEUMA_ROWS]
    ld = pd.read_csv(folder / f'{tls}_detector_state.csv').iloc[:PNEUMA_ROWS]
    signals, detectors = list(sg.columns[1:]), list(ld.columns[1:])
    mapping = dict(zip(signals, detectors))
    for s, d in mapping.items():
        assert d == f'e1_{s}', f'{tls}: signal {s} is not paired with detector {d}'
    return sg, ld, mapping, edges_from_groups(signals, phase_to_lane.values())


def load_raw_zurich():
    """Nodes = signal groups sg2-sg6; signal groups sharing a detector are connected.
    Yellow is counted as red."""
    data = pd.read_csv(utils.DATA / 'Zurich' / ZURICH_FILE)
    signals = list(ZURICH_MAPPING)
    detectors = list(dict.fromkeys(ZURICH_MAPPING.values()))
    groups = {}
    for s, d in ZURICH_MAPPING.items():
        groups.setdefault(d, []).append(s)
    return (data[['time'] + signals].copy(), data[['time'] + detectors].copy(), dict(ZURICH_MAPPING),
            edges_from_groups(signals, groups.values()))


def load_raw_hamburg(name=HAMBURG_TARGET):
    """Nodes = detector-equipped lanes (columns K{signal group}_{lane}); lanes of the same signal group
    are connected. Yellow and red-amber are counted as red; occupancy (%) is binarised (> 0 -> 1)."""
    data = pd.read_csv(utils.DATA / 'Hamburg' / HAMBURG_FILE.format(name))
    signals = [c for c in data.columns[1:] if not c.startswith('e1_')]
    mapping = {s: f'e1_{s}' for s in signals}
    sg = data[['time'] + signals].copy()
    ld = data[['time'] + list(mapping.values())].copy()
    ld.iloc[:, 1:] = (ld.iloc[:, 1:] > 0).astype(float)
    groups = {}
    for s in signals:
        groups.setdefault(s.rsplit('_', 1)[0], []).append(s)
    return sg, ld, mapping, edges_from_groups(signals, groups.values())


def load_raw(dataset, name):
    if dataset == 'pneuma':
        return load_raw_pneuma(name)
    if dataset == 'zurich':
        return load_raw_zurich()
    if dataset == 'hamburg':
        return load_raw_hamburg(name)
    raise ValueError(dataset)


# ======================= graph =======================
def node_rank(signals):
    """Order used to direct the edges within each group (edges point from lower to higher rank).
    pNEUMA / Hamburg: by lane index within the approach; Zurich: ZURICH_ORDER."""
    if set(signals) <= set(ZURICH_ORDER):
        return np.array([ZURICH_ORDER.index(s) for s in signals])
    key = sorted(signals, key=lambda s: (s.rsplit('_', 1)[0], int(s.rsplit('_', 1)[1])))
    return np.array([key.index(s) for s in signals])


def directed_edges(edge_index, signals):
    rank = node_rank(signals)
    keep = rank[edge_index[0].numpy()] < rank[edge_index[1].numpy()]
    return edge_index[:, torch.from_numpy(keep)]


# ======================= sample cache =======================
def cache_path(dataset, name, h, p):
    return utils.PROCESSED / dataset / f'{name}_h{h}_p{p}.npz'


def build_cache(dataset, name, h=5, p=5):
    assert h == p, 'h and p must be equal (cycle and instantaneous windows are stacked row-wise)'
    sg, ld, mapping, edge_index = load_raw(dataset, name)
    cycle = feature.cycle_feature(sg, ld, mapping)
    time = feature.time_feature(sg, ld, mapping)
    x, y = feature.combination(cycle, time, list(mapping), mapping, p, h)
    path = cache_path(dataset, name, h, p)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x.astype(np.float32), y=y.astype(np.float32), edge_index=edge_index.numpy(),
                        signals=np.array(list(mapping)))
    return path


def load_cache(dataset, name, h=5, p=5):
    path = cache_path(dataset, name, h, p)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; run: python build_data.py')
    z = np.load(path)
    signals = [str(s) for s in z['signals']]
    edge_index = directed_edges(torch.from_numpy(z['edge_index']), signals)
    return z['x'], z['y'], edge_index, signals


# ======================= tasks =======================
@dataclass
class Task:
    name: str
    x: dict            # {'train'|'valid'|'test': (N, Q, P, F)}, scaled
    y: dict            # {'train'|'valid'|'test': (N, Q)}, scaled
    scaler_y: MinMaxScaler
    edge_index: torch.Tensor
    signals: list

    @property
    def n_features(self):
        return self.x['train'].shape[-1]

    @property
    def n_signals(self):
        return self.y['train'].shape[1]


def load_task(dataset, name, h=5, p=5, split_seed=929, eval_frac=1.0, pad_q=None):
    """Shuffle with a fixed split seed -> 60/20/20 split -> MinMax scaling fitted on train.
    eval_frac: fraction of the valid / test sets kept (pNEUMA 0.9, real-world 0.6).
    pad_q: zero-pad the signal dimension to pad_q (Meta-LSTM, whose input size depends on Q)."""
    x, y, edge_index, signals = load_cache(dataset, name, h, p)
    perm = np.random.RandomState(split_seed).permutation(len(x))
    x, y = x[perm], y[perm]

    n = len(x)
    i_train, i_valid = int(n * 0.6), int(n * 0.8)
    xs = {'train': x[:i_train], 'valid': x[i_train:i_valid], 'test': x[i_valid:]}
    ys = {'train': y[:i_train], 'valid': y[i_train:i_valid], 'test': y[i_valid:]}
    for k in ('valid', 'test'):
        keep = int(len(xs[k]) * eval_frac)
        xs[k], ys[k] = xs[k][:keep], ys[k][:keep]

    scaler_x = MinMaxScaler().fit(xs['train'].reshape(len(xs['train']), -1))
    scaler_y = MinMaxScaler().fit(ys['train'])
    for k in xs:
        shape = xs[k].shape
        xs[k] = scaler_x.transform(xs[k].reshape(shape[0], -1)).reshape(shape).astype(np.float32)
        ys[k] = scaler_y.transform(ys[k]).astype(np.float32)
    if pad_q:
        assert pad_q >= len(signals), f'pad_q={pad_q} is smaller than the number of signals ({len(signals)})'
        for k in xs:
            n, q = ys[k].shape
            xs[k] = np.concatenate([xs[k], np.zeros((n, pad_q - q) + xs[k].shape[2:], np.float32)], axis=1)
            ys[k] = np.concatenate([ys[k], np.zeros((n, pad_q - q), np.float32)], axis=1)
    return Task(name, xs, ys, scaler_y, edge_index, signals)


def to_rnn(x):
    """(N, Q, P, F) -> (N, P, Q*F) for MLP / GRU / LSTM."""
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)


def make_loaders(task, batch_size, n_shot=None, graph=True, shuffle_train=True, seed=0):
    """n_shot: None = all training samples; 0 = no training loader; k = first k (already shuffled) samples."""
    def loader(x, y, shuffle):
        x = x if graph else to_rnn(x)
        ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))

    loaders = {k: loader(task.x[k], task.y[k], False) for k in ('valid', 'test')}
    if n_shot != 0:
        n = len(task.x['train']) if n_shot is None else n_shot
        assert n <= len(task.x['train']), f'n_shot={n} exceeds the {len(task.x["train"])} training samples'
        loaders['train'] = loader(task.x['train'][:n], task.y['train'][:n], shuffle_train)
    return loaders
