# A Meta-Learning Based Framework for Time-to-Green Prediction: Towards Generalizability and Explainability

This repository provides the implementation and experimental resources for the following paper:

> B. Sun, Q. Wang, H. He, K. Yang, "A Meta-Learning Based Framework for Time-to-Green Prediction: Towards
> Generalizability and Explainability." Under review at *IEEE Transactions on Intelligent Transportation Systems*.

## Installation

Python 3.10. Install PyTorch for your platform first (see `requirements.txt`), then

```bash
pip install -r requirements.txt
```

## Data

| folder | content | source / licence |
|---|---|---|
| `data/pNEUMA/` | SUMO simulations of 11 intersections in Athens (10 sources + target J2) | this work, calibrated with pNEUMA |
| `data/Zurich/` | 2 h of signal and loop detector data, 2019-02-02 07:30–09:30 | Genser et al. (2023), CC BY 4.0 |
| `data/Hamburg/` | 2 h of signal and loop detector data, intersection 1209, 2023-09-19 07:30–09:30 | City of Hamburg via TU Dresden OPARA, CC BY 4.0 |

See the README in each folder for details and the references to cite. Build the model inputs once (a few minutes):

```bash
python build_data.py        # -> data/processed/
```

## Pretrained models

`checkpoints/meta_tgcn/` holds the meta-trained Meta-TGCN initialisations for the 5 seeds reported in the paper
(929, 0, 1, 2, 3). The pretrained baselines must be generated before fine-tuning them:

```bash
for s in 929 0 1 2 3; do
  for m in reptile-tgcn meta-lstm joint-tgcn ft-tgcn; do python pretrain.py --method $m --seed $s; done
done
```

`python pretrain.py --method meta-tgcn --seed 0` regenerates a Meta-TGCN checkpoint.

## Fine-tuning and evaluation

```bash
# one run: Meta-TGCN on Zurich with 10 target samples (0 = zero-shot)
python finetune.py --target zurich --method meta-tgcn --n_shot 10 --seed 0

# all runs of Tables II-IV (targets j2 / zurich / hamburg, shots 0/10/20/50/100/1000, 5 seeds), then the tables
python run_main.py
python make_table.py
```

`run_main.py` skips finished runs and accepts `--targets`, `--methods`, `--seeds`, `--shots` to run a subset.
Results are written to `outputs/runs/{target}/{method}/shot{k}_seed{s}/` and the tables to `outputs/tables/`.

## Code

| file | content |
|---|---|
| `t2g/feature.py` | cycle-level and instantaneous feature engineering |
| `t2g/data.py` | raw data loaders, graph construction, sample cache, splits, scaling, DataLoaders |
| `t2g/models.py` | T-GCN, MLP, GRU, LSTM |
| `t2g/train.py` | training loop, evaluation, FOMAML / Reptile meta-training |
| `pretrain.py` | pretraining on the source intersections |
| `finetune.py` | fine-tuning / zero-shot evaluation on a target intersection |
| `run_main.py`, `make_table.py` | all runs of Tables II–IV and their summary |

## Licence

Code: MIT (see `LICENSE`). Data: see the README in each `data/` folder.
