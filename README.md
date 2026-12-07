# DARF-Net

Official PyTorch implementation of **DARF-Net** (*A Multi-Branch Collaborative Feature Learning and Adaptive Fusion Network for Fine-Grained Leopard Subspecies Recognition*).

## Project Structure

- `configs.py` — Task, dataset, model, loss, and training hyperparameters (`6class` default, or set `DARF_TASK=9class`)
- `dataset.py` — Dataset loading, transforms, resolution-degradation augmentation, and balanced sampling
- `model.py` — Shared Swin-Tiny backbone and the three DARF-Net modules (Difference-Aware, Dynamic Prototype & Class-Relation, Instance-Level Adaptive Multi-Branch Fusion)
- `losses.py` — Multi-task loss (`DARFNetLoss`, `HardSampleRelationLoss`, `ClassRelationLoss`)
- `train.py` — Training and evaluation pipeline (EMA, SWA, cosine schedule, metrics export)
- `predict.py` — Single-image and folder inference script
- `split_dataset.py` — Dataset train/test splitting utility
- `utils.py` — Seed, logging, and evaluation metric utilities
- `requirements.txt` — Python package dependencies

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Data Preparation

Place your dataset under `data/leopard6_split/` (or `data/leopard9_split/` when `DARF_TASK=9class`) with `train/` and `test/` class subdirectories matching `Config.CLASS_FOLDERS` in `configs.py`, or specify a custom root with `DARF_DATA_ROOT`.

## Training & Inference

```bash
# Train (6-class default)
python train.py

# Train 9-class task
DARF_TASK=9class python train.py

# Single-image or folder inference
python predict.py --image path/to/image.jpg --checkpoint checkpoints/best_model.pth
python predict.py --folder path/to/images --checkpoint checkpoints/best_model.pth
```
