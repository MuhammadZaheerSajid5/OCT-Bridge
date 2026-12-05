from pathlib import Path
import json
import os
import random
import numpy as np
import torch
import yaml

GLOBAL_CLASSES = ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"]
KERMANY_CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
OCTC8_CLASSES = ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"]

GLOBAL_TO_IDX = {c: i for i, c in enumerate(GLOBAL_CLASSES)}
KERMANY_GLOBAL_INDICES = [GLOBAL_TO_IDX[c] for c in KERMANY_CLASSES]
OCTC8_GLOBAL_INDICES = [GLOBAL_TO_IDX[c] for c in OCTC8_CLASSES]
NORMAL_GLOBAL_IDX = GLOBAL_TO_IDX["NORMAL"]

DOMAIN_KERMANY = 0
DOMAIN_OCTC8 = 1
DOMAIN_NAMES = {DOMAIN_KERMANY: "OCT2017", DOMAIN_OCTC8: "OCT-C8"}

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)

def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic where practical; exact determinism can reduce speed.
    torch.backends.cudnn.benchmark = True

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def denormalize_image(t):
    mean = torch.tensor([0.485, 0.456, 0.406], device=t.device).view(3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225], device=t.device).view(3,1,1)
    return (t * std + mean).clamp(0, 1)
