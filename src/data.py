from pathlib import Path
from collections import Counter, defaultdict
import random
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from .utils import (
    GLOBAL_TO_IDX, KERMANY_CLASSES, OCTC8_CLASSES,
    DOMAIN_KERMANY, DOMAIN_OCTC8
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

class OCTFolderDataset(Dataset):
    """Expected ROOT/split/CLASS/image.*"""
    def __init__(self, root, split, expected_classes, domain_id, transform=None):
        self.root = Path(root)
        self.split = split
        self.expected_classes = list(expected_classes)
        self.domain_id = int(domain_id)
        self.transform = transform
        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        actual = {p.name.upper(): p for p in split_dir.iterdir() if p.is_dir()}
        missing = [c for c in self.expected_classes if c.upper() not in actual]
        if missing:
            raise ValueError(
                f"{split_dir} is missing class folders {missing}. "
                f"Found: {sorted(actual.keys())}"
            )

        self.samples = []
        for cls in self.expected_classes:
            cls_dir = actual[cls.upper()]
            global_label = GLOBAL_TO_IDX[cls]
            paths = sorted(
                p for p in cls_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            if not paths:
                raise ValueError(f"No images found in {cls_dir}")
            self.samples.extend((p, global_label, cls) for p in paths)
        self.targets = [x[1] for x in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, cls = self.samples[idx]
        with Image.open(path) as im:
            image = im.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "domain": torch.tensor(self.domain_id, dtype=torch.long),
            "path": str(path),
            "class_name": cls,
        }

class IndexedOCTDataset(Dataset):
    """Subset wrapper that preserves targets for balanced sampling."""
    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)
        self.targets = [base.targets[i] for i in self.indices]
        self.samples = [base.samples[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.base[self.indices[idx]]

def _stratified_indices(samples, val_fraction, seed):
    by_class = defaultdict(list)
    for i, (_, _, cls) in enumerate(samples):
        by_class[cls].append(i)
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for cls, idxs in sorted(by_class.items()):
        idxs = idxs.copy()
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_fraction)))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx

def build_transforms(image_size=256):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.88, 1.0), ratio=(0.96, 1.04),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(
            degrees=4, interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))
        ], p=0.10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(
            int(image_size * 1.08),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    return train_tf, eval_tf

def _make_loader(ds, batch_size, num_workers, train, balanced, pin_memory):
    sampler = None
    shuffle = train
    if train and balanced:
        counts = Counter(ds.targets)
        weights = [1.0 / counts[t] for t in ds.targets]
        sampler = WeightedRandomSampler(
            weights=weights, num_samples=len(weights), replacement=True
        )
        shuffle = False

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=train,
    )

def build_datasets_and_loaders(cfg):
    dcfg = cfg["data"]
    train_tf, eval_tf = build_transforms(dcfg["image_size"])
    oct2017_root = dcfg.get("oct2017_root", dcfg.get("kermany_root"))
    if not oct2017_root:
        raise KeyError("config data section must contain oct2017_root")

    datasets = {}
    use_internal_val = dcfg.get("oct2017_stratified_val_from_train", False)
    if use_internal_val:
        base_train_aug = OCTFolderDataset(
            oct2017_root, "train", KERMANY_CLASSES, DOMAIN_KERMANY, train_tf
        )
        base_train_eval = OCTFolderDataset(
            oct2017_root, "train", KERMANY_CLASSES, DOMAIN_KERMANY, eval_tf
        )
        train_idx, val_idx = _stratified_indices(
            base_train_aug.samples,
            float(dcfg.get("oct2017_val_fraction", 0.05)),
            int(cfg.get("seed", 42)),
        )
        datasets["oct2017_train"] = IndexedOCTDataset(base_train_aug, train_idx)
        datasets["oct2017_val"] = IndexedOCTDataset(base_train_eval, val_idx)
        print(
            f"OCT2017 stratified validation enabled: "
            f"train={len(train_idx)}, val={len(val_idx)}; official test untouched."
        )
    else:
        datasets["oct2017_train"] = OCTFolderDataset(
            oct2017_root, "train", KERMANY_CLASSES, DOMAIN_KERMANY, train_tf
        )
        datasets["oct2017_val"] = OCTFolderDataset(
            oct2017_root, "val", KERMANY_CLASSES, DOMAIN_KERMANY, eval_tf
        )

    datasets["oct2017_test"] = OCTFolderDataset(
        oct2017_root, "test", KERMANY_CLASSES, DOMAIN_KERMANY, eval_tf
    )

    for split in ("train", "val", "test"):
        datasets[f"octc8_{split}"] = OCTFolderDataset(
            dcfg["octc8_root"], split, OCTC8_CLASSES,
            DOMAIN_OCTC8, train_tf if split == "train" else eval_tf
        )

    loaders = {}
    for key, ds in datasets.items():
        train = key.endswith("_train")
        loaders[key] = _make_loader(
            ds,
            batch_size=dcfg["batch_size_per_domain"],
            num_workers=dcfg["num_workers"],
            train=train,
            balanced=dcfg.get("balanced_sampler", True),
            pin_memory=dcfg.get("pin_memory", False),
        )
    return datasets, loaders
