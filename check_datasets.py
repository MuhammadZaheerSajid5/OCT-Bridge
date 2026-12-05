from pathlib import Path
import argparse
from collections import Counter
from src.utils import load_config
from src.data import OCTFolderDataset, build_transforms
from src.utils import KERMANY_CLASSES, OCTC8_CLASSES, DOMAIN_KERMANY, DOMAIN_OCTC8

def check(root, classes, domain_id, name):
    _, tf = build_transforms(224)
    print(f"\n{name}: {root}")
    total=0
    for split in ("train","val","test"):
        ds=OCTFolderDataset(root, split, classes, domain_id, transform=tf)
        counts=Counter(cls for _,_,cls in ds.samples)
        total += len(ds)
        print(f"  {split:5s}: {len(ds):6d} images | " + " | ".join(f"{c}={counts[c]}" for c in classes))
    print(f"  TOTAL: {total} images")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args=ap.parse_args()
    cfg=load_config(args.config)
    d=cfg["data"]
    oct2017=d.get("oct2017_root", d.get("kermany_root"))
    check(oct2017, KERMANY_CLASSES, DOMAIN_KERMANY, "OCT2017")
    check(d["octc8_root"], OCTC8_CLASSES, DOMAIN_OCTC8, "OCT-C8")
    print("\nDataset structure is valid.")
if __name__ == "__main__":
    main()
