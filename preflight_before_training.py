from pathlib import Path
import yaml
from src.integrity import resolve_root, CLEAN_MARKER
import json

CONFIG = "config_final_clean.yaml"

with open(CONFIG, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

for name, key in [("OCT2017", "oct2017_root"), ("OCT-C8", "octc8_root")]:
    root = resolve_root(CONFIG, cfg["data"][key])
    marker = root / CLEAN_MARKER
    print(f"{name}: {root}")
    if not marker.exists():
        raise SystemExit(f"FAIL: missing marker {marker}")
    status = json.loads(marker.read_text())
    if status.get("status") != "PASS":
        raise SystemExit(f"FAIL: {name} status={status.get('status')}")
    print("  verified marker: PASS")

print("\nFINAL PREFLIGHT: PASS")
