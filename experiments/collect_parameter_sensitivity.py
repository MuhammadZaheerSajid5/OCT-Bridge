from pathlib import Path
import json
import pandas as pd

ROOT = Path("runs/parameter_sensitivity")
rows = []
for p in sorted(ROOT.glob("*_seed*/result.json")):
    with open(p, "r", encoding="utf-8") as f:
        rows.append(json.load(f))

if not rows:
    raise SystemExit("No result.json files found.")

order = ["baseline", "nar_k4", "nar_k16", "pt_low", "pt_high", "cf_low", "cf_high"]
rows.sort(key=lambda r: order.index(r["variant"]) if r["variant"] in order else 99)
df = pd.DataFrame(rows)
ROOT.mkdir(parents=True, exist_ok=True)
out = ROOT / "parameter_sensitivity_summary.csv"
df.to_csv(out, index=False)

cols = [
    "variant", "num_normal_prototypes", "lambda_prototype_transport", "lambda_counterfactual",
    "oct2017_accuracy", "oct2017_macro_f1", "oct2017_macro_auroc",
    "octc8_accuracy", "octc8_macro_f1", "octc8_macro_auroc",
]
print(df[cols].to_string(index=False))
print("\nWritten:", out)
