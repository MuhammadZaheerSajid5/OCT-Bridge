import argparse
import subprocess
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    variants = ["backbone", "nar", "nar_brem", "nar_brem_pt", "full"]
    for v in variants:
        cmd = [
            sys.executable, "run_experiment.py",
            "--config", args.config,
            "--seed", str(args.seed),
            "--ablation", v,
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
