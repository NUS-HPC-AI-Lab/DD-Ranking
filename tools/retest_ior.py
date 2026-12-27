"""Retest IOR for one recipe and keep the accuracy of every seed and learning rate.

Random baseline only (no distilled images needed):
    python tools/retest_ior.py --seeds 0
Random and distilled images, five seeds:
    python tools/retest_ior.py --seeds 0 1 2 3 4 --syn_dir path/to/D4M/TinyImageNet/IPC50

Finished rows are kept in --out, so an interrupted run continues where it stopped.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ddranking.config import Config
from ddranking.metrics import LabelRobustScoreSoft
from ddranking.utils import set_seed

p = argparse.ArgumentParser()
p.add_argument("--config", default="D4M/TinyImageNet/IPC50.yaml")
p.add_argument("--syn_dir", default=None, help="ImageFolder of distilled images; leave out to run random only")
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.005, 0.01, 0.05, 0.1])
p.add_argument("--out", default="results/retest/d4m_tinyimagenet_ipc50.csv")
args = p.parse_args()

config = Config.from_file(args.config)
config.config["dist"] = False  # one GPU, no torchrun
config.config["random_data_format"] = "image"
ipc = config.get("ipc")

if args.syn_dir:
    classes = sorted(d for d in os.listdir(args.syn_dir) if os.path.isdir(os.path.join(args.syn_dir, d)))
    counts = {len(os.listdir(os.path.join(args.syn_dir, c))) for c in classes}
    print(f"distilled images: {len(classes)} classes, images per class: {sorted(counts)}, expected {ipc}")

ev = LabelRobustScoreSoft(config)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
rows = pd.read_csv(args.out).to_dict("records") if os.path.exists(args.out) else []
done = {(r["data"], int(r["seed"]), float(r["lr"])) for r in rows}

for seed in args.seeds:
    set_seed(seed)
    ev.random_data_path = f"./random_data/retest/{config.get('dataset')}_ipc{ipc}_seed{seed}"
    random_path, _, _ = ev._get_random_data_helper(eval_iter=seed)
    sources = {"random": random_path}
    if args.syn_dir:
        sources["distilled"] = args.syn_dir
    for data, path in sources.items():
        for lr in args.lrs:
            if (data, seed, lr) in done:
                continue
            set_seed(seed)
            acc, _ = ev._compute_soft_label_metrics_helper(
                image_tensor=None, image_path=path, soft_labels=None, lr=lr, hyper_param_search=False)
            rows.append({"data": data, "seed": seed, "lr": lr, "acc": acc})
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"RESULT data={data} seed={seed} lr={lr} acc={acc:.2f}")

df = pd.DataFrame(rows)
print("\nAccuracy at each learning rate, averaged over seeds")
print(df.pivot_table(index="data", columns="lr", values="acc").round(2).to_string())
best = df.groupby(["data", "seed"])["acc"].max().unstack("data")
print("\nBest accuracy per seed (learning rate searched)")
print(best.round(2).to_string())
if "distilled" in best and best["distilled"].notna().any():
    ior = (best["distilled"] - best["random"]).dropna()
    print(f"\nIOR mean {ior.mean():.2f}, std {ior.std(ddof=0):.2f}, seeds {len(ior)}")
