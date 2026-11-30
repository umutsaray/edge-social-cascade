"""
Offline cascade analysis from saved probabilities (no retraining).

Input : probs_<task>_s<seed>.npz  (y, p_lr, p_fp, p_q)   written by edge_social_bench.py
        results JSON with res["lat_mean_ms"] = {"lr":..., "int8":...} (mean batch-1 latencies)
Output: cascade_table.csv, cascade_curve.png (600 dpi), console summary with bootstrap CIs.

Usage:
  python analyze_cascade.py --npz probs_sentiment_s42.npz --res results_full2.json
"""
import argparse, json
import numpy as np
from sklearn.metrics import f1_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--res", required=True)
ap.add_argument("--draws", type=int, default=20, help="random-routing draws per coverage")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

d = np.load(args.npz)
y, p_lr, p_fp, p_q = d["y"], d["p_lr"], d["p_fp"], d["p_q"]
res = json.load(open(args.res))
lat_lr = res["lat_mean_ms"]["lr"]
lat_q = res["lat_mean_ms"]["int8"]
lat_fp = res.get("distilbert_fp32", {}).get("lat_p50_ms")

def mf1(yt, yp): return f1_score(yt, yp, average="macro")
def mrec(yt, yp): return recall_score(yt, yp, average="macro")

pred_lr, pred_q, pred_fp = p_lr.argmax(1), p_q.argmax(1), p_fp.argmax(1)

# --- gating scores: higher = more confident (kept on LR) ---
def score_maxprob(p): return p.max(1)
def score_margin(p):
    s = np.sort(p, 1); return s[:, -1] - s[:, -2]
def score_negent(p): return (p * np.log(p + 1e-12)).sum(1)  # = -entropy
SCORES = {"max-prob": score_maxprob, "margin": score_margin, "neg-entropy": score_negent}

covs = np.round(np.arange(0.0, 1.0001, 0.05), 2)
rows = []

def cascade_pred(score, cov):
    """Keep the `cov` fraction most-confident samples on LR, escalate the rest to INT8."""
    n = len(score); k = int(round(cov * n))
    keep = np.zeros(n, bool)
    if k > 0:
        keep[np.argsort(-score)[:k]] = True
    return np.where(keep, pred_lr, pred_q)

for name, fn in SCORES.items():
    sc = fn(p_lr)
    for c in covs:
        pr = cascade_pred(sc, c)
        rows.append(dict(method=name, coverage_lr=c, macro_f1=mf1(y, pr), macro_recall=mrec(y, pr),
                         exp_latency_ms=lat_lr + (1 - c) * lat_q))

# --- random routing baseline (same coverage, no confidence information) ---
for c in covs:
    f1s, recs = [], []
    for _ in range(args.draws):
        keep = rng.random(len(y)) < c
        pr = np.where(keep, pred_lr, pred_q)
        f1s.append(mf1(y, pr)); recs.append(mrec(y, pr))
    rows.append(dict(method="random", coverage_lr=c, macro_f1=float(np.mean(f1s)),
                     macro_recall=float(np.mean(recs)), exp_latency_ms=lat_lr + (1 - c) * lat_q))

import csv
with open("cascade_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# --- bootstrap CIs on paired differences ---
n = len(y)
def boot_diff(fa, fb):
    out = []
    for _ in range(args.boot):
        i = rng.integers(0, n, n)
        out.append(fa(i) - fb(i))
    return np.percentile(out, [2.5, 50, 97.5])

print("\n=== Point estimates (macro-F1 / macro-recall) ===")
for nm, pr in [("TF-IDF+LR", pred_lr), ("DistilBERT fp32", pred_fp), ("DistilBERT INT8", pred_q)]:
    print(f"{nm:18s} F1={mf1(y, pr):.4f}  recall={mrec(y, pr):.4f}")

ci = boot_diff(lambda i: mf1(y[i], pred_fp[i]), lambda i: mf1(y[i], pred_q[i]))
print(f"\nfp32 - INT8 macro-F1 diff: median {ci[1]:+.4f}  95% CI [{ci[0]:+.4f}, {ci[2]:+.4f}]")

print("\n=== Cascade vs INT8-only and vs random routing (max-prob gate) ===")
sc = score_maxprob(p_lr)
for c in [0.2, 0.3, 0.4, 0.5]:
    k = int(round(c * n)); keep = np.zeros(n, bool); keep[np.argsort(-sc)[:k]] = True
    pc = np.where(keep, pred_lr, pred_q)
    def f_casc(i): return mf1(y[i], pc[i])
    def f_q(i): return mf1(y[i], pred_q[i])
    # paired random routing with same coverage inside each bootstrap draw
    rk = rng.random(n) < c; prr = np.where(rk, pred_lr, pred_q)
    def f_rand(i): return mf1(y[i], prr[i])
    d_q = boot_diff(f_casc, f_q); d_r = boot_diff(f_casc, f_rand)
    lat = lat_lr + (1 - c) * lat_q
    print(f"coverage {c:.0%}: F1={mf1(y, pc):.4f}, exp latency {lat:.2f} ms "
          f"(-{(1 - lat / (lat_lr + lat_q)) * 100:.0f}% vs LR->INT8 always); "
          f"vs INT8 {d_q[1]:+.4f} [{d_q[0]:+.4f},{d_q[2]:+.4f}]; vs random {d_r[1]:+.4f} [{d_r[0]:+.4f},{d_r[2]:+.4f}]")

# --- figure (600 dpi) ---
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for nm, st in [("max-prob", "-"), ("margin", "--"), ("neg-entropy", ":")]:
    r = [x for x in rows if x["method"] == nm]
    ax.plot([x["exp_latency_ms"] for x in r], [x["macro_f1"] for x in r], st, lw=1.1, label=f"gate: {nm}")
r = [x for x in rows if x["method"] == "random"]
ax.plot([x["exp_latency_ms"] for x in r], [x["macro_f1"] for x in r], "-", c="gray", lw=1.0, label="random routing")
ax.scatter([lat_lr], [mf1(y, pred_lr)], marker="s", c="k", s=14, zorder=5, label="TF-IDF+LR")
ax.scatter([lat_q], [mf1(y, pred_q)], marker="^", c="k", s=16, zorder=5, label="INT8")
if lat_fp:
    ax.scatter([lat_fp], [mf1(y, pred_fp)], marker="o", c="k", s=14, zorder=5, label="fp32")
ax.set_xlabel("Expected latency (ms)", fontsize=7); ax.set_ylabel("Macro-F1", fontsize=7)
ax.tick_params(labelsize=6); ax.legend(fontsize=5, frameon=False); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig("cascade_curve.png", dpi=600)
print("\nSaved cascade_table.csv and cascade_curve.png")
