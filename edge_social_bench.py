"""
Edge-oriented benchmark for social-media text classification.
A) TF-IDF + LR  B) DistilBERT fp32  C) DistilBERT dynamic INT8  D) Cascade A->C
"""
import argparse, io, json, os, time, random
import numpy as np
import psutil, joblib, torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="sentiment")
ap.add_argument("--model", default="distilbert-base-uncased")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--max_len", type=int, default=64)
ap.add_argument("--train_subset", type=int, default=0)
ap.add_argument("--lat_samples", type=int, default=500)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results.json")
args = ap.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
proc = psutil.Process(os.getpid())
ds = load_dataset("cardiffnlp/tweet_eval", args.task)
tr, te = ds["train"], ds["test"]
if args.train_subset:
    tr = tr.shuffle(seed=args.seed).select(range(args.train_subset))
Xtr, ytr = list(tr["text"]), np.array(tr["label"])
Xte, yte = list(te["text"]), np.array(te["label"])
n_cls = len(set(ytr.tolist()))
res = {"task": args.task, "threads": args.threads, "n_train": len(Xtr), "n_test": len(Xte)}

def pct(a, q): return float(np.percentile(a, q))
def mb_state(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell() / 1e6

# A) TF-IDF + LR
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, C=4.0)
clf.fit(vec.fit_transform(Xtr), ytr)
p_lr = clf.predict_proba(vec.transform(Xte))
pred_lr = p_lr.argmax(1)
joblib.dump((vec, clf), "tfidf_lr.joblib")
lat = []
for t in Xte[:args.lat_samples]:
    s = time.perf_counter(); clf.predict_proba(vec.transform([t])); lat.append((time.perf_counter() - s) * 1e3)
res["tfidf_lr"] = {"macro_f1": f1_score(yte, pred_lr, average="macro"),
                   "size_mb": os.path.getsize("tfidf_lr.joblib") / 1e6,
                   "lat_p50_ms": pct(lat, 50), "lat_p95_ms": pct(lat, 95)}
lat_lr_mean = float(np.mean(lat))

# B) DistilBERT fp32
torch.set_num_threads(args.threads)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=n_cls)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
bs = 32
steps = args.epochs * ((len(Xtr) + bs - 1) // bs)
sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps)
for ep in range(args.epochs):
    idx = np.random.permutation(len(Xtr))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        enc = tok([Xtr[j] for j in b], padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(dev)
        out = model(**enc, labels=torch.tensor(ytr[b]).to(dev))
        out.loss.backward(); opt.step(); sched.step(); opt.zero_grad()
    print(f"epoch {ep+1}/{args.epochs} done", flush=True)
model.to("cpu").eval()

@torch.no_grad()
def probs_batch(m, texts, bsz=64):
    outs = []
    for i in range(0, len(texts), bsz):
        enc = tok(texts[i:i + bsz], padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
        outs.append(torch.softmax(m(**enc).logits, -1).numpy())
    return np.concatenate(outs)

@torch.no_grad()
def latency_b1(m, texts):
    for t in texts[:20]:
        m(**tok([t], truncation=True, max_length=args.max_len, return_tensors="pt"))
    lat = []
    for t in texts[:args.lat_samples]:
        s = time.perf_counter()
        m(**tok([t], truncation=True, max_length=args.max_len, return_tensors="pt"))
        lat.append((time.perf_counter() - s) * 1e3)
    return lat

p_fp = probs_batch(model, Xte)
lat = latency_b1(model, Xte)
res["distilbert_fp32"] = {"macro_f1": f1_score(yte, p_fp.argmax(1), average="macro"),
                          "size_mb": mb_state(model), "lat_p50_ms": pct(lat, 50), "lat_p95_ms": pct(lat, 95),
                          "rss_mb": proc.memory_info().rss / 1e6}

# C) DistilBERT dynamic INT8
qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8).eval()
p_q = probs_batch(qmodel, Xte)
lat_q = latency_b1(qmodel, Xte)
res["distilbert_int8"] = {"macro_f1": f1_score(yte, p_q.argmax(1), average="macro"),
                          "size_mb": mb_state(qmodel), "lat_p50_ms": pct(lat_q, 50), "lat_p95_ms": pct(lat_q, 95),
                          "rss_mb": proc.memory_info().rss / 1e6}
lat_q_mean = float(np.mean(lat_q))

# D) Cascade
casc = []
conf = p_lr.max(1)
for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    keep = conf >= tau
    pred = np.where(keep, pred_lr, p_q.argmax(1))
    cov = float(keep.mean())
    casc.append({"tau": tau, "coverage_lr": cov, "macro_f1": f1_score(yte, pred, average="macro"),
                 "exp_latency_ms": lat_lr_mean + (1 - cov) * lat_q_mean, "bytes_to_cloud_frac": 1 - cov})
res["cascade"] = casc

res["lat_mean_ms"] = {"lr": lat_lr_mean, "int8": lat_q_mean}
np.savez(f"probs_{args.task}_s{args.seed}.npz", y=yte, p_lr=p_lr, p_fp=p_fp, p_q=p_q)
json.dump(res, open(args.out, "w"), indent=2)
print(json.dumps(res, indent=2))

