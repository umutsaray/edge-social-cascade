import argparse, json, time
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ap = argparse.ArgumentParser()
ap.add_argument("--threads", default="1,2,4")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--max_len", type=int, default=64)
ap.add_argument("--out", default="latency_results.json")
args = ap.parse_args()

texts = list(load_dataset("cardiffnlp/tweet_eval", "sentiment")["test"]["text"][:args.n])
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
fp = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3).eval()
q = torch.quantization.quantize_dynamic(fp, {torch.nn.Linear}, dtype=torch.qint8).eval()

@torch.inference_mode()
def run(m):
    for t in texts[:30]:
        m(**tok([t], truncation=True, max_length=args.max_len, return_tensors="pt"))
    lat = []
    for t in texts:
        s = time.perf_counter()
        m(**tok([t], truncation=True, max_length=args.max_len, return_tensors="pt"))
        lat.append((time.perf_counter() - s) * 1e3)
    a = np.array(lat)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}

out = {}
for th in [int(x) for x in args.threads.split(",")]:
    torch.set_num_threads(th)
    reps = []
    for r in range(args.reps):
        a, b = run(fp), run(q)
        reps.append({"fp32": a, "int8": b})
        print(f"threads={th} rep={r+1}: fp32 p50={a['p50']:.2f} ms, int8 p50={b['p50']:.2f} ms", flush=True)
    med = lambda k, s: float(np.median([x[k][s] for x in reps]))
    out[str(th)] = {"reps": reps,
                    "median_p50_fp32": med("fp32", "p50"), "median_p50_int8": med("int8", "p50"),
                    "median_mean_fp32": med("fp32", "mean"), "median_mean_int8": med("int8", "mean"),
                    "int8_over_fp32_p50": med("int8", "p50") / med("fp32", "p50")}
json.dump(out, open(args.out, "w"), indent=2)
print(json.dumps({k: {x: v[x] for x in v if x != "reps"} for k, v in out.items()}, indent=2))