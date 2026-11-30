# edge-social-cascade

Code and raw outputs for the Letter *Confidence-Gated Two-Stage Inference for Embedded Social Media Text Classification* (Electronics Letters special issue on embedded deep learning for real-time social media sensing).

A TF-IDF + logistic-regression model answers confident posts; low-confidence posts are escalated to a dynamically INT8-quantised DistilBERT. Task: TweetEval sentiment (`cardiffnlp/tweet_eval`, 45,615 train / 12,284 test).

## Files
| File | Purpose |
|---|---|
| `edge_social_bench.py` | Trains TF-IDF+LR and DistilBERT, quantises to INT8, measures macro-F1, size and batch-1 latency, saves test-set probabilities |
| `analyze_cascade.py` | Offline cascade analysis: confidence gates, random-routing baseline, paired bootstrap CIs, figure and table |
| `latency_bench.py` | Controlled batch-1 latency benchmark (fp32 vs INT8, interleaved, 1/2/4 threads) |
| `results_s{42,7,123}.json` | Per-seed outputs of `edge_social_bench.py` |
| `probs_sentiment_s{42,7,123}.npz` | Per-seed test-set probabilities used by `analyze_cascade.py` |
| `latency_results.json` | Output of `latency_bench.py` |
| `cascade_table_s{42,7,123}.csv` | Per-seed output of `analyze_cascade.py` (macro-F1, macro-recall, expected latency for each gate and coverage) |

## Reproduce
```
pip install -r requirements.txt
python edge_social_bench.py --task sentiment --threads 4 --epochs 2 --max_len 64 --seed 42
python analyze_cascade.py --npz probs_sentiment_s42.npz --res results_s42.json --seed 42
python latency_bench.py --threads 1,2,4 --n 500 --reps 5
```
Repeat with `--seed 7` and `--seed 123`. Check `python edge_social_bench.py -h` for the exact options.

Reported platform: Windows desktop, Python 3.14, CPU build of PyTorch. Absolute latencies depend on the machine; the INT8/fp32 ratios and the cascade trade-off are the transferable results.

## Limitations
One task and one dataset; desktop x86 only (no embedded board, no energy measurement); cascade latency is an expected value computed from component latencies, not an end-to-end measurement.

## Contact
Umut Saray, Sivas Cumhuriyet University — ORCID 0000-0003-3339-6876
