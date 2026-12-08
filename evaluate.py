"""Leave-one-out evaluation of Job Match on every labelled posting (no UI).

Run: python evaluate.py
"""

import numpy as np
import pandas as pd

import matcher

K = 15

model = matcher.load_model()
df, emb = matcher.load_jobs(model)
fam = df["family"].to_numpy()

idx = np.where(fam != "Other")[0]
preds, top1 = matcher.leave_one_out(emb, fam, idx, K)
truth = fam[idx]

baseline = pd.Series(truth).value_counts(normalize=True).iloc[0]
print(f"Postings evaluated: {len(idx)}")
print(f"Accuracy (k={K} vote):          {np.mean(np.array(preds) == truth):.3f}")
print(f"Accuracy (nearest posting only): {np.mean(np.array(top1) == truth):.3f}")
print(f"Baseline (always the commonest): {baseline:.3f}\n")

result = pd.DataFrame({"true": truth, "ok": np.array(preds) == truth})
print(result.groupby("true")["ok"].agg(accuracy="mean", postings="count").round(3))
