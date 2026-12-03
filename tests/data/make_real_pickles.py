"""Regenerate the real-world pickle fixtures used by ``test_real_pickles``.

This script is documentation and convenience only: CI never runs it. The
fixtures under ``tests/data/real_pickles`` are committed so the suite stays
offline and dependency-free.

Run it from a Linux/macOS environment with the scientific stack installed:

    python tests/data/make_real_pickles.py

It writes small (< 20 KB) files produced by sklearn, pandas, numpy, scipy and
joblib, plus one protocol-2 stdlib pickle that exercises Python 2 aliases.
"""

from __future__ import annotations

import pickle
from pathlib import Path

OUT = Path(__file__).resolve().parent / "real_pickles"


def main() -> None:
    import joblib
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    lr = LogisticRegression(max_iter=200).fit(X, y)
    rf = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X, y)
    pipe = Pipeline(
        [("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=200))]
    ).fit(X, y)

    texts = ["red apple", "green apple", "blue sky", "grey sky", "red sky"]
    tfidf = TfidfVectorizer().fit(texts)

    frame = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
    series = pd.Series([1, 2, 3], name="s")
    index = pd.Index(["x", "y", "z"])
    sparse = sp.csr_matrix(np.eye(3))

    objects = {
        "sk_lr.pkl": lr,
        "sk_pipe.pkl": pipe,
        "sk_rf.pkl": rf,
        "sk_tfidf.pkl": tfidf,
        "pd_df.pkl": frame,
        "pd_series.pkl": series,
        "pd_idx.pkl": index,
        "sp_csr.pkl": sparse,
        "np_arr.pkl": np.arange(6).reshape(2, 3),
        "np_dict.pkl": {"w": np.arange(4), "b": np.array([0.5])},
        "stdlib.pkl": {"values": range(3), "mapping": {"a": 1}},
    }

    for name, value in objects.items():
        with open(OUT / name, "wb") as handle:
            pickle.dump(value, handle, protocol=2 if name == "stdlib.pkl" else 4)

    joblib.dump(lr, OUT / "sk_lr.joblib")
    joblib.dump(rf, OUT / "sk_rf.joblib")
    joblib.dump(pipe, OUT / "sk_pipe.joblib")

    for path in sorted(OUT.iterdir()):
        print("%-16s %6d bytes" % (path.name, path.stat().st_size))


if __name__ == "__main__":
    main()
