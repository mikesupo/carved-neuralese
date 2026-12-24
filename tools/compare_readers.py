"""Score three simple readers on the CN-003 carvings, the shuffled control and the input words.

Usage:
  python3 tools/compare_readers.py --sealed <folder> --weights <model.safetensors>

<folder> must hold answer-key.json and sealed-corpus.json. Both are withheld from this
repository for now; see cn003/SEALED.md. The script checks their published fingerprints.
Needs numpy and scikit-learn. These comparisons were run after the planned CN-003 test
and are exploratory.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CN = Path(__file__).resolve().parent.parent / "cn003"


def load_packet(name):
    return json.loads((CN / name).read_text(encoding="utf-8"))


def vectors(items, key):
    return np.array([
        np.frombuffer(bytes.fromhex("".join(key[c] for c in r["inscription"].split())), dtype="<f4")
        for r in items], dtype=float)


def embeddings(path):
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    t = json.loads(raw[8:8 + n])["gpt_neox.embed_in.weight"]
    a, b = t["data_offsets"]
    return np.frombuffer(raw[8 + n + a:8 + n + b], dtype="<f2").reshape(t["shape"]).astype(float)


def score(train, y_train, test, y_test):
    centers = np.array([train[y_train == k].mean(0) for k in range(4)])
    centroid = ((test[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(train, y_train).predict(test)
    mean, sd = train.mean(0), train.std(0) + 1e-12
    d = ((((test - mean) / sd)[:, None] - ((train - mean) / sd)[None]) ** 2).sum(-1)
    nearest = y_train[d.argmin(1)]
    return [int((p == y_test).sum()) for p in (centroid, logistic, nearest)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sealed", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    a = ap.parse_args()
    frozen = json.loads((CN / "frozen-inputs.json").read_text())
    for name, field in (("answer-key.json", "answer_key"), ("sealed-corpus.json", "corpus")):
        if not (a.sealed / name).exists():
            ap.error(f"{name} not found in {a.sealed}. It is withheld for now; see cn003/SEALED.md")
        if hashlib.sha256((a.sealed / name).read_bytes()).hexdigest() != frozen[field]:
            ap.error(f"{name} does not match its published fingerprint")
    answers = json.loads((a.sealed / "answer-key.json").read_text())
    ids = {r["id"]: r["ids"] for r in json.loads((a.sealed / "sealed-corpus.json").read_text(encoding="utf-8"))}
    real, shuffled = load_packet("reader-matched.json"), load_packet("reader-shuffle.json")
    labels, key = real["allowed_labels"], real["key"]
    train_ids = [r["id"] for r in real["reference"]]
    test_ids = [r["id"] for r in real["items"]]
    y_train = np.array([labels.index(r["label"]) for r in real["reference"]])
    y_test = np.array([labels.index(v) if isinstance(v, str) else v for v in (answers[i] for i in test_ids)])
    emb = embeddings(a.weights)
    vocab = {t: j for j, t in enumerate(sorted({t for s in ids.values() for t in s}))}

    def bag(names):
        m = np.zeros((len(names), len(vocab)))
        for i, n in enumerate(names):
            for t in ids[n]:
                m[i, vocab[t]] += 1
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    train = vectors(real["reference"], key)
    rows = {
        "carved activation": (train, vectors(real["items"], key)),
        "shuffled activation": (train, vectors(shuffled["items"], key)),
        "final token embedding": tuple(np.array([emb[ids[n][-1]] for n in s]) for s in (train_ids, test_ids)),
        "bag of input tokens": (bag(train_ids), bag(test_ids)),
        "average input embedding": tuple(np.array([emb[ids[n]].mean(0) for n in s]) for s in (train_ids, test_ids)),
    }
    print(f"{'input (correct of 80)':26}{'centroid':>10}{'logistic':>10}{'nearest':>10}")
    for name, (x, t) in rows.items():
        print(f"{name:26}" + "".join(f"{v:>10}" for v in score(x, y_train, t, y_test)))


if __name__ == "__main__":
    main()
