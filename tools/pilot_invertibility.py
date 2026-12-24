"""Pilot: does a block-0 activation pin down its input token, given the model?

Computes the block-0 output for every vocabulary token with the same math as capture.py,
then asks how uniquely the full 128-value vector, and CN-001's 8-value fragment,
identify the token. This is a ceiling on what the record carries for a reader who
holds the weights, not a test of a reader without them.

Run capture.py first (it writes activation_tok42.f32), then:
  python3 -I pilot_invertibility.py <model.safetensors>
"""
import json
import struct
import sys
from math import sqrt

import numpy as np
from scipy.special import erf

raw = open(sys.argv[1], "rb").read()
hlen = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8:8 + hlen])
base = 8 + hlen


def T(name):
    t = header[name]
    s, e = t["data_offsets"]
    return np.frombuffer(raw[base + s:base + e], dtype="<f2").reshape(t["shape"]).astype(np.float32)


p = "gpt_neox.layers.0."
X = T("gpt_neox.embed_in.weight")  # (V, 128)
V, H = X.shape
eps = np.float32(1e-5)


def ln(v, w, b):
    mu = v.mean(axis=1, keepdims=True, dtype=np.float32)
    var = ((v - mu) ** 2).mean(axis=1, keepdims=True, dtype=np.float32)
    return ((v - mu) / np.sqrt(var + eps)).astype(np.float32) * w + b


a = ln(X, T(p + "input_layernorm.weight"), T(p + "input_layernorm.bias"))
qkv = a @ T(p + "attention.query_key_value.weight").T + T(p + "attention.query_key_value.bias")
v = qkv.reshape(V, 4, 96)[:, :, 64:].reshape(V, H)
attn = v @ T(p + "attention.dense.weight").T + T(p + "attention.dense.bias")
m = ln(X, T(p + "post_attention_layernorm.weight"), T(p + "post_attention_layernorm.bias"))
h = m @ T(p + "mlp.dense_h_to_4h.weight").T + T(p + "mlp.dense_h_to_4h.bias")
h = (0.5 * h.astype(np.float64) * (1 + erf(h.astype(np.float64) / sqrt(2)))).astype(np.float32)
mlp = h @ T(p + "mlp.dense_4h_to_h.weight").T + T(p + "mlp.dense_4h_to_h.bias")
A = (X + attn + mlp).astype(np.float32)

tok = 42
# Batched path may differ from the single-vector path at rounding boundaries; report it.
ref = np.fromfile("activation_tok42.f32", dtype="<f4")
print("batched vs single-vector capture, max abs diff:", float(np.abs(A[tok] - ref).max()))

full_unique = len({r.tobytes() for r in A})
print(f"vocab rows: {V}; distinct full activations: {full_unique}")


def nn_report(F, label):
    q = F[tok]
    d = np.sqrt(((F - q) ** 2).sum(axis=1))
    order = np.argsort(d)
    exact = int((d == 0).sum())
    second = float(d[order[1]]) if exact == 1 else 0.0
    print(f"{label}: rows at distance 0 from token {tok}: {exact}; nearest other row at {second:.4g}")
    # Fraction of all tokens whose own nearest neighbour (excluding self) is farther than 1e-3
    return d


nn_report(A, "full 128 values")
nn_report(A[:, :8], "CN-001 fragment (8 values)")

# How many tokens does each representation identify uniquely (no other row within 1e-4)?
for k, label in [(H, "full 128"), (8, "first 8")]:
    F = A[:, :k]
    hit = 0
    rng = np.random.default_rng(0)
    sample = rng.choice(V, 2000, replace=False)
    for i in sample:
        d = np.sqrt(((F - F[i]) ** 2).sum(axis=1))
        d[i] = np.inf
        hit += d.min() > 1e-4
    print(f"{label}: {hit}/2000 sampled tokens uniquely identified (no other row within 1e-4)")
