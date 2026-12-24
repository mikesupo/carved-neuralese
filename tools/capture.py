"""Independent capture of Pythia-14m block-0 output, for checking Carved Neuralese CN-001.

Usage: python3 -I capture.py <model.safetensors> [token_id]
Writes the 128-value float32 activation and prints the first 8 values as hex.
"""
import hashlib
import json
import struct
import sys
from math import erf, sqrt

import numpy as np

path = sys.argv[1]
token = int(sys.argv[2]) if len(sys.argv) > 2 else 42

raw = open(path, "rb").read()
hlen = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8:8 + hlen])
base = 8 + hlen


def sha(a, b):  # inclusive byte range
    return hashlib.sha256(raw[a:b + 1]).hexdigest()


def tensor(name):
    t = header[name]
    assert t["dtype"] == "F16", t
    s, e = t["data_offsets"]
    arr = np.frombuffer(raw[base + s:base + e], dtype="<f2").reshape(t["shape"])
    return arr.astype(np.float32)


# Byte-range checks against the CN-001 receipt (inclusive ranges)
checks = {
    "header": (0, 8495, "2c2160b81fa2e805680e51f9771ddb74babbfdad00bf57bf1c6a9511eda86db7"),
    "embed": (12897072, 12897327, "0dd033ad492bbfcd5e2cca0c1bf171a354b87a3f7c5b489891698c9a6a1e7c27"),
    "layer": (25764656, 26161199, "1a4e4deb3b753b0bd352776ecfce2f5dc4075ca2219611fae7cce2a21d2f2657"),
}
for k, (a, b, h) in checks.items():
    print(f"range {k}: {'match' if sha(a, b) == h else 'MISMATCH'}")

p = "gpt_neox.layers.0."
x = tensor("gpt_neox.embed_in.weight")[token]  # (128,)
H, NH = 128, 4
HD = H // NH
eps = np.float32(1e-5)


def ln(v, w, b):
    mu = v.mean(dtype=np.float32)
    var = ((v - mu) ** 2).mean(dtype=np.float32)
    return ((v - mu) / np.sqrt(var + eps)).astype(np.float32) * w + b


# Attention: with one position, softmax weight is 1, so each head returns its value vector.
a_in = ln(x, tensor(p + "input_layernorm.weight"), tensor(p + "input_layernorm.bias"))
qkv = tensor(p + "attention.query_key_value.weight") @ a_in + tensor(p + "attention.query_key_value.bias")
qkv = qkv.reshape(NH, 3 * HD)  # NeoX layout: per head [q | k | v]
v = qkv[:, 2 * HD:].reshape(H)
attn = tensor(p + "attention.dense.weight") @ v + tensor(p + "attention.dense.bias")

# MLP on its own layer norm (parallel residual)
m_in = ln(x, tensor(p + "post_attention_layernorm.weight"), tensor(p + "post_attention_layernorm.bias"))
h = tensor(p + "mlp.dense_h_to_4h.weight") @ m_in + tensor(p + "mlp.dense_h_to_4h.bias")
gelu = np.vectorize(lambda z: 0.5 * z * (1.0 + erf(z / sqrt(2.0))))
h = gelu(h.astype(np.float64)).astype(np.float32)
mlp = tensor(p + "mlp.dense_4h_to_h.weight") @ h + tensor(p + "mlp.dense_4h_to_h.bias")

out = (x + attn + mlp).astype("<f4")
out.tofile(f"activation_tok{token}.f32")
print("first 8 hex:", out[:8].tobytes().hex().upper())
print("first 8 values:", out[:8].tolist())
print("full sha256:", hashlib.sha256(out.tobytes()).hexdigest())
