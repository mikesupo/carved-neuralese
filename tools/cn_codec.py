"""Carved Neuralese codec: bytes <-> CaveScript32 v1.0 paired-character cells.

Uses the hex-digit excerpt of the CaveScript32 v1.0 Public Key
(https://suposystem.ai/cavescript/public-key/), as carried in CN-001.

  python3 -I cn_codec.py encode <file.bin>          -> prints cells, 8 per line
  python3 -I cn_codec.py decode <inscription.txt>   -> prints hex + SHA-256
  python3 -I cn_codec.py decode <inscription.txt> --expect-sha <hex> --expect-bytes <n>
"""
import hashlib
import re
import sys

KEY = {
    "0": "S27+S23", "1": "S19+S07", "2": "S30+S11", "3": "S16+S30",
    "4": "S06+S03", "5": "S22+S31", "6": "S07+S00", "7": "S11+S22",
    "8": "S03+S02", "9": "S02+S20", "A": "S28+S19", "B": "S12+S19",
    "C": "S17+S07", "D": "S16+S13", "E": "S00+S27", "F": "S08+S23",
}
REV = {v: k for k, v in KEY.items()}
assert len(REV) == 16
CELL = re.compile(r"S\d\d\+S\d\d")


def encode(data: bytes, per_line: int = 8) -> str:
    cells = [KEY[c] for c in data.hex().upper()]
    return "\n".join(" ".join(cells[i:i + per_line]) for i in range(0, len(cells), per_line))


def decode(text: str) -> bytes:
    cells = CELL.findall(text)
    bad = [c for c in cells if c not in REV]
    if bad:
        raise ValueError(f"unknown cells: {bad[:5]}")
    if len(cells) % 2:
        raise ValueError(f"odd cell count {len(cells)}: a cell is missing or extra")
    return bytes.fromhex("".join(REV[c] for c in cells))


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "encode":
        print(encode(open(path, "rb").read()))
    else:
        text = open(path, encoding="utf-8").read()
        # read only the fenced block under "## Inscription" if present
        m = re.search(r"## Inscription\s*```text\n(.*?)```", text, re.S)
        data = decode(m.group(1) if m else text)
        digest = hashlib.sha256(data).hexdigest()
        print("bytes:", len(data))
        print("hex:", data.hex().upper())
        print("sha256:", digest)
        args = sys.argv[3:]
        if "--expect-sha" in args:
            ok = digest == args[args.index("--expect-sha") + 1].lower()
            print("checksum:", "match" if ok else "MISMATCH")
        if "--expect-bytes" in args:
            n = int(args[args.index("--expect-bytes") + 1])
            print("length:", "match" if len(data) == n else f"MISMATCH ({len(data)} vs {n})")
