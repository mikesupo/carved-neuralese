"""Standard-library checks. Run from anywhere: python3 tests/test_all.py"""
import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cn_codec import KEY, decode, encode  # noqa: E402

SHA = {"CN-001": "86128647d0204d966f5024298aaddae1009fc24426e56b4a6d73e4a40aeca4a0",
       "CN-002": "657d991d97ae6f35a445f69f577cb6e793f5c8a2ae860373c904f2d899b52c9e"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cells(name):
    text = (ROOT / "inscriptions" / f"{name}.md").read_text(encoding="utf-8")
    return re.search(r"## Inscription\s*```text\n(.*?)```", text, re.S).group(1)


class Carvings(unittest.TestCase):
    def test_inscriptions_decode_to_their_fingerprints(self):
        for name, size in (("CN-001", 32), ("CN-002", 512)):
            data = decode(cells(name))
            self.assertEqual((len(data), sha(data)), (size, SHA[name]))
            self.assertEqual(encode(data).split(), cells(name).split())

    def test_cn001_is_the_start_of_cn002(self):
        self.assertEqual(decode(cells("CN-002"))[:32], decode(cells("CN-001")))

    def test_changed_or_missing_cells_are_caught(self):
        c = cells("CN-001").split()
        swapped = [KEY["0"] if c[0] != KEY["0"] else KEY["1"]] + c[1:]
        self.assertNotEqual(sha(decode(" ".join(swapped))), SHA["CN-001"])
        with self.assertRaises(ValueError):
            decode(" ".join(c[:-1]))

    def test_protocol_matches_its_frozen_fingerprint(self):
        frozen = json.loads((ROOT / "cn003/frozen-inputs.json").read_text())
        self.assertEqual(sha((ROOT / "cn003/protocol.md").read_bytes()), frozen["protocol"])

    def test_reader_packets(self):
        for arm in ("matched", "shuffle", "gloss"):
            p = json.loads((ROOT / f"cn003/reader-{arm}.json").read_text(encoding="utf-8"))
            self.assertEqual(p["key"], {v: k for k, v in KEY.items()})
            self.assertEqual((len(p["reference"]), len(p["items"])), (80, 80))
            for r in p["reference"]:
                self.assertEqual(len(decode(r["inscription"])), 512)
            for r in p["items"]:
                self.assertEqual(set(r), {"id"} if arm == "gloss" else {"id", "inscription"})

    def test_blind_reader_runs(self):
        out = subprocess.run([sys.executable, str(ROOT / "cn003/read_blind.py"), str(ROOT / "cn003/reader-matched.json")],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(len(json.loads(out)), 80)


if __name__ == "__main__":
    unittest.main()
