# Files withheld for now

These files are kept back so that new readers can still take the CN-003 test blind. Their SHA-256
fingerprints are published here, so anyone can confirm later that the released files are the same ones.
They will be released when the blind readings are finished.

| File | What it holds | SHA-256 |
| --- | --- | --- |
| `answer-key.json` | The 80 correct labels | `20b6da53f3eeece0e0a2ce62c691b1832c7f53e64cb6d4e69a84650c1b556b2a` |
| `sealed-corpus.json` | All 160 prompts, labels and token IDs | `57338c8f1aee51bfe43794c3e7acafa006044d61522d6b85ae824c05cef80c74` |
| `cn003.py` | Quill’s prompt builder and model code | `9dd5fc34c6676ed61dff3a7a21a138f72d9c0fbe069356a31db3d8ed6cb5f780` |
| `run.py` | Quill’s capture and scoring script, which needs the files above | `c8fde3491a3c49f6a6c6366928b0801a2fe6dbcd27a7c5903a281b12a94f05b5` |
| `predictions.json` | Planned reader’s decisions beside the correct labels | `ea7284fc89828d23de131670dc79098158912223929bba68cfccfb2699ab5025` |
| `blind-predictions-matched.json` | Planned reader’s decisions, real carvings | `b309ac100cb12b2c730d2396a3e611548d9204fd3064d8fcf36ed6319701354e` |
| `blind-predictions-shuffle.json` | Planned reader’s decisions, shuffled carvings | `5757f48b031369450f555ef7c6a9d6c311cfd33c01d6f6960609968767c7d561` |
| `blind-predictions-gloss.json` | Planned reader’s decisions, no carvings | `b75f001b80e1c350e81531ecc2e88c881ecc62ed34be6a43615575e3f109ec3f` |
| `grok-answers.json` | Grok’s 80 answers | `e19c863b3a2d952aa759ccedaf97fca0cd7d0c74dce55135d1e20cbf982e0fba` |

Grok’s answers are included because its reported misses would let someone work out most of the key.

**To take the test:** give a fresh reader one packet only (`reader-matched.json`, `reader-shuffle.json`
or `reader-gloss.json`), and nothing else from this repository. Each packet should go to a separate
session. The reader returns one label for each of the 80 items.
