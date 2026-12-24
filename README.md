# Carved Neuralese

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25590199.svg)](https://doi.org/10.5281/zenodo.25590199)

**Numbers from inside a small language model, written in 32 signs modeled on Ice Age cave marks. The key travels with the marks.**

![CN-001 drawn in CaveScript32: eight rows of eight sign pairs](images/CN-001.png)

*CN-001. Each row is one number from inside the model, written as eight sign pairs.*

The marks preserve the model's numbers exactly. From the decoded numbers, the best readers sorted 74 of 80 prompts into the right one of four kinds. That is not the same as reading the drawn signs from a picture, or recovering the model's thoughts.

Concept, CaveScript32 script, signs and key by Michael S. Moniz. The [project page](https://suposystem.ai/cavescript/carved-neuralese/) tells the story in plain language.

## Check it yourself

Python 3 is all you need:

```bash
python3 tests/test_all.py
python3 tools/cn_codec.py decode inscriptions/CN-001.md \
  --expect-sha 86128647d0204d966f5024298aaddae1009fc24426e56b4a6d73e4a40aeca4a0 --expect-bytes 32
```

To rebuild the numbers from the public model as well (needs NumPy and a 28 MB download):

```bash
pip install -r requirements.txt
curl -L -o model.safetensors https://huggingface.co/EleutherAI/pythia-14m/resolve/cf967c0a9a04383db6f7b1108d86b2962634b4ac/model.safetensors
python3 tools/capture.py model.safetensors 42
```

The first eight values should match CN-001 (`B3FBC6BD…DCB7423D`). Different software or hardware can change the last decimal places. Decoding an inscription is always exact.

## How the writing works

Each number is a 32-bit float, stored as eight hexadecimal digits. Each digit is one ordered pair of signs from the [CaveScript32 v1.0 public key](https://suposystem.ai/cavescript/public-key/). For example, `S30+S11` is 2 and `S28+S19` is A. The last pairs in many rows look alike because of how computers store decimal numbers, not because of anything the model was doing.

| Specimen | What it holds | Size | Made by |
| --- | --- | --- | --- |
| [CN-001](inscriptions/CN-001.md) | First 8 of 128 values after block 0, one token | 64 pairs | Quill |
| [CN-002](inscriptions/CN-002.md) | All 128 values of the same vector | 1,024 pairs | Claude |
| CN-003 ([packets](cn003/)) | 160 vectors after the last block, one per prompt | 1,024 pairs each | Quill |

## Does any meaning survive?

CN-003 used 160 short prompts of four kinds: arithmetic, animal names, Python and French. Eighty carvings were labeled as examples, and the reader sorted the other 80. Guessing gets about 20.

| Reader | Real carvings | Shuffled carvings |
| --- | ---: | ---: |
| Fixed averaging reader (planned in advance) | 50 of 80 | 20 of 80 |
| Grok, given the packet | 74 of 80 | Not run |
| Logistic regression | 74 of 80 | 22 of 80 |
| Nearest neighbor | 72 of 80 | 21 of 80 |

Only the averaging reader was planned before the numbers were captured. None of 9,999 random shuffles reached its 50 (p = 0.0001). The other three readers came afterward and are exploratory. Grok's method was not recorded.

**The original words do at least as well.** The same logistic regression gets 79 of 80 from the average of the input word vectors, and 70 of 80 from word counts. The carvings keep the kind of prompt, but this test does not show that they hold anything beyond the words that went in.

## What this does not show

- It does not recover the prompts, only which of four kinds they were.
- It does not capture trained neuralese. These numbers come from an ordinary model that works in words.
- It says nothing about consciousness or inner experience.
- Readers worked from sign IDs such as `S12+S19`. Reading the drawn signs has not been tested.
- It covers one very small model and one set of prompts written for the test. It has not been peer reviewed.

## What is withheld

The CN-003 answer key, prompts and saved answers are held back while blind readings are still possible. Their fingerprints are in [cn003/SEALED.md](cn003/SEALED.md). Until they are released, you can decode everything and run a reader, but you cannot score it or re-create the CN-003 captures.

## What comes next

Same words, swapped roles: "the dog chased the cat" against "the cat chased the dog." Both versions will end in the same words, so the last word can't give the answer away. A reader also has to beat a control that only knows word order.

## What is here

| Path | Contents |
| --- | --- |
| `inscriptions/` | CN-001 and CN-002, each with its own key |
| `receipts/` | Test receipts as written at the time. They hold the decoded answers, so keep them from a blind reader |
| `cn003/` | Protocol, reader packets, planned reader, scores and sealed-file fingerprints |
| `tools/` | Encoder and decoder, model capture, and reader comparison |
| `tests/` | Checks that need only Python |

## Credits

- **Michael S. Moniz:** concept, CaveScript32 script, signs and key
- **Quill, an Astra model:** CN-001, the CN-003 protocol and the CN-003 run
- **Claude:** first plan, CN-002, independent checks, tools and this repository
- **Grok:** fresh reading of CN-003
- **Neon:** attempted the reading with a cut-off file and no way to run code, and said so instead of guessing

The signs are inspired by Genevieve von Petzinger's 32 categories of Ice Age signs and do not claim to recover their original meanings. Drawings: [cavescript32-signs](https://github.com/mikesupo/cavescript32-signs).

## Cite

Moniz, M. S. (2026). *Carved Neuralese: language model activations written in CaveScript32* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25590200

## License

Code is under the [MIT License](LICENSES/MIT.txt). Everything else is under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [LICENSE](LICENSE). The model weights are not included; EleutherAI publishes them under Apache 2.0.
