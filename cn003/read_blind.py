"""Run the fixed reader on exactly one packet. Never opens an answer key."""
import json, struct, sys
from math import fsum
with open(sys.argv[1]) as f:
    pk=json.load(f)
labels=pk['allowed_labels']
mapping=pk['key']
def vector(item):
    sigs=item['inscription'].split()
    assert len(sigs)==1024
    return struct.unpack('<128f',bytes.fromhex(''.join(mapping[s] for s in sigs)))
centers={}
for y in labels:
    vectors=[vector(r) for r in pk['reference'] if r['label']==y]
    assert len(vectors)==20
    centers[y]=[fsum(col)/len(col) for col in zip(*vectors)]
pred={}
for r in pk['items']:
    if 'inscription' not in r:
        pred[r['id']]=labels[0]
    else:
        x=vector(r)
        pred[r['id']]=min(labels,key=lambda y:fsum((a-b)**2 for a,b in zip(x,centers[y])))
assert len(pred)==80
print(json.dumps(pred,indent=2))
