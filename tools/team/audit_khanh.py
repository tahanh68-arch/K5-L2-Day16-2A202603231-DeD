from pathlib import Path
import csv,json,collections
ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)

m=read('outputs/manifest.csv'); p=read('outputs/pairs.csv')
require(len(p)==18786 and len({r['pair_id'] for r in p})==18786,'Pair count or ID collision')
for r in p:
    a,b=m[int(r['a'])],m[int(r['b'])]
    require(a['seq']==b['seq']==r['seq'] and a['cam']==b['cam']==r['cam'],'Cross-stream pair')
    require(int(b['frame_idx'])-int(a['frame_idx'])==int(r['gap']) and 1<=int(r['gap'])<=30,'Gap mismatch')
    ham=lambda key:(int(a[key],16)^int(b[key],16)).bit_count()
    require(ham('phash')==int(r['phash_d']) and ham('dhash')==int(r['dhash_d']),'Hash distance mismatch')
    require(-1.0001<=float(r['emb_cos'])<=1.0001,'Invalid cosine')
print('PASS features: 18,786 pair IDs, window, hash distances and cosine bounds.')
