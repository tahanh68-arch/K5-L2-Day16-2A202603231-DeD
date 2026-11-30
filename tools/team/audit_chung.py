from pathlib import Path
import csv,json,collections
ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)

dev=read('outputs/review/review_sample.csv'); test=read('outputs/review_test/test_sample.csv')
require(not ({r['pair_id'] for r in dev}&{r['pair_id'] for r in test}),'Duplicate dev/test pair')
imgs=lambda items:{r[k] for r in items for k in ('a','b')}
print('Known split limitation: shared images =',len(imgs(dev)&imgs(test)),'; shared drives =',len({r['seq'] for r in dev}&{r['seq'] for r in test}))
lab={r['review_id']:r for r in read('outputs/review_test/manual_labels_test.csv')}
ops=json.loads((ROOT/'outputs/summary.json').read_text(encoding='utf-8'))['operating_points']
reported={r['method']:r for r in read('outputs/holdout_eval.csv')}
for name,key,ge in [('pHash Hamming','phash_d',False),('dHash Hamming','dhash_d',False),('Embedding YOLO cos','emb_cos',True)]:
    th=float(ops[name]['threshold']);tp=fp=fn=0
    for r in test:
        pred=float(r[key])>=th if ge else float(r[key])<=th;y=lab[r['review_id']]['label']=='dup'
        tp+=pred and y;fp+=pred and not y;fn+=not pred and y
    require((tp,fp,fn)==tuple(int(reported[name][k]) for k in ('tp','fp','fn')),name+' confusion mismatch')
print('PASS evaluation: no repeated pair; pHash/dHash/YOLO confusion counts reproduced. ResNet requires regenerated embeddings.')
