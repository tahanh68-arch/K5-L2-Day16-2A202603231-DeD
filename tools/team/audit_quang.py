from pathlib import Path
import csv,json,collections
ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)

m=read('outputs/manifest.csv'); a=read('outputs/dedup_assignments.csv'); by={r['path']:r for r in m}
require(len(a)==len(m) and {r['path'] for r in a}==set(by),'Assignment mismatch')
groups=collections.defaultdict(list)
for r in a:groups[r['cluster']].append(r)
for group in groups.values():
    reps=[r for r in group if r['is_rep']=='1'];require(len(reps)==1,'Representative count')
    rep=by[reps[0]['path']]
    for r in group:
        im=by[r['path']]
        require(int(r['cluster_size'])==len(group),'Cluster size mismatch')
        require(im['seq']==rep['seq'] and im['phash']==rep['phash'],'Cross-drive/hash merge')
require(len(groups)==447,'Expected 447 representative images')
gap=read('outputs/coverage_gap.csv')
require(sum(int(r['gap_scenes']) for r in gap)==16,'Gap mismatch')
print('PASS dedup: 447 valid clusters; same-drive representative pHash; gap 16.')
