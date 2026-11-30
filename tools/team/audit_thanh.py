from pathlib import Path
import csv,json,collections
ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)

m=read('outputs/manifest.csv'); meta=read('configs/kitti_drive_meta.csv')
require(len(m)==749 and len({r['path'] for r in m})==749,'Manifest count or duplicate path')
require(len({r['md5'] for r in m})==749,'Unexpected exact duplicates')
require({r['seq'] for r in m}=={r['drive'] for r in meta},'Drive metadata mismatch')
for drive in {r['seq'] for r in m}:
    frames=[int(r['frame_idx']) for r in m if r['seq']==drive]
    require(frames==sorted(set(frames)),'Frame order mismatch')
print('PASS data: 749 unique paths/MD5, 8 drives, ordered frames, metadata linked.')
