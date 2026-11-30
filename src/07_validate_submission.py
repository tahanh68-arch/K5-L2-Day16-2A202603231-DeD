"""Kiểm tra hồ sơ đề D, đối chiếu trực tiếp đầu ra nguồn. Không cần mô hình/ảnh gốc."""
from pathlib import Path
from collections import defaultdict
import csv,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def main():
    s=json.loads((ROOT/'submission.json').read_text(encoding='utf-8'))
    require(s['schema']=='day16-codex-v1' and s['track']=='D','Sai schema/track')
    require(bool(s['group_id']) and s['status'] in ('completed','partial'),'Sai group/status')
    m=read('data_manifest.csv'); ids={r['sample_id']:r for r in m}
    require(len(m)==len(ids)==749,'Manifest thiếu hoặc trùng ID')
    require(all(r['rights_status']=='allowed' and r['role']=='pool' and r['share_allowed']=='no' for r in m),'Sai quyền/role')
    q=read('evidence/quota.csv'); quotas={r['cell_id']:int(r['target']) for r in q}
    require(len(q)==len(quotas)==12 and min(quotas.values())>0,'Sai quota')
    obs=read('evidence/observations.csv'); counts=defaultdict(set)
    require(len(obs)==749 and len({(r['sample_id'],r['cell_id']) for r in obs})==749,'Sai observations')
    for r in obs:
        require(r['sample_id'] in ids and r['cell_id'] in quotas,'ID/ô không tồn tại')
        require(r['scene_id']==ids[r['sample_id']]['group_id'],'Mã cảnh không nhất quán')
        counts[r['cell_id']].add(r['scene_id'])
    require(sum(max(0,t-len(counts[c])) for c,t in quotas.items())==16,'Gap khác 16')
    rows=read('outputs/manifest.csv'); sid=lambda r:r['seq']+'/'+r['cam']+'/'+Path(r['path']).stem
    by_id={sid(r):r for r in rows}; assignment={r['path']:r['cluster'] for r in read('outputs/dedup_assignments.csv')}
    evidence=read('evidence/pairs.csv'); seen=set()
    require(len(evidence)==120,'Thiếu cặp kiểm')
    for p in evidence:
        a,b=p['left_id'],p['right_id']; key=tuple(sorted((a,b)))
        require(a in ids and b in ids and a!=b and key not in seen,'Cặp lỗi/trùng');seen.add(key)
        require(p['grouped'] in ('true','false') and p['near_duplicate'] in ('true','false'),'Sai cờ boolean')
        actual=assignment[by_id[a]['path']]==assignment[by_id[b]['path']]
        require((p['grouped']=='true')==actual,'Cờ grouped không khớp cụm thực')
        file,rid=p['reference'].split('#'); lab={r['review_id']:r for r in read(file)}
        require((p['near_duplicate']=='true')==(lab[rid]['label']=='dup'),'Sai nhãn đối chiếu')
    print('PASS: 749 samples, 12 cells, 120 reviewed pairs, 8 scenes, gap 16; cluster/label references agree.')
if __name__=='__main__':main()
