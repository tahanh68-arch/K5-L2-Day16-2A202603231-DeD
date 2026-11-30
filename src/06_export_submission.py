"""Xuất hồ sơ đúng mẫu đề D từ kết quả có sẵn; chỉ dùng thư viện chuẩn."""
from pathlib import Path
from collections import Counter
import csv, json
ROOT = Path(__file__).resolve().parents[1]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def write(p, fields, rows):
    p = ROOT/p; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def sid(row): return row['seq']+'/'+row['cam']+'/'+Path(row['path']).stem
def main():
    rows=read('outputs/manifest.csv'); assignments={r['path']:r for r in read('outputs/dedup_assignments.csv')}
    manifest=[]
    fields='sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id'.split(',')
    for r in rows:
        manifest.append(dict(zip(fields,[sid(r),'KITTI raw','https://www.cvlibs.net/datasets/kitti/raw_data.php','synced_rectified',sid(r),'2026-11-30','README.md#3-dữ-liệu-và-quyền-sử-dụng','allowed','noncommercial_class_lab_per_existing_team_declaration','2026-11-30','Codex-assisted metadata review; team declaration in README section 3','no','synced_rectified image_02; original pixels not redistributed','md5:'+r['md5'],'pool',r['seq']])))
    write('data_manifest.csv',fields,manifest)
    quotas=read('configs/quota.csv')
    write('evidence/quota.csv',['cell_id','target'],[dict(cell_id=q['weather']+'__'+q['time'],target=q['target_scenes']) for q in quotas])
    write('evidence/observations.csv',['sample_id','cell_id','scene_id'],[dict(sample_id=sid(r),cell_id=r['weather']+'__'+r['period'],scene_id=r['seq']) for r in rows])
    pairs=[]; origins=[]
    for folder,sample,label in [('review','review_sample.csv','manual_labels.csv'),('review_test','test_sample.csv','manual_labels_test.csv')]:
        labs={r['review_id']:r for r in read('outputs/'+folder+'/'+label)}
        for p in read('outputs/'+folder+'/'+sample):
            a,b=rows[int(p['a'])],rows[int(p['b'])]; lab=labs[p['review_id']]
            grouped=assignments[a['path']]['cluster']==assignments[b['path']]['cluster']
            pairs.append(dict(left_id=sid(a),right_id=sid(b),grouped=str(grouped).lower(),near_duplicate=str(lab['label']=='dup').lower(),reference=f"outputs/{folder}/{label}#{p['review_id']}"))
            origins.append(dict(review_id=p['review_id'],pair_id=p['pair_id'],split='dev' if folder=='review' else 'test',left_id=sid(a),right_id=sid(b),label=lab['label'],borderline=lab['borderline'],grouped=str(grouped).lower()))
    write('evidence/pairs.csv',['left_id','right_id','grouped','near_duplicate','reference'],pairs)
    write('evidence/pair_provenance.csv',list(origins[0]),origins)
    dev=[r for r in origins if r['split']=='dev']; test=[r for r in origins if r['split']=='test']
    imgs=lambda items:{r[k] for r in items for k in ('left_id','right_id')}
    summary=dict(n_images=len(rows),n_scenes=len({r['seq'] for r in rows}),n_after_dedup=sum(r['is_rep']=='1' for r in assignments.values()),reviewed_pairs=len(pairs),grouped_reviewed=sum(r['grouped']=='true' for r in pairs),false_merges_reviewed=sum(r['grouped']=='true' and r['near_duplicate']=='false' for r in pairs),shared_dev_test_images=len(imgs(dev)&imgs(test)),gap_scenes=sum(int(q['gap_scenes']) for q in read('outputs/coverage_gap.csv')))
    (ROOT/'evidence/audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    protocol=dict(pool='KITTI-raw-8-drives-image02-749',evaluation_unit='scene',baseline=dict(name='Count images before grouping',seed=None),proposed=dict(name='Count verified drive IDs per coverage cell; report pHash representative images separately',seed=None),split_rule='Dev/test exclude identical pairs; share 10 images and 7 drives. Pair-level validation within the same pool, not independent-drive evaluation.',verification_rule='Five members jointly checked and consolidated 120 pair labels. grouped comes from equal final cluster IDs; near_duplicate comes from consolidated dup/diff labels.',scene_basis='verified',coverage_axes=['weather','period'],grouping_rule='Within each drive/camera compare each new frame to the first frame in current cluster; pHash Hamming <= 0, selected on dev. scene_id is the source drive, not the dedup cluster.')
    (ROOT/'submission.json').write_text(json.dumps(dict(schema='day16-codex-v1',group_id='NHOM-2A202603231-DeD',track='D',status='completed',protocol=protocol),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
