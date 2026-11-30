from pathlib import Path
import csv,json,collections
ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)

import subprocess,sys
subprocess.run([sys.executable,str(ROOT/'src/07_validate_submission.py')],check=True)
readme=(ROOT/'README.md').read_text(encoding='utf-8')
for sid in ['2A202603231','2A202603221','2A202603241','2A202603217','2A202603236']:require(sid in readme,'Missing team member')
require('H2 bị bác bỏ' not in readme,'Old inconsistent H2 conclusion')
print('PASS report: team IDs, H2 wording and submission evidence.')
