"""Apply the locked refinement to the SAME 32 C states as slot_long.
No tuning on this subset. No combination of C and the 48 new drops.
"""
import argparse,csv,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from confirm_six import trial,OUT,cycle

def run(workers):
    cfg=json.loads((OUT/'refine_confirm.json').read_text())
    spec=cfg['centiradian_deltas']
    assert hashlib.sha256(cycle(spec).tobytes()).hexdigest()==cfg['loop_sha']
    with (OUT/'slot_long.csv').open() as f:
        base={int(r['seed']):r['prefix_sha'] for r in csv.DictReader(f) if r['mask']=='31'}
    assert len(base)==32
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(trial,[('E',spec,s) for s in sorted(base)]))
    for r in rows:assert r['ready']==1 and r['prefix']==base[r['seed']]
    with (OUT/'six_matched.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('6E',sum(r['active'] for r in rows),'of',len(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=16)
    run(ap.parse_args().workers)
