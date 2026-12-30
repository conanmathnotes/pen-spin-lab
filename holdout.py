"""Holdout plan set before execution, 2026-12-30.
New seeds 912400..912527, same standard pen and score as round 1.
Expect matching > swapping, and wrong_height > wrong_axis. A single fixed start
is a comparison, not an optimum. Test whether robustness persists at 10s for
both directions (+/-0.5), after a half-cycle delay (+0.5), and for +0.1.
Always condition push survival on no-push successes. Retain every trial.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from runpy import run_path
from unittest.mock import patch
import csv, json, hashlib
import numpy as np
import paired, kick
import mujoco

ROOT=Path("unitree")
FIRST=912400
COUNT=128
MODES=("baseline","swapped","wrong_axis","wrong_height","fixed","light","positive","negative","later")
PUSH={"light":(2000,.10),"positive":(2000,.50),"negative":(2000,-.50),"later":(2096,.50)}

def run(start):
    paired.FIRST=FIRST
    paired.COUNT=COUNT
    ev=paired.evaluator(ROOT)
    m,d,fr=paired.scene(ROOT)
    player=ROOT/'365b.py'
    # Hold the camera reading fixed across all 128 drops. No test-set fitting.
    fixed=run_path(str(player))['play']([0,0,.22,1,0,0])
    out=[]
    for seed in range(start,start+4):
        row={"seed":seed}
        for mode in MODES[:4]:
            r=paired.measure((ROOT,mode,seed,seed+1))[0]
            row[mode]=r['passed']
            row[mode+'_turns']=r['turns']
            if mode in ('baseline','swapped'):
                row[mode+'_hash']=r["loop_sha256"]
        with patch.object(ev,"run_path",return_value={"play":lambda eye:fixed}):
            ok,score=ev.evaluate(m,d,fr,player,seed,None)
        row['fixed']=int(ok)
        row['fixed_turns']=score
        good,base_score,tail,ref,u=kick.run(ev,ROOT,m,d,fr,seed,0.)
        assert good==row["baseline"] and base_score==row['baseline_turns']
        for mode,(step,dv) in PUSH.items():
            if step==2000:
                good,score,tail,trace,v=kick.run(ev,ROOT,m,d,fr,seed,dv)
            else:
                # Keep the original zero-impulse recorder's 10 s clock check.
                raw_step=mujoco.mj_step
                applied=[]
                def delayed(model,data):
                    if abs(data.time - step/200)<1e-8:
                        data.qvel[22]+=dv
                        applied.append(data.time)
                    raw_step(model,data)
                with patch.object(mujoco,'mj_step',delayed):
                    good,score,tail,trace,v=kick.run(ev,ROOT,m,d,fr,seed,0.)
                assert len(applied)==1 and abs(applied[0]-10.48)<1e-8
            assert np.array_equal(ref[:step+1],trace[:step+1])
            row[mode]=int(good)
            row[mode+'_turns']=score
            row[mode+'_last10']=tail
            if mode=="light":
                i=11620
                valid=good and row["baseline"]
                row["light_mm"]=1000*np.linalg.norm(trace[i,:3]-ref[i,:3]) if valid else ""
                row["light_deg"]=np.degrees(np.arccos(min(1.,abs(u[i]@v[i])))) if valid else ""
        out.append(row)
    return out

def main():
    paired.verify(ROOT)
    with ProcessPoolExecutor(10) as pool:
        rows=[r for group in pool.map(run,range(FIRST,FIRST+COUNT,4)) for r in group]
    assert len(rows)==COUNT
    for i,r in enumerate(rows):
        assert r['seed']==FIRST+i
        assert r['swapped_hash']==rows[(i+37)%COUNT]['baseline_hash']
    with Path('results/holdout.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    results={}
    for mode in MODES:
        results[mode]=dict(passed=sum(r[mode] for r in rows),
                           retained=sum(r["baseline"]*r[mode] for r in rows),
                           lost=sum(r["baseline"]*(1-r[mode]) for r in rows),
                           gained=sum((1-r["baseline"])*r[mode] for r in rows))
    both=[r for r in rows if r['baseline'] and r['light']]
    data=dict(first=FIRST,count=COUNT,results=results,matched_at_58_1=sum(int(r['light_mm']<=8 and r['light_deg']<=5) for r in both),
              input_hashes={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['paired.py','kick.py','holdout.py']})
    Path('results/holdout.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))

if __name__=="__main__":
    main()
