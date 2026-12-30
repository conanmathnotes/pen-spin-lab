"""How accurately must the start be communicated? Confirm on a second cohort.
Choose the nearest of n evenly spaced phases, ties forward (including wrap).
For the leading-edge control round down to a gesture boundary instead.
Do not optimize the grid offset, direction, height, seeds or scores.
Counterfactual late jumps use the first 32 successes, exactly as in dynamics.py.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import csv, json, hashlib, argparse
import numpy as np
from phase48 import library,digest
import paired, dynamics

ROOT=Path('unitree')
OUT=Path('results')
NS=(1,2,4,8,16,24,48)
SHIFTS=(-6,-1,1,6,12,24)

def choices(k):
    return {**{f'n{n}':((k+24//n)//(48//n)*(48//n))%48 for n in NS},
            'down8':k//6*6,'minus1':(k-1)%48,'plus1':(k+1)%48}

def test(seed):
    ev=paired.evaluator(ROOT)
    play,loops,keys=library(ROOT)
    m,d,fr=paired.scene(ROOT)
    eye=ev.drop(m,d,seed)
    k=keys[digest(play(eye)[1])]
    alt=list(eye)
    alt[2]=.22
    targets=choices(k)
    targets['fixed_height']=keys[digest(play(alt)[1])]
    scores={}
    for phase in sorted(set(targets.values())):
        def select(obs):
            assert np.array_equal(obs,eye)
            return [],loops[phase]
        with patch.object(ev,'run_path',return_value={'play':select}):
            passed,turns=ev.evaluate(m,d,fr,ROOT/'365b.py',seed,None)
        if d.warning.number.any():raise RuntimeError(seed)
        scores[phase]=(int(passed),float(turns))
    return [dict(seed=seed,chosen=k,variant=name,phase=phase,passed=scores[phase][0],
                 turns=scores[phase][1],computed=int(phase not in list(targets.values())[:j]))
            for j,(name,phase) in enumerate(targets.items())]

def jump(seed):
    default=dynamics.plan
    def delayed(m,original,phase,mode):
        cut=500+(-(phase+500))%6
        return original[np.arange(cut)%48],np.roll(original,-(cut+int(mode)),axis=0),cut
    with patch.object(dynamics,'plan',delayed):
        rows=[dynamics.worker((ROOT,seed,str(shift),60)) for shift in (0,*SHIFTS)]
    return rows

def save(name,rows):
    path=OUT/(name+'.csv')
    with path.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.partial').replace(path)
    info=dict(rows=len(rows),data=hashlib.sha256(path.read_bytes()).hexdigest(),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    paired.verify(ROOT)
    with (OUT/'paired.csv').open() as f:
        first={int(r['seed']):float(r['turns']) for r in csv.DictReader(f)
               if r['mode']=='baseline' and r['passed']=='1'}
    with (OUT/'holdout.csv').open() as f:
        second={int(r['seed']):float(r['baseline_turns']) for r in csv.DictReader(f)}
    assert len(first)==111 and len(second)==128
    with ProcessPoolExecutor(a.workers) as pool:
        shots=[r for group in pool.map(jump,sorted(first)[:32]) for r in group]
        assert len(shots)==32*7
        assert all(r['turns']==first[r['seed']] for r in shots if r['mode']=='0')
        save('jump',shots)
        for shift in (0,*SHIFTS):
            vs=[r for r in shots if int(r['mode'])==shift]
            print(shift,sum(r['maintained'] for r in vs),flush=True)
        nums=[r for group in pool.map(test,sorted(second)) for r in group]
        assert all(r['turns']==second[r['seed']] for r in nums if r['variant']=='n48')
        save('budget',nums)
        print('simulations',sum(r['computed'] for r in nums))
        for key in dict.fromkeys(r['variant'] for r in nums):
            print(key,sum(r['passed'] for r in nums if r['variant']==key),flush=True)
if __name__=='__main__':main()
