"""Recompute the EP07 readouts from CSV, using only the Python standard library.
No MuJoCo, USD files, policy or visual assets needed. Run without python -O.
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path
from collections import Counter
from hashlib import sha256

def read(folder,name):
    p=folder/(name+'.csv')
    if (folder/(name+'.json')).exists():
        info=json.loads((folder/(name+'.json')).read_text())
        if 'data' in info:
            assert info['data']==sha256(p.read_bytes()).hexdigest(),name
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def extent(xs):
    v=list(xs)
    return [min(v),st.median(v),max(v)] if v else []

def grid(rows,count,start):
    assert len(rows)==48*count
    a={(int(r['seed']),int(r['phase'])):r for r in rows}
    assert len(a)==len(rows)
    g={s:[a[s,k] for k in range(48)] for s in range(start,start+count)}
    chosen={s:int(row[0]['chosen']) for s,row in g.items()}
    win={s:[int(r['passed']) for r in row] for s,row in g.items()}
    hit=lambda s,k:win[s][k%48]
    for s,row in g.items():
        assert all(int(r['chosen'])==chosen[s] and int(r['relative'])==(k-chosen[s]+24)%48-24
                   for k,r in enumerate(row))
        assert all(not r['floor_s'] and float(r['turns'])>=10 for r in row if int(r['passed']))
    reach={d:sum(any(hit(s,chosen[s]+i) for i in range(-d,d+1)) for s in g)
           for d in range(25)}
    fixed=[sum(hit(s,k) for s in g) for k in range(48)]
    rel={d:sum(hit(s,chosen[s]+d) for s in g) for d in range(-24,24)}
    n_pass=[sum(row) for row in win.values()]
    bands=[sum(v and not row[k-1] for k,v in enumerate(row)) or int(all(row)) for row in win.values()]
    widths=[max([0]+[next((d for d in range(48) if not row[(k+d)%48]),48)
                       for k in range(48) if row[k] and not row[k-1]]) if not all(row) else 48 for row in win.values()]
    one_flip=sum(row[k]!=row[k-1] for row in win.values() for k in range(48))
    inside=sum(row[k]!=row[k-1] for row in win.values() for k in range(48) if k%6)
    first_repeat=sum(any(row[k]!=row[k-1] for k in range(48) if k%6) for row in win.values())
    quant={n:sum(hit(s,((k+24//n)//(48//n)*(48//n))) for s,k in chosen.items())
           for n in (1,2,4,8,16,24,48)}
    good=[r for r in rows if int(r['passed'])]
    fail=[r for r in rows if not int(r['passed'])]
    return dict(total=len(rows),passed=len(good),selected=reach[0],relative=rel,fixed=fixed,
        any_within=reach,pass_count=extent(n_pass),mean_pass=st.mean(n_pass),
        regions=dict(sorted(Counter(bands).items())),longest=extent(widths),
        same_gesture_flips=inside,all_flips=one_flip,drops_with_same_gesture_flip=first_repeat,
        quant=quant,down8=sum(hit(s,k//6*6) for s,k in chosen.items()),
        passed_turns=extent(float(r['turns']) for r in good),
        failed_turns=extent(float(r['turns']) for r in fail),
        failed_ge1=sum(float(r['turns'])>=1 for r in fail),
        passed_lt30=sum(float(r['turns'])<30 for r in good),
        fall_s=extent(float(r['floor_s']) for r in fail if r['floor_s']),
        no_floor_fail=sum(not r['floor_s'] for r in fail),
        last10=extent(float(r['last10_signed']) for r in good),
        cycle_dot=extent(float(r['cycle_dot']) for r in good),
        no_solution=[s for s in g if not any(win[s])],
        chosen=[chosen[s] for s in g])

def interventions(rows):
    d={}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        vs=[r for r in rows if r['mode']==mode]
        assert len(vs)==len(set(r['seed'] for r in vs))==32
        d[mode]=dict(passed=sum(int(r['passed']) for r in vs),
            maintained=sum(int(r['maintained']) for r in vs),
            fallen=sum(bool(r['floor_s']) for r in vs),
            floor=extent(float(r['floor_s']) for r in vs if r['floor_s']),
            last10=extent(float(r['last10']) for r in vs if r['last10']),
            median_deg=extent(float(r['median_cycle_deg']) for r in vs if r['median_cycle_deg']))
    return d

def analyze(folder):
    raw=read(folder,'phase48')
    p=grid(raw,128,845230)
    yaw=grid(read(folder,'yaw48'),24,0)
    assert sum(p['fixed'])==sum(p['relative'].values())==p['passed']
    assert p['selected']==111
    by={(int(r['seed']),int(r['relative'])):r for r in raw}
    timing=read(folder,'timing')
    jump=read(folder,'jump')
    assert len(timing)==416 and len(jump)==224
    base={int(r['seed']):r for r in timing if r['mode']=='normal'}
    assert sorted(base)==sorted(s for (s,k),r in by.items() if not k and int(r['passed']))[:32]
    for s,r in base.items():assert r['turns']==by[s,0]['turns']
    early={}
    for d in {int(r['mode']) for r in jump}:
        k=(d+24)%48-24
        vs=[r for r in jump if int(r['mode'])==d]
        assert set(int(r['seed']) for r in vs)==set(base)
        earlier=[by[s,k] for s in base]
        early[d]=dict(passed=sum(int(r['passed']) for r in earlier),
                      active=sum(int(bool(r['last10_signed']) and abs(float(r['last10_signed']))>=1)
                                 for r in earlier))
    long=read(folder,'long')
    assert [int(r['seed']) for r in long if r['seconds']=='600']==sorted(base)[:16]
    assert [int(r['seed']) for r in long if r['seconds']=='3600']==[min(base)]
    stats={}
    for t in ('600','3600'):
        items=[r for r in long if r['seconds']==t]
        stats[t]={key:extent(float(r[key]) for r in items if r[key]!='') for key in
            ('turns','last10','min_10s_after_10','median_cycle_deg','phase_error_deg','signed_azimuth',
             'half_turn_dot','two_cycle_dot','min_xy','cycles')}
        stats[t].update(n=len(items),passed=sum(int(r['passed']) for r in items))
    budget=read(folder,'budget')
    group2={int(r['seed']):r for r in read(folder,'holdout')}
    variants={}
    for key in dict.fromkeys(r['variant'] for r in budget):
        vs=[r for r in budget if r['variant']==key]
        assert len(vs)==128 and {int(r['seed']) for r in vs}==set(group2)
        passed={int(r['seed']) for r in vs if int(r['passed'])}
        ctrl={s for s,v in group2.items() if int(v['baseline'])}
        variants[key]=[len(passed),len(ctrl-passed),len(passed-ctrl)]
    assert variants['n48']==[112,0,0]
    return dict(phase=p,yaw=yaw,timing=interventions(timing),early=early,jump=interventions(jump),
                long=stats,budget=variants,budget_computed=sum(int(r['computed']) for r in budget))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',nargs='?',type=Path,default=Path('results'))
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    txt=json.dumps(analyze(args.folder),indent=2,sort_keys=True,allow_nan=False)+'\n'
    if args.save:args.save.write_text(txt,encoding='utf-8')
    else:print(txt,end='')
