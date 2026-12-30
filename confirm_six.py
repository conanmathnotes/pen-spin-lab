"""Confirm fixed six-pose perturbations against B on 48 consecutive new drops.
First projected start is chosen only by the original controller. Entry
criteria depend entirely on the common prefix before any modified action.
"""
from argparse import ArgumentParser
import csv,json,hashlib,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from tune_six import cycle,run_one,OUT
from phase48 import net
import sixscreen as sc
DROPS=range(2197300,2197348)

def trial(task):
    arm,spec,s=task
    m,d,fr,k,cut,pre=sc.prefix(s)
    end,turns,u=sc.metrics(pre)
    floor=end<len(pre)
    w1,w2=abs(net(u[:1001])),abs(net(u[-1001:]))
    ready=int(not floor and min(w1,w2)>=2)
    row=dict(seed=s,arm=arm,phase=k,cut_s=cut/50,prefix=hashlib.sha256(pre.tobytes()).hexdigest(),
             pre_floor=end/200 if floor else '',w1=w1,w2=w2,ready=ready,seconds='',floor='',
             net='',min10='',active=0)
    if ready:
        r=run_one((0,spec,s,3600))
        row.update(seconds=r['t'],floor=r['hit'],net=r['turns'],min10=r['min10'],active=r['ok'])
    sc.prefix.cache_clear()
    return row

def confirm(name,workers):
    choice=json.loads((OUT/(name+'.json')).read_text())
    idx,spec=choice['chosen']
    p=cycle(spec)
    assert hashlib.sha256(p.tobytes()).hexdigest()==choice['loop_sha']
    stamps=[]
    with (OUT/(name+'h.csv')).open() as f:
        for r in csv.DictReader(f):
            if int(r['id'])==idx and int(r['ok']):stamps.append(int(r['seed']))
    assert stamps,'No discovery passed one hour'
    config=dict(choice=name,id=idx,centiradian_deltas=spec,loop_sha=choice['loop_sha'],
                first_discovery=min(stamps),seeds=[min(DROPS),max(DROPS)],n=len(DROPS),
                pose_order_from_switch=[6,1,2,3,4,5,5,6],slot_ms=120,period_ms=960,
                group='first 5 s and last 5 s >=2 effective net turns each and no floor before switch')
    stem=name+'_confirm'
    (OUT/(stem+'.json')).write_text(json.dumps(config,indent=2)+'\n')
    t=time.monotonic()
    path=OUT/(stem+'.csv')
    rows=[]
    jobs=[(arm,w,s) for s in DROPS for arm,w in [('B',[]),('D',spec)]]
    with ProcessPoolExecutor(workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for a in as_completed([pool.submit(trial,job) for job in jobs]):
            r=a.result()
            if not rows:
                writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
            writer.writerow(r);f.flush();rows.append(r)
            print(len(rows),round(time.monotonic()-t),r['seed'],r['arm'],r['seconds'],[(n,sum(u['active'] for u in rows if u['arm']==n),sum(u['ready'] for u in rows if u['arm']==n)) for n in ('B','D')],flush=True)
    for s in DROPS:
        a,b=[x for x in rows if x['seed']==s]
        assert a['prefix']==b['prefix'] and a['ready']==b['ready']
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        w.writerows(sorted(rows,key=lambda r:(r['seed'],r['arm'])))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--name',default='evo')
    p.add_argument('--workers',default=16,type=int)
    a=p.parse_args()
    confirm(a.name,a.workers)
