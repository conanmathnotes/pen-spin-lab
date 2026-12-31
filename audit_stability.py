"""EP07 stability evidence audit. Python 3 standard library, no simulator required."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from statistics import mean, median
import argparse, csv, json, math

def audit(folder, verify=True):
    def read(stem):
        with (folder/(stem+'.csv')).open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    if verify:
        manifests=list(folder.glob('*_run.json'))
        assert len(manifests)==8
        for f in manifests:
            meta=json.loads(f.read_text())
            for name,h in meta['sha256'].items():
                assert digest(folder/name)==h,name
            for name,h in meta['code'].items():
                assert digest(Path(__file__).resolve().parent/name)==h,name
    def key(r):
        return (int(r['seed']),int(r['pose']))
    def active(rows):
        return sum(int(x['active']) for x in rows)
    def by(rows,fields,fn):
        groups={}
        for r in rows:
            k='/'.join(r[f] for f in fields)
            groups.setdefault(k,[]).append(r)
        return {k:fn(a) for k,a in groups.items()}
    def cohort(stem,start,n):
        rows=read(stem)
        assert [int(x['seed']) for x in rows]==list(range(start,start+n))
        for x in rows:
            assert int(x['ready'])==(not int(x['early_floor']) and min(float(x[k]) for k in ('net_initial','net_recent'))>=2)
        return [int(x['seed']) for x in rows if int(x['ready'])]
    a=cohort('cohort',9142700,96)
    b=cohort('pace_cohort',9234600,64)
    c=cohort('rescue_cohort',9315600,64)
    s=dict(eligible=[len(a),len(b),len(c)])
    assert len(read('previous'))==8
    assert all(abs(float(r['turns'])-float(r['archive']))<1e-8 for r in read('previous'))
    for stem,ids,count in [('gains',a,27),('feedback',a,48),('sweep',a[:48],136),
                           ('pace',b,24),('direction',b,6),('rescue',c,20),('spin',c,32)]:
        rows=read(stem)
        assert Counter(int(x['seed']) for x in rows)==Counter({i:count for i in ids})
        for x in rows:
            assert int(x['active'])==(not x['floor_s'] and float(x['min10'])>=1)
    s['60s_p_d']=by(read('gains'),['kp','kd'],active)
    s['60s_p_d_ms']=by(read('pace'),['kp','kd','ms'],active)
    s['direction10_60']=by(read('direction'),['pose','vy'],
                          lambda z:[sum(int(x['active10']) for x in z),active(z)])
    s['rescue10']=by(read('rescue'),['delta_v','wait_ms'],active)
    spin=read('spin')
    unique={(key(x),int(x['mult'])):x for x in spin}
    assert len(unique)==len(spin)
    assert all(x['state']==unique[key(x),1]['state'] for x in spin)
    def rotation(z):
        end=[x for x in z if int(x['active'])]
        return dict(trials=len(z),passed=len(end),neg240=sum(float(x['deg_240ms'])<0 for x in z),
                    median_net=median(float(x['net']) for x in end),
                    cycle1_deg=median(float(x['deg_cycle1']) for x in end),
                    cycle10_deg=median(float(x['deg_cycle10']) for x in end))
    s['rotation10']=by(spin,['mult'],rotation)
    detail=read('spin_detail')
    assert len(detail)==772
    for x in detail:
        t=int(x['t_ms'])
        if t in (20,60,120,240,480,960):
            source=unique[key(x),int(x['mult'])]
            field=f'deg_{t}ms' if t!=960 else 'deg_cycle1'
            assert abs(float(x['yaw_deg'])-float(source[field]))<1e-8
    s['sweep10']={}
    for v in (0.,.1,.5,1.,2.):
        arms=[r for r in read('sweep') if abs(float(r['speed']))==v]
        s['sweep10'][v]=[active([r for r in arms if int(r['pose'])==p]) for p in range(1,9)]
    # Same integration state at manipulation, same nominal orbit.
    ref={key(r):r['state'] for r in read('phase_ref')}
    assert set(ref)=={(i,j) for i in a for j in range(1,9)}
    for dataset in ('response','feedback','sweep'):
        for x in read(dataset):assert ref[key(x)]==x['state']
    fb=read('feedback')
    no_kick=[r for r in fb if not float(r['kick'])]
    assert all(x['motion_sha']==x['nominal_hash'] and int(x['active']) for x in no_kick)
    assert all(len({r['nominal_hash'] for r in fb if key(r)==k})==1 for k in set(map(key,fb)))
    s['max_force_difference']=max(float(x['pre_force_error']) for x in fb if x['mode']=='noPD')
    assert s['max_force_difference']<1.e-10
    def summarize(z):
        hits=[float(x['floor_s']) for x in z if x['floor_s']]
        return dict(n=len(z),passed=active(z),floor=len(hits),slow=len(z)-active(z)-len(hits),
                    median_floor_s=median(hits) if hits else None)
    s['feedback10']=by([x for x in fb if float(x['kick'])],['mode'],summarize)
    d=read('rescue')
    assert all(len({x['motion_sha'] for x in d if not float(x['delta_v']) and int(x['seed'])==i})==1 for i in c)
    assert max(float(x['force_error']) for x in d)<1e-10
    # Project each paired contact impulse onto the actual direction of the kick.
    responses=read('response')
    assert len(responses)==8*len(ref)
    s['max_impulse_error_Ns']=max(float(x['momentum_error']) for x in responses)
    assert s['max_impulse_error_Ns']<1e-7
    s['responses']={}
    for mode in ('axial','cross','up','spin'):
        rows=[r for r in responses if r['mode']==mode]
        assert len(rows)==len(ref)*2
        stats={}
        for t in (20,60,120,240,480,960,1920,3840):
            z=[x for x in rows if int(x['last_step'])*5>=t]
            f=dict(n=len(z),median_mm=median(float(x[f'mm{t}']) for x in z),
                   median_abs_yaw=median(abs(float(x[f'yaw{t}'])) for x in z))
            if mode!='spin':
                f['median_abs_dv']=median(abs(float(x[f'dv{t}'])) for x in z)
                if t<=120:
                    for var in ['normal','tangent']:
                        f[var+'_mNs']=mean(float(x[var+str(t)])*math.copysign(1,float(x['speed'])) for x in z)
                    f['sum_mNs']=f['normal_mNs']+f['tangent_mNs']
            stats[t]=f
        s['responses'][mode]=stats
    flight={(float(x['delta_v']),int(x['elapsed_ms'])):x for x in read('flight')}
    s['flight']={}
    for t in (5,10,15,20,25,30,45,50,65,75,120,240,480):
        l,r=flight[0.,t],flight[.1,t]
        dx=float(r['x_mm'])-float(l['x_mm'])
        if t<=20:assert not l['contacts'] and not r['contacts'] and abs(dx-t/10)<1e-9
        s['flight'][t]=[l['contacts'],r['contacts'],dx,float(r['vx'])-float(l['vx'])]
    if (folder/'movie.json').exists():
        movie=json.loads((folder/'movie.json').read_text())
        for k in ('normal','noPD'):
            item=next(x for x in fb if key(x)==(movie['seed'],movie['pose']) and x['mode']==k and float(x['kick'])==movie['kick_x'])
            assert movie[k]['motion_sha']==item['motion_sha']
            assert movie[k]['passes']==s['feedback10'][k]['passed']
    return s

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path('evidence/stability'))
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--new-run',action='store_true',help='Allow different worker counts or code hashes')
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Use Python without -O.')
    s=audit(args.folder,not args.new_run)
    out=args.folder/'summary.json'
    if args.save:out.write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
    elif out.exists() and not args.new_run:
        assert json.loads(json.dumps(s))==json.loads(out.read_text())
    print('Checked cohorts, outcomes, torque, timing, contact and momentum.',s['eligible'])
    print(json.dumps(s['feedback10'],indent=2))
