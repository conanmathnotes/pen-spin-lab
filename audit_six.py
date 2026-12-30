"""Offline audit of the shorter table and the eighth-slot experiments.
Pure Python, no model or render dependency. Excludes all search trials
from validation. One sample = one distinct drop, never the 5 ms frames.
"""
import argparse,csv,json,math
from pathlib import Path
from statistics import mean,median

def audit(folder):
    def read(name):
        with (folder/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
    def info(name):return json.loads((folder/(name+'.json')).read_text())
    out={'search':{},'validation':{},'paired':{},'lift':{},'ablation':{},'replays':{}}
    C={int(r['seed']):r['prefix_sha'] for r in read('catch_check') if r['ready']=='1'}
    assert len(C)==112
    H={(int(r['seed']),int(r['poses'])):r for r in read('hour78')}
    for k in (7,8):
        g=[H[s,k] for s in sorted(C)]
        assert all(C[int(r['seed'])]==r['prefix_sha'] for r in g)
        ts=[float(r['floor_s'])-float(r['cut_s']) if r['floor_s'] else math.inf for r in g]
        cyc=sum(min(3600,t) for t in ts)/.96
        floor=sum(t<=3600 for t in ts)
        assert 112-floor==sum(int(r['active_hour']) for r in g)
        out['paired'][str(k)]=dict(no_floor_by_10min=[sum(t>i*600 for t in ts) for i in range(7)],
                events=floor,exposure_cycles=cyc,per_10k=floor*10000/cyc)
    table=read('slot_probe')
    probes={(int(r['seed']),int(r['mask'])):r for r in table}
    assert len(probes)==len(table)==12*112
    assert all(C[s]==r['prefix'] for (s,m),r in probes.items())
    lift=read('lift')
    by={(int(r['seed']),int(r['mask'])):r for r in lift}
    assert len(lift)==len(by)==4*112
    for (s,m),r in by.items():
        assert C[s]==r['prefix']
        for t in (0,120,240):
            assert abs(float(r['mm_'+str(t)])-float(probes[s,m]['z'+str(t//120)]))<1e-8
        cross=min(t for t in range(0,361,5) if float(r['mm_'+str(t)])>=130)
        assert cross==int(r['first130'])
    for m in (0,31,16,15):
        z=[float(by[s,m]['mm_120'])-float(by[s,0]['mm_120']) for s in C]
        lag=[int(by[s,0]['first130'])-int(by[s,m]['first130']) for s in C]
        a=dict(z120_mean=mean(float(by[s,m]['mm_120']) for s in C),dz_mean=mean(z),
               dz_positive=sum(v>0 for v in z),earlier130=sum(v>0 for v in lag),
               same130=sum(v==0 for v in lag),median_advance_ms=median(lag),
               median_peak_mm=median(float(by[s,m]['peak360']) for s in C))
        if m in (0,31):
            a['normal_impulse_mNs']={name:[mean(float(probes[s,m][name+str(i)]) for s in C) for i in (0,1)]
                                   for name in ('palm','index','little','middle','ring','thumb')}
        out['lift'][str(m)]=a
    items=read('slot_long')
    W=read('slot_windows')
    assert len(items)==128 and len({(r['seed'],r['mask']) for r in items})==128
    for m in (0,31,16,15):
        g=[r for r in items if int(r['mask'])==m]
        assert sorted(int(r['seed']) for r in g)==sorted(C)[:32]
        for r in g:
            s=int(r['seed'])
            assert r['prefix_sha']==C[s]
            assert bool(int(r['active']))==(not r['floor_after'] and float(r['min10'])>=1)
            if m in (0,31):
                other=H[s,8 if m else 7]
                assert other['active_hour']==r['active']
                assert bool(other['floor_s'])==bool(r['floor_after'])
                if r['floor_after']:
                    assert abs(float(r['floor_after'])+float(r['cut_s'])-float(other['floor_s']))<1e-8
        times=[float(r['floor_after']) if r['floor_after'] else math.inf for r in g]
        sel=[r for r in W if int(r['mask'])==m]
        mature=[r for r in g if r['active']=='1']
        bytime=[]
        for i in range(6):
            h=[r for r in sel if int(r['minute'])==i*10]
            clean=[r for r in h if r['seed'] in {q['seed'] for q in mature}]
            assert len(clean)==len(mature) and all(int(r['n'])==625 for r in clean)
            n=sum(int(r['n']) for r in h)
            bytime.append(dict(n=n,minute=10*i,over15=sum(int(r['offset_over15']) for r in h),
                        mean_steady_offset=mean(float(r['offset_mean']) for r in clean) if clean else None))
        out['ablation'][str(m)]=dict(n=len(g),active=sum(int(r['active']) for r in g),
            alive=[sum(v>t for v in times) for t in (10,60,600,1800,3600)],
            capped_median_s=median(min(t,3600) for t in times),bytime=bytime)
    specs={'tune':[('tune40',1059),('tune240',144),('tune3600',32)],
           'evo':[('evo',12*112*2),('evo150',112),('evoh',32)],
           'refine':[('refine',13*112*2),('refine150',112),('refineh',32)]}
    baseline=None
    for family,sets in specs.items():
        choice=info(family)
        winning_id,delta=choice['chosen']
        for stem,n in sets:
            g=read(stem)
            assert len(g)==n and len({(r['seed'],r['id']) for r in g})==n
            assert all(845230<=int(r['seed'])<845358 for r in g)
            for r in g:
                assert bool(int(r['ok']))==(not int(r['hit']) and float(r['t'])==int(r['h']) and float(r['min10'])>=1)
        sel=[r for r in g if int(r['id'])==winning_id]
        assert len(sel)==4 and all(json.loads(r['spec'])==delta for r in sel)
        def rank(k):
            z=sorted([r for r in g if int(r['id'])==k],key=lambda v:int(v['seed']))
            return (-sum(int(r['ok']) for r in z),-sum(float(r['t']) for r in z),
                    sum(float(r['p95'])+.6*float(r['xy_sd']) for r in z),k)
        assert min({int(r['id']) for r in g},key=rank)==winning_id
        wins=sum(int(r['ok']) for r in sel)
        out['search'][family]=dict(winner=winning_id,changes=len(delta),winning_passes=wins,
                                all_hour_passes=sum(int(r['ok']) for r in g))
        if not wins:continue
        cfg=info(family+'_confirm')
        assert cfg['centiradian_deltas']==delta and cfg['loop_sha']==choice['loop_sha']
        assert cfg['pose_order_from_switch']==[6,1,2,3,4,5,5,6]
        new=read(family+'_confirm')
        pairs={(int(r['seed']),r['arm']):r for r in new}
        seeds=range(2197300,2197348)
        assert len(new)==len(pairs)==96
        for s in seeds:
            b,d=pairs[s,'B'],pairs[s,'D']
            assert b['prefix']==d['prefix'] and b['ready']==d['ready']
            for r in (b,d):
                assert int(r['ready'])==int(not r['pre_floor'] and min(float(r['w1']),float(r['w2']))>=2)
                if not int(r['ready']):
                    assert not r['seconds'] and r['active']=='0'
                    continue
                assert bool(int(r['active']))==(r['floor']=='0' and float(r['min10'])>=1 and float(r['seconds'])==3600)
        ref=[pairs[s,'B'] for s in seeds]
        if baseline is None:baseline=ref
        else:assert baseline==ref
        for arm,label in [('B','B'),('D','D' if family=='evo' else 'E')]:
            use=[r for r in new if r['arm']==arm and r['ready']=='1']
            times=[float(r['seconds']) if r['floor']=='1' else math.inf for r in use]
            out['validation'][label]=dict(ready=len(use),active=sum(int(r['active']) for r in use),
              alive=[sum(t>i for t in times) for i in (60,300,600,1200,1800,2700,3600)],
              capped_median_s=median(min(t,3600) for t in times),capped_mean_s=mean(min(t,3600) for t in times),
              seeds=[int(r['seed']) for r in use if r['active']=='1'])
        for suffix in ('_replay','_hold'):
            key=family+suffix
            if not (folder/(key+'.json')).is_file():continue
            r=info(key)
            assert r['candidate']==winning_id and r['loop_sha']==cfg['loop_sha'] and r['targets']==6
            bins=r['ten_second_bins']
            assert r['passed'] and r['post_steps']==720000 and len(bins)==360
            assert min(map(abs,bins))==r['min10'] and r['min10']>=1
            assert abs(abs(sum(bins))-r['post_turns'])<1e-7
            if suffix=='_hold':
                trial=pairs[r['seed'],'D']
                assert trial['prefix']==r['prefix_sha'] and trial['active']=='1'
                net=float(trial['net'])
            else:net=float(next(t for t in sel if int(t['seed'])==r['seed'])['turns'])
            assert abs(net-r['post_turns'])<1e-7
            out['replays'][key]={k:r[k] for k in ['seed','cut','post_turns','min10','cycle_median_deg']}
    test=info('six_e_check')
    witness=info('refine_replay')
    assert test['seed']==witness['seed'] and test['variant']=='E' and test['targets']==6
    assert test['sustained'] and test['active_10s_windows']==360
    assert test['trajectory_sha']==witness['trajectory_sha']
    assert abs(test['post_turns']-witness['post_turns'])<1e-8
    matched=read('six_matched')
    assert sorted(int(r['seed']) for r in matched)==sorted(C)[:32]
    for r in matched:
        assert r['arm']=='E' and r['ready']=='1' and r['prefix']==C[int(r['seed'])]
        assert bool(int(r['active']))==(r['floor']=='0' and float(r['min10'])>=1 and float(r['seconds'])==3600)
    out['matched_32']={str(n):sum(int(r['active']) for r in items if int(r['mask'])==mask)
                       for n,mask in [(7,0),(8,31)]}
    out['matched_32']['6E']=sum(int(r['active']) for r in matched)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path,nargs='?',default=Path('evidence'))
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    result=audit(args.folder)
    path=args.folder/'six_audit.json'
    text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)
    if args.save:path.write_text(text+'\n',encoding='utf-8')
    else:assert json.loads(path.read_text())==result
    print(text)
