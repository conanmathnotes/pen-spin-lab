"""Recompute the EP07 8 vs 7 vs 6 comparison. Standard library only.
All C drops are paired. The ready condition depends solely on the common
prefix, prior to any changed target. Completed times are right censored.
"""
import argparse,csv,json,math,hashlib
from pathlib import Path
from statistics import median,mean
SEEDS=tuple(range(1034200,1034328))
CHECKPOINTS=(0,60,120,180,300,600,900,1800,2700,3600)
def load(folder,name):
    p=folder/(name+'.csv')
    meta=p.with_suffix('.json')
    if meta.exists():
        m=json.loads(meta.read_text())
        if 'data' in m:assert hashlib.sha256(p.read_bytes()).hexdigest()==m['data'],name
    with p.open(newline='') as f:return list(csv.DictReader(f))

def keyed(rows):
    out={int(r['seed']):r for r in rows}
    assert len(rows)==128 and tuple(sorted(out))==SEEDS
    return out
def get_data(folder):
    ready=keyed(load(folder,'catch_check'))
    paired=load(folder,'hour78')
    assert len(paired)==256
    groups={str(k):keyed([r for r in paired if int(r['poses'])==k]) for k in (8,7)}
    groups.update({name:keyed(load(folder,file)) for name,file in
                   [('6A','sixhour'),('6B','sixbest'),('6C','sixconfirm')]})
    old=load(folder,'seven')
    first={'8':keyed([r for r in old if r['mode']=='normal']),
           '7':keyed([r for r in old if r['mode']=='replace7_late']),
           '6A':keyed([r for r in load(folder,'sixvalidate') if r['mode']=='primary'])}
    for s in SEEDS:
        c=ready[s]
        assert bool(int(c['ready']))==(not c['before_floor_s'] and float(c['first5'])>=2 and float(c['last5'])>=2)
        for tag,by in groups.items():
            r=by[s]
            assert (r['cut_s'],r['prefix_sha'],r['phase'])==(c['cut_s'],c['prefix_sha'],c['phase'])
            if c['before_floor_s']:assert c['before_floor_s']==r['floor_s']
            if tag in first:
                ref=first[tag][s]
                assert abs(float(r['first60'])-float(ref['turns']))<1e-8
                r['passed60']=ref['passed']
            if not r['floor_s']:
                assert abs(float(r['end_s'])-float(r['cut_s'])-3600)<1e-7
                assert bool(int(r['active_hour']))==(float(r['min10'])>=1)
            else:
                assert int(r['active_hour'])==0 and float(r['floor_s'])<=float(r['end_s'])
    return ready,groups

def elapsed(r):
    if not r['floor_s']:return math.inf
    return round(float(r['floor_s'])-float(r['cut_s']),3)
def span(v):
    x=list(v)
    return [min(x),median(x),max(x)] if x else []
def summarize(folder):
    ready,g=get_data(folder)
    use=[s for s,c in ready.items() if int(c['ready'])]
    out={'ready':len(use),'release':len(SEEDS),'arms':{}}
    def active(name):return {s for s in use if int(g[name][s]['active_hour'])}
    for name,group in g.items():
        a=active(name)
        v=[group[s] for s in use]
        drops=[(elapsed(r),int(r['seed'])) for r in v if r['floor_s']]
        scores={str(t):sum(elapsed(r)>t for r in v) for t in CHECKPOINTS}
        out['arms'][name]=dict(
            release60=sum(int(r['passed60']) for r in group.values()),
            release3600=sum(int(r['active_at_3600']) for r in group.values()),
            hour_all=sum(int(r['active_hour']) for r in group.values()),
            off_floor_after_switch=scores,active_hour_ready=len(a),
            average_observed_before_floor_s=mean(min(3600,elapsed(r)) for r in v),
            post_turns=span(float(group[s]['post_turns']) for s in a),
            min10=span(float(group[s]['min10']) for s in a),
            cycle_deg=span(float(group[s]['cycle_deg']) for s in a),
            first_drop=min(drops) if drops else None,last_drop=max(drops) if drops else None,
            median_time_to_floor_s=sorted(drops)[math.ceil(len(use)/2)-1][0] if len(drops)*2>=len(use) else None)
    a,b=active('8'),active('7')
    only8,only7=sorted(a-b),sorted(b-a)
    k=len(only8)+len(only7)
    exact=min(1.,2*sum(math.comb(k,i) for i in range(min(len(only8),len(only7))+1))/2**k)
    out['paired']=dict(both=len(a&b),neither=len(set(use)-a-b),only8=only8,only7=only7,
        delta7minus8_pp=(len(b)-len(a))*100/len(use),discordant_two_sided_p=exact,
        both_minute=sum(int(g['8'][s]['passed60']) and int(g['7'][s]['passed60']) for s in use))
    out['both_passed_at_60']={}
    both=[s for s in use if all(int(g[n][s]['passed60']) for n in ('8','7'))]
    for name in ['8','7']:
        out['both_passed_at_60'][name]=len(set(both)&active(name))
    counts={}
    for stem in ('sixscreen','sixfine','six24','six180','sixlocal25','sixlocal240'):
        rs=load(folder,stem)
        for tag in sorted(set(json.loads(r['spec'])[0] for r in rs)):
            sub=[r for r in rs if json.loads(r['spec'])[0]==tag]
            for r in sub:
                trials=json.loads(r['shots'])
                assert len(trials)==int(r['n']) and sum(u[0] for u in trials)==int(r['kept'])
            counts[stem+'_'+tag]=dict(candidates=len(sub),any_kept=sum(int(r['kept'])>0 for r in sub),
                all_kept=sum(r['n']==r['kept'] for r in sub),n=int(sub[0]['n']))
    out['screening']=counts
    out['methods']={n:json.loads((folder/(n+'.json')).read_text())['winner'] for n in ('sixselect','sixlocal','sixpace')}
    assert out['methods']['sixlocal']==json.loads((folder/'sixconfirm.json').read_text())['chosen']
    assert out['methods']['sixselect']==json.loads((folder/'sixbest.json').read_text())['chosen']
    clips=json.loads((folder/'pose_clips.json').read_text())
    for c in clips:
        tag={8:'8',7:'7',6:'6A'}[c['poses']]
        v=g[tag][c['seed']]
        assert (float(v['floor_s']) if v['floor_s'] else None)==c['first_floor']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=Path('evidence'))
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Do not run with -O')
    result=summarize(a.folder)
    file=a.folder/'comparison.json'
    rendered=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)
    if a.save:file.write_text(rendered+'\n',encoding='utf-8')
    elif file.exists():assert json.loads(rendered)==json.loads(file.read_text())
    print('ready',result['ready'])
    for n,v in result['arms'].items():
        print(n,'pass@60 from release',v['release60'],'after switch',v['off_floor_after_switch'],'active hour',v['active_hour_ready'],'last drop',v['last_drop'])
    print(result['paired'])
