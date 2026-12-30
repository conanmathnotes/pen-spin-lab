"""Offline checks for the finite enumeration, search records and fresh tests.
Only Python's standard library is required. Keep assertions enabled.
"""
from statistics import median, mean
from collections import Counter
from pathlib import Path
from itertools import product
import argparse, json, csv


def rows(name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))


def lines(name):
    with (root/(name+'.jsonl')).open(encoding='utf8') as f:
        yield from map(json.loads,f)


def fixed():
    ref=obj('refine_replay')
    assert ref['seed']==845267 and ref['targets']==6 and ref['passed']
    data=rows('fixed_six')
    assert [r['code'] for r in data]==[''.join(x) for x in product('123456',repeat=6)]
    by_n={str(i):Counter() for i in range(1,7)}
    for r in data:
        assert len(set(r['code']))==int(r['n'])
        by_n[r['n']][r['reason']]+=1
        if r['code']=='123456':
            assert r['reason']=='pass' and float(r['stop'])==3600
            assert abs(float(r['net'])-ref['post_turns'])<1e-7
            assert abs(float(r['lowest'])-ref['min10'])<1e-7
        else:
            assert float(r['stop'])<=10
            if r['reason']=='slow':
                assert float(r['stop'])==10 and float(r['lowest'])<1
            else:
                assert r['reason']=='floor'
    return dict(seed=ref['seed'],size=len(data),passed=['123456'],by_targets=by_n)


def layout(spec):
    base,merges,pattern,ph,edits=spec
    idx=[code for n,code in pattern for j in range(n)]
    assert len(idx)==48 and sorted(set(idx))==list(range(6-len(merges)))
    idx=idx[-ph:]+idx[:-ph]
    first=next(i for i in range(48) if idx[i]==0 and idx[i-1]!=0)
    runs=[]
    for c in idx[first:]+idx[:first]:
        if runs and runs[-1][0]==c+1:
            runs[-1][1]+=20
        else:runs.append([c+1,20])
    assert sum(r[1] for r in runs)==960
    return idx,runs


def stages(name,n):
    count=one=all_ok=shots=passed=0
    for i,spec,seeds,h,results in lines(name):
        assert len(seeds)==len(results) and set(seeds)<=train
        assert len(spec[1])==6-n
        a=sum(x[0] for x in results)
        count+=1
        shots+=len(results)
        passed+=a
        one+=int(a>0)
        all_ok+=int(a==len(results))
    return dict(rows=count,tests=shots,passed=passed,one=one,all=all_ok)


def check_choice(name,n):
    x=obj(name+'_choice')
    idx,runs=layout(x['spec'])
    assert n==x['targets']==len(set(idx))
    data=list(lines(name+'_h'))
    assert len(data)==len(x['ordered']) and set(x['ordered'])=={r[0] for r in data}
    def key(r):
        tests=r[-1]
        return (-sum(t[0] for t in tests),-sum(t[1] for t in tests),
                sum(1.25*t[5]+.5*t[6] for t in tests),r[0])
    assert [r[0] for r in sorted(data,key=key)]==x['ordered']
    selected=min(data,key=key)
    assert x['winner']==selected[0] and x['spec']==selected[1]
    assert x['success']==[s for s,t in zip(selected[2],selected[-1]) if t[0]]
    times=[]
    for i,spec,seeds,h,res in data:
        assert h==3600 and len(seeds)==len(res) and set(seeds)<=train
        for seed,t in zip(seeds,res):
            assert bool(t[0])==(t[1]==3600 and t[4]>=1 and not t[7])
            times.append((t[1],seed,i,t[0]))
    return dict(targets=n,segments=len(runs),pose_ms=runs,choice=x['winner'],
                candidates=len(data),tests=len(times),active=sum(t[-1] for t in times),
                longest_s=max(times)[0],longest_seed=max(times)[1],longest_id=max(times)[2],
                success_seeds=x['success'],loop_sha=x['loop_sha'])


def check_group(name,group,expected,prefixes):
    data=rows(name+'_'+group)
    assert [int(r['seed']) for r in data]==list(expected)
    eligible=[]
    for r in data:
        s=int(r['seed'])
        assert s not in train
        ready=not r['pre_floor'] and min(float(r[k]) for k in ['initial','last'])>=2
        assert ready==bool(int(r['ready']))
        prefix=(r['prefix'],float(r['cut_s']),int(ready))
        assert prefix==prefixes.setdefault(s,prefix)
        assert 10<=float(r['cut_s'])<10.96
        if not ready:
            assert not r['time_s'] and not int(r['active'])
            continue
        t=float(r['time_s'])
        assert 0<t<=3600 and (t==float(r['floor_s']) if r['floor_s'] else t==3600)
        assert bool(int(r['active']))==(not r['floor_s'] and float(r['min10'])>=1)
        eligible.append(r)
    best=max(eligible,key=lambda r:(int(r['active']),float(r['time_s']),-int(r['seed'])))
    ts=[float(x['time_s']) for x in eligible]
    return dict(drops=len(data),ready=len(eligible),active=sum(int(r['active']) for r in eligible),
                over_s={str(sec):sum(t>sec for t in ts) for sec in [10,60,300,600,1200,1800,3000]},
                floor=sum(bool(r['floor_s']) for r in eligible),median_s=round(median(ts),4),
                mean_s=round(mean(ts),4),max_s=max(ts),best_seed=int(best['seed']),
                best_turns=float(best['net']),best_min10=float(best['min10']),
                success_seeds=[int(r['seed']) for r in eligible if int(r['active'])])


def verify_replay(stem,lookup):
    a=obj(stem)
    name=a['name']
    choice=obj(name+'_choice')
    assert a['loop_sha']==choice['loop_sha']
    idx,_=layout(choice['spec'])
    if 'layout' in a:
        assert a['layout']==idx and a['targets']==choice['targets']
    else:
        assert a['distinct']==choice['targets'] and a['ready']
    elapsed=a.get('seconds',a.get('floor_after')) or 3600
    if lookup=='search':
        data=next(r for r in lines(name+'_h') if r[0]==choice['winner'])
        ix=data[2].index(a['seed'])
        ok,t,n,_,m,*_=data[4][ix]
        assert a['seed'] in train
    else:
        data=next(r for r in rows(name+'_'+lookup) if int(r['seed'])==a['seed'])
        assert data['prefix']==a['prefix']
        ok,t,n,m=int(data['active']),float(data['time_s']),float(data['net']),float(data['min10'])
    assert abs(t-elapsed)<1e-8 and abs(n-a['post_turns'])<1e-7 and ok==a['active']
    assert abs(min(map(abs,a['bins']))-m)<1e-7 and abs(a['min10']-m)<1e-7
    if ok:
        assert elapsed==3600 and len(a['bins'])==360 and a['min10']>=1
        assert abs(abs(sum(a['bins']))-n)<1e-7
    return dict(source=lookup,seed=a['seed'],time_s=elapsed,active=bool(ok),
                net=n,min10=m,windows=len(a['bins']))


def short_tests(prefixes):
    tables=obj('short_tables')
    scans={k:Counter() for k in tables}
    lookup={}
    for i,spec,seeds,h,tests in lines('short_search'):
        assert set(seeds)<=train and len(seeds)==len(tests)
        n=str(6-len(spec[1]))
        kind='merge' if i<10000 else 'evolve' if i<90000 else 'final'
        scans[n][kind]+=1
        if kind=='final' and tables[n]['id']==i:
            assert tables[n]['spec']==spec and tables[n]['targets']==int(n)
            lookup[n]=True
    assert len(lookup)==4
    result={}
    all_rows=rows('short_new')
    assert len(all_rows)==48*4
    for n in tables:
        data=[r for r in all_rows if r['targets']==n]
        assert [int(r['seed']) for r in data]==list(range(4215900,4215948))
        for r in data:
            assert (r['prefix'],float(r['cut_s']),int(r['ready']))==prefixes[int(r['seed'])]
            if not int(r['ready']):
                assert r['reason']=='excluded'
                continue
            bins=int(r['passed_bins'])
            assert bins*10<=float(r['stop_s'])<=10*(bins+1)
            assert (bins==360)==(r['reason']=='pass')
        admitted=[r for r in data if int(r['ready'])]
        best=max(admitted,key=lambda r:(int(r['passed_bins']),float(r['net'])))
        result[n]=dict(search=dict(scans[n]),ready=len(admitted),reasons=dict(Counter(r['reason'] for r in admitted)),
                       passed={str(k):sum(int(r['passed_bins'])>=k for r in admitted) for k in (1,2,6,360)},
                       best_bins=int(best['passed_bins']),seed=int(best['seed']),turns=float(best['net']),
                       stop_s=float(best['stop_s']),reason=best['reason'])
    return result


def visits(prefixes):
    data=rows('repeat_four')
    assert len(data)==360
    result={}
    for i,j in [(0,4)]+[(v,w) for v in (1,2) for w in (1,2,3,5)]:
        sub=[r for r in data if int(r['visit'])==i and int(r['replace'])==j]
        assert len(sub)==len({r['seed'] for r in sub})==40
        assert len({r['loop_sha'] for r in sub})==len({r['segments'] for r in sub})==1
        for r in sub:
            h,_,ok=prefixes[int(r['seed'])]
            assert r['prefix']==h and ok and int(r['active60'])<=int(r['active10'])
        if not i:
            assert sub[0]['loop_sha']==obj('five_race_choice')['loop_sha']
            ref={r['seed']:r for r in rows('five_race_new')}
            for r in sub:
                other=ref[r['seed']]
                assert (float(other['time_s'])>60)==bool(int(r['active60']))
                assert not r['floor_s'] or float(r['floor_s'])==float(other['time_s'])
        result[str(i)+'_'+str(j)]=dict(segments=int(sub[0]['segments']),
                 at10=sum(int(r['active10']) for r in sub),at60=sum(int(r['active60']) for r in sub))
    return result


def probes(summary):
    a=rows('pose3_push')
    assert len(a)==333
    baseline={int(r['seed']):float(r['turns']) for r in rows('paired') if r['mode']=='baseline'}
    reference={};ab={}
    for dv in [0.,.1,.5]:
        data=[r for r in a if float(r['dv'])==dv]
        assert len(data)==111 and {int(r['seed']) for r in data}==train
        for r in data:
            s=int(r['seed'])
            assert r['prefix']==reference.setdefault(s,r['prefix'])
            assert (round(float(r['at_s'])*50)+int(r['phase']))%48==12
            assert int(r['pass60'])==(not r['floor_s'] and float(r['turns'])>=10)
            if not dv:assert abs(baseline[s]-float(r['turns']))<1e-7
        ab[str(dv)]=dict(samples=len(data),next_clear=sum(int(r['next_pose_clear']) for r in data),
                         pass60=sum(int(r['pass60']) for r in data),
                         tail_min=min(float(r['last10']) for r in data if int(r['pass60'])) if any(int(r['pass60']) for r in data) else None)
    summary['push_at_pose_3']=ab
    c=rows('cross_five')
    cross={}
    assert len(c)==4
    for s,key,expected in [(6728293,'reserve','five_race'),(7902179,'extra','five_race2')]:
        data=[r for r in c if int(r['seed'])==s]
        assert {r['arm'] for r in data}=={'five_race','five_race2'}
        assert len({r['prefix'] for r in data})==1
        assert s in summary[key][expected]['success_seeds']
        assert next(int(r['active']) for r in data if r['arm']==expected)==1
        cross[str(s)]={r['arm']:dict(time_s=float(r['time_s']),net=float(r['net']),min10=float(r['min10']),
                                      active=int(r['active'])) for r in data}
    summary['cross']=cross
    for name in ['five_race','five_race2_extra']:
        f=obj(name+'_film')
        p=obj(name+'_proof')
        assert p['upstream'] and p['active'] and f['active']
        for k in ['seed','prefix','trajectory_sha','loop_sha','bins']:
            assert p[k]==f[k]


def audit():
    global train
    from matched_plot import compare
    train={int(r['seed']) for r in rows('paired') if r['mode']=='baseline' and int(r['passed'])}
    assert len(train)==111
    summary={'fixed':fixed()}
    stageset={}
    for name in ['five_merge','five_merge15','five_evolve','five_first60','five_firsth','five_polish',
                 'five_blocks','five_league','five_contiguous','four_merge','four_evolve','four_polish']:
        stageset[name]=stages(name,4 if name.startswith('four') else 5)
    assert stageset['five_merge']['rows']==3*15*3**5
    assert stageset['four_merge']['rows']==2*10*3**5
    summary['selection']=stageset
    arms=['five_blocks','five_contiguous','five_polish','five_league','five_race','five_race2',
          'five_joints','four_polish']
    choices={}
    for name in arms:
        n=4 if name.startswith('four') else 5
        choices[name]=check_choice(name,n)
        for tag in (['_m'] if name.startswith('five_race') else [] if name=='five_joints' else ['_s','_m']):
            stageset[name+tag]=stages(name+tag,n)
    assert choices['five_joints']['candidates']==221
    assert choices['five_race']['candidates']==480 and choices['five_race2']['candidates']==712
    assert choices['five_blocks']['segments']==5 and choices['four_polish']['segments']==4
    summary['training']=choices
    prefixes={}
    pairs={int(r['seed']):(r['prefix_sha'],float(r['cut_s']),1) for r in rows('slot_long') if r['mask']=='31'}
    assert len(pairs)==32
    prefixes.update(pairs)
    summary['new']={name:check_group(name,'new',range(4215900,4215948),prefixes) for name in arms}
    assert all(v['ready']==40 for v in summary['new'].values())
    summary['matched']={name:check_group(name,'matched',sorted(pairs),prefixes)
                        for name in ['five_blocks','five_league','five_race','four_polish']}
    matrix=compare(root)
    assert matrix['eight'][-1]==23 and matrix['seven'][-1]==13 and matrix['six_E'][-1]==10
    assert [r['arm'] for r in rows('matched_4to8')]==list(matrix)
    for r in rows('matched_4to8'):
        assert int(r['n'])==32 and [int(v) for v in list(r.values())[2:]]==matrix[r['arm']]
    summary['matched_60_600_1800_3600']=matrix
    summary['reserve']={name:check_group(name,'reserve',range(6728000,6728512),prefixes)
                        for name in ['five_league','five_race']}
    summary['extra']={'five_race2':check_group('five_race2','extra',range(7902100,7902260),prefixes)}
    summary['short']=short_tests(prefixes)
    summary['visits']=visits(prefixes)
    replay={'five_league_film':'new','five_race2_film':'search','five_race2_proof':'search'}
    for tag,where in [('five_race','reserve'),('five_race2_extra','extra')]:
        for suffix in ['_film','_proof']:replay[tag+suffix]=where
    summary['replay']={k:verify_replay(k,v) for k,v in replay.items()}
    probes(summary)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path,nargs='?',default=Path('evidence'))
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    root=args.root
    result=audit()
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.save:
        (root/'reduced_summary.json').write_text(text,encoding='utf8')
    else:
        assert result==obj('reduced_summary')
    print(text,end='')
