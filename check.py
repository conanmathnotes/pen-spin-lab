"""Offline integrity and consistency check for the EP07 release.
Uses only the standard library. Verifies the frozen evidence by default.
"""
from analyze import analyze,read,extent
from pathlib import Path
import json,argparse,csv
from hashlib import sha256

def sha(p):return sha256(p.read_bytes()).hexdigest()
def calc(folder):
    result=analyze(folder)
    phase=read(folder,'phase48')
    ctrl={int(r['seed']):r for r in read(folder,'paired') if r['mode']=='baseline'}
    selected={int(r['seed']):r for r in phase if r['relative']=='0'}
    assert set(ctrl)==set(selected)
    for s,r in ctrl.items():
        assert selected[s]['passed']==r['passed'] and selected[s]['turns']==r['turns']
    success={s for s,r in ctrl.items() if int(r['passed'])}
    groups=[{int(r['seed']) for r in phase if int(r['relative'])==i and r['passed']=='1'} for i in (-1,0,1)]
    result['adjacent']={'three_pass':len(set.intersection(*groups)),'any_pass':len(set.union(*groups)),
                        'gained':[len(g-success) for g in groups],'lost':[len(success-g) for g in groups]}
    assert result['yaw']['chosen']==[(9-2*i)%48 for i in range(24)]
    jumps={(int(r['seed']),int(r['mode'])):r for r in read(folder,'jump')}
    sets={'boundaries':('-6','6'),'omit':('delete','extend')}
    for name,modes in sets.items():
        rows=read(folder,name)
        indexed={(int(r['seed']),r['mode'],int(r['pose'])):r for r in rows}
        assert len(rows)==len(indexed)==512
        total={}
        for mode in modes:
            total[mode]=[]
            for k in range(8):
                vs=[indexed[s,mode,k] for s in sorted(success)[:32]]
                for r in vs:
                    tick=round(float(r['cut_s'])*50)
                    assert 500<=tick<548 and (int(r['phase'])+tick)%48==6*k
                    if name=='boundaries' and int(r['reused']):
                        ref=jumps[int(r['seed']),int(mode)]
                        assert all(ref[key]==r[key] for key in ref)
                total[mode].append(sum(int(r['maintained']) for r in vs))
        assert total==json.loads((folder/(name+'.json')).read_text())['maintained']
        result[name]=total
    seven=read(folder,'seven')
    assert len(seven)==512
    allseeds=set(range(1034200,1034328))
    scores={}
    def wins(mode):
        vs=[r for r in seven if r['mode']==mode]
        assert len(vs)==128 and {int(r['seed']) for r in vs}==allseeds
        return {int(r['seed']) for r in vs if int(r['passed'])}
    control=wins('normal')
    for mode in ['normal','replace7_early','replace7_late','replace2_late']:
        ok=wins(mode)
        scores[mode]=dict(passed=len(ok),retained=len(ok&control),lost=len(control-ok),
                          gained=len(ok-control),maintained=sum(int(r['maintained']) for r in seven if r['mode']==mode))
    assert scores==json.loads((folder/'seven.json').read_text())['scores']
    result['seven']=scores
    rows=read(folder,'survival')
    assert len(rows)==len(success) and {int(r['seed']) for r in rows}==success
    for r in rows:
        assert r['seconds']=='3600'
        assert abs(float(r['turns_at_60'])-float(ctrl[int(r['seed'])]['turns']))<1.e-8
    clear=[r for r in rows if not r['floor_s']]
    fallen=[r for r in rows if r['floor_s']]
    times=[60,120,300,600,900,1800,2700,3600]
    kept={str(t):sum(not r['floor_s'] or float(r['floor_s'])>t for r in rows) for t in times}
    assert kept==json.loads((folder/'survival.json').read_text())['no_floor_by_s']
    result['survival']=dict(no_floor=kept,n=len(rows),falls=len(fallen),
        fall_times=extent(float(r['floor_s']) for r in fallen),
        maintained=sum(int(r['maintained']) for r in rows),
        passed=sum(int(r['passed']) for r in rows),
        among_no_floor={key:extent(float(r[key]) for r in clear) for key in
            ['turns','min_10s_after_10','median_cycle_deg','phase_error_deg','half_turn_dot','two_cycle_dot','last10']})
    with (folder/'phase_pair.json').open() as f:
        pair=json.load(f)['trials']
    for case in pair:
        r=next(r for r in phase if int(r['seed'])==case['seed'] and int(r['phase'])==case['phase'])
        assert case['turns']==float(r['turns']) and case['floor']==(float(r['floor_s']) if r['floor_s'] else None)
    for case in json.loads((folder/'endings.json').read_text()):
        r=next(r for r in read(folder,'long') if int(r['seed'])==case['seed'] and int(r['seconds'])==case['duration_s'])
        assert case['turns']==float(r['turns']) and case['floor']==(float(r['floor_s']) if r['floor_s'] else None)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path('evidence'))
    parser.add_argument('--save',type=Path)
    a=parser.parse_args()
    if not __debug__:raise SystemExit("Please run without -O")
    base=Path(__file__).resolve().parent
    if (base/'SHA256SUMS').exists():
        for line in (base/'SHA256SUMS').read_text().splitlines():
            h,name=line.split('  ',1)
            assert sha(base/name)==h,name
    result=calc(a.folder)
    if a.save:
        with a.save.open('w',encoding='utf-8',newline='\n') as stream:
            json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write('\n')
    elif (a.folder/'findings.json').exists():
        assert json.loads((a.folder/'findings.json').read_text())==json.loads(json.dumps(result))
    print('All checks passed. One-minute successes:',result['phase']['selected'])
    for key in ('adjacent','boundaries','omit','seven','survival'):
        print(key,result[key])
if __name__=='__main__':main()
