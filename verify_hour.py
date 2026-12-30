"""One-command six-pose replay from a release packet, no parameter search.
Requires the pinned upstream unitree files and the packages in requirements.txt.
The bundled example uses exactly the same policy path as unitree/eval.py.
"""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import paired
import six_player
from phase48 import net

def run(label,seed):
    root=six_player.BASE/'unitree'
    paired.verify(root)
    os.environ['EP07_SIX']=label
    ev=paired.evaluator(root)
    m,d,fr=paired.scene(root)
    m.dof_frictionloss[:22]=fr[0]
    observation=ev.drop(m,d,seed)
    intro,loop=six_player.play(observation)
    assert len(intro) in range(500,548) and len(loop)==48 and len(np.unique(loop,axis=0))==6
    ev.TICKS=180000+len(intro)
    # Observe the final scoring call, using its full pen path in memory.
    state={}
    axis=ev.axis
    def monitor(quat):
        u=axis(quat)
        if quat.ndim==2:
            assert len(u)==ev.TICKS*4+1
            state['u']=u
            state['sha']=hashlib.sha256(quat.base.tobytes()).hexdigest()
        return u
    ev.axis=monitor
    ok,total=ev.evaluate(m,d,fr,Path(six_player.__file__),seed,None)
    if 'u' not in state or d.warning.number.any():raise RuntimeError('Simulation stopped early')
    u=state['u'];w=u[4*len(intro):]
    first=abs(net(u[:1001]))
    last=abs(net(u[4*len(intro)-1000:4*len(intro)+1]))
    bins=[net(w[j:j+2001]) for j in range(0,720000,2000)]
    assert len(bins)==360 and len(w)==720001
    sustained=bool(ok and min(first,last)>=2 and min(map(abs,bins))>=1)
    print(json.dumps(dict(seed=seed,variant=label,targets=6,cut_s=len(intro)/50,
          passed=bool(ok),sustained=sustained,active_10s_windows=sum(abs(q)>=1 for q in bins),
          post_turns=abs(net(w)) if ok else None,min10=min(map(abs,bins)) if ok else None,
          trajectory_sha=state['sha']),indent=2))
    return sustained
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--variant',choices=('D','E'),default='E')
    ap.add_argument('--seed',type=int)
    a=ap.parse_args()
    seed=a.seed if a.seed is not None else six_player.config(a.variant)['first_discovery']
    if not run(a.variant,seed):raise SystemExit(1)
