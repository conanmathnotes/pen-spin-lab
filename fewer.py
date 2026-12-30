"""The adjacent-pose and four-pose searches, each with fixed random seeds.
Using five different targets need not imply exactly five handovers per
period. Search the stricter adjacent variant separately as well.
"""
import argparse,itertools,json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from five_family import OUT,pack,compact,training,cycle,batch,unpack,COUNTS,merge
from five_evolve import read,fitness,evolve
from five_polish import polish,trial
def reduce(spec,a,b,w):
    # Compress a previously fitted table, including its existing sparse
    # deltas. Round inherited deltas back to the 0.01 radian search grid.
    base,prior,dur,ph,changes=spec
    old=np.zeros((6-len(prior),22),dtype=int)
    for i,j,v in changes:old[i,j]=v
    weight=np.repeat(w,COUNTS)/8
    old[a]=np.rint((1-weight)*old[a]+weight*old[b])
    old=np.delete(old,b,0)
    child=merge([base,prior,dur,ph,[]],a,b,w)
    child[4]=[[int(i),int(j),int(old[i,j])] for i,j in zip(*np.nonzero(old))]
    return child
def reductions(choices):
    for spec in choices:
        n=len(unpack(spec)[0])
        for a,b in itertools.combinations(range(n),2):
            for w in itertools.product((0,4,8),repeat=5):
                yield reduce(spec,a,b,list(w))
def contiguous(pool):
    rows=read('five_evolve')
    good=[r for r in rows if r[1][1][0][:2]==[3,4] and r[3]>=14]
    # Rank across different durations by the quality of completed cycles.
    good.sort(key=lambda r:(fitness(r)[0],fitness(r)[2],r[0]))
    selected=[]
    for r in good:
        if r[1] not in selected:selected.append(r[1])
        if len(selected)==24:break
    initial=polish(pool,selected,'five_blocks',[(8,112,2,0)]*10+[(12,108,2,0)]*9+[(19,104,2,1)]*8,520795,8)
    trial(pool,'five_blocks',initial,offset=92)
def four(pool,name):
    vs=[json.loads((OUT/(key+'_choice.json')).read_text())['spec'] for key in name]
    a=batch(pool,'four_merge',enumerate(reductions(vs)),training()[3:5],4,5)
    winners=sorted(a,key=fitness)
    group={};elite=[]
    for r in winners:
        v=r[1];k=pack(v[1][:-1])+str(v[1][-1][:2])
        if group.get(k,0)<5:group[k]=group.get(k,0)+1
        else:continue
        elite.append(v)
        if len(elite)==44:break
    result=evolve(pool,'four_evolve',elite,89451,[(4,2)]*8+[(6,2)]*7+[(10,2)]*7+[(14,2)]*5,size=144,begin=17)
    improved=polish(pool,result[:16],'four_polish',[(7,112,2,0)]*8+[(13,112,2,1)]*6,348038,49)
    trial(pool,'four_polish',improved,offset=88)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['blocks','four'])
    ap.add_argument('--workers',type=int,default=14)
    ap.add_argument('--sources',nargs='+',default=['five_polish','five_blocks'])
    a=ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.mode=='blocks':contiguous(pool)
        else:four(pool,a.sources)
