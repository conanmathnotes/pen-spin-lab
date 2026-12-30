"""High temporal resolution check for the 8th slot.
Four branches, one slot modified. Also estimate the rise time to 130 mm.
Times refer to the first complete start of #8 after ten seconds.
"""
import csv,hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from slot_probe import slot
import sixscreen as sc

def trace(seed):
    m,d,fr,k,cut,pre=sc.prefix(seed)
    out=[]
    for mask in [0,31,16,15]:
        q=sc.trace(seed,slot(mask),18)
        z=q[:,2]*1000
        cross=np.flatnonzero(z>=130)
        end,turn,u=sc.metrics(q)
        row=dict(seed=seed,mask=mask,prefix=hashlib.sha256(pre.tobytes()).hexdigest(),
                 first130=5*int(cross[0]) if len(cross) else '',
                 peak360=float(z.max()),t_peak360=5*int(z.argmax()))
        for j in range(len(q)):row['mm_'+str(5*j)]=z[j]
        out.append(row)
    sc.prefix.cache_clear()
    return out
def main():
    with (sc.OUT/'slot_probe.csv').open() as f:ref={(int(r['seed']),int(r['mask'])):r for r in csv.DictReader(f)}
    with ProcessPoolExecutor(5) as pool:
        data=[r for group in pool.map(trace,sorted({s for s,n in ref})) for r in group]
    for r in data:
        b=ref[r['seed'],r['mask']]
        assert b['prefix']==r['prefix']
        assert all(abs(r['mm_'+str(120*j)]-float(b['z'+str(j)]))<1.e-9 for j in [0,1,2])
    with (sc.OUT/'lift.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for mask in [0,31,16,15]:
        rows=[r for r in data if r['mask']==mask]
        print(mask,len(rows))
        for field in ['first130','t_peak360','peak360','mm_120','mm_180','mm_240']:
            values=[r[field] for r in rows if r[field]!='']
            print(field,len(values),np.round(np.quantile(values,[.1,.5,.9]),3))
    a,b=([r['first130'] for r in data if r['mask']==n] for n in [0,31])
    lag=[x-y for x,y in zip(a,b) if x!='' and y!='']
    print('earlier',sum(i>0 for i in lag),len(lag),np.quantile(lag,[.1,.5,.9]))
if __name__=='__main__':main()
