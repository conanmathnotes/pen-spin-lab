"""A second ending. Show the latest observed fall, then a completed hour.
A post-hoc example chosen for its time, never an additional trial.
"""
from pathlib import Path
import csv,json
import paired
from endings import record

if __name__=='__main__':
    paired.verify(Path('unitree'))
    with open('results/survival.csv') as f:
        rows=list(csv.DictReader(f))
    ref=max((r for r in rows if r['floor_s']),key=lambda r:float(r['floor_s']))
    assert int(ref['seed'])==845296 and float(ref['floor_s'])==3569.92
    out=record(845296,3600,3566,3571,ref)
    Path('results/closest.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)
    import last_seconds as film
    film.NAME='Dex5S-last-drop-v1'
    film.tests[0]=out
    film.clips[0]=film.Trace('end845296')
    film.build(False)
