"""Bilingual matched survival plot. Outputs a PNG and the full event table."""
from compare_poses import keyed,load,elapsed
from pathlib import Path
from functools import lru_cache
import argparse,csv,os
from PIL import Image,ImageDraw,ImageFont
FONT=os.getenv('EP07_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
INDEX=int(os.getenv('EP07_FONT_INDEX','2'))
FG='#0b0b0b'
SOFT='#52514e'
BG='#fcfcfb'
GRAY='#d9dcdf'
colors={8:'#2a78d6',7:'#c85112'}
@lru_cache(None)
def font(n):return ImageFont.truetype(FONT,n,index=INDEX)
def main(folder):
    prepared=keyed(load(folder,'catch_check'))
    seeds=[s for s,r in prepared.items() if r['ready']=='1']
    data=load(folder,'hour78')
    arms={k:keyed([r for r in data if int(r['poses'])==k]) for k in [8,7]}
    N=len(seeds)
    events={k:sorted([elapsed(arms[k][s]) for s in seeds if arms[k][s]['floor_s']]) for k in arms}
    for k in arms:
        for s in seeds:
            assert arms[k][s]['prefix_sha']==prepared[s]['prefix_sha']
    times=sorted({0.,3600.,*events[8],*events[7]})
    assert times[0]==0 and times[-1]==3600
    left=lambda k,t:sum(elapsed(arms[k][s])>t for s in seeds)
    with (folder/'hour_events.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seconds_after_switch','no_floor_8','no_floor_7'])
        for t in times:writer.writerow([t,left(8,t),left(7,t)])
    img=Image.new('RGB',(1880,1080),BG)
    d=ImageDraw.Draw(img)
    def text(x,y,value,size,ink=FG,anchor='lm'):
        opts=dict(font=font(size),anchor=anchor)
        b=d.textbbox((x,y),value,**opts)
        assert b[0]>=0 and b[1]>=0 and b[2]<img.width and b[3]<img.height
        d.text((x,y),value,fill=ink,**opts)
    text(76,66,'手势少了一个，笔还能转多久？',52)
    text(77,134,'How long does the pen stay off the floor with one fewer pose?',29,SOFT)
    text(1804,65,f'{N} 次配对落笔',37,FG,'rm')
    text(1804,126,f'{N} matched drops    /    MuJoCo',25,SOFT,'rm')
    d.line((76,184,1804,184),fill=GRAY,width=2)
    text(78,234,'尚未触地的笔  /  Pens still off the floor',27)
    def mark(x,y,k,r=9):
        if k==8:d.ellipse((x-r,y-r,x+r,y+r),fill=colors[k],outline=BG,width=2)
        else:d.rectangle((x-r,y-r,x+r,y+r),fill=colors[k],outline=BG,width=2)
    for xx,k in [(1150,8),(1495,7)]:
        d.line((xx,234,xx+57,234),fill=colors[k],width=4)
        mark(xx+28,234,k,12)
        text(xx+72,233,f'{k} 个手势  /  {k} poses',25)
    x0,x1=178,1550
    y0,y1=293,844
    X=lambda sec:x0+(x1-x0)*sec/3600
    Y=lambda count:y1-(y1-y0)*count/N
    for val in [0,20,40,60,80,100,N]:
        yy=round(Y(val))
        text(x0-29,yy,str(val),25,SOFT,'rm')
        d.line((x0,yy,x1,yy),fill=GRAY,width=2 if val==0 else 1)
    for t in range(0,3601,600):
        text(round(X(t)),887,str(t//60),25,SOFT,'mm')
    for k in [8,7]:
        cnt=N
        pts=[(X(0),Y(cnt))]
        for t in events[k]:
            pts.append((X(t),Y(cnt)))
            cnt-=1
            pts.append((X(t),Y(cnt)))
        pts.append((x1,Y(cnt)))
        d.line(pts,fill=colors[k],width=5,joint='curve')
        for t in range(600,3601,600):
            mark(round(X(t)),round(Y(left(k,t))),k,10)
        text(x1+25,Y(cnt)-18,f'{cnt} / {N}',35)
        text(x1+25,Y(cnt)+23,f'{k} 个手势  /  {k} poses',22,SOFT)
    text((x0+x1)/2,947,'切换后经过的分钟数  /  Minutes since switch',27,FG,'mm')
    d.line((76,992,1804,992),fill=GRAY,width=2)
    text(78,1033,'两组先用同样的八个手势接笔。每下降一级，表示又有一支笔触地。',24,SOFT)
    text(1804,1033,'Same catch in both arms. Each step down marks a first floor contact.',23,SOFT,'rm')
    img.save(folder/'hour78.png')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=Path('results'))
    main(p.parse_args().folder)
