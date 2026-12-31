"""Plot two time scales of the matched angle trace. Requires Pillow and a CJK font."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import csv, argparse, os
ap=argparse.ArgumentParser()
ap.add_argument('folder',type=Path,nargs='?',default=Path('results/stability'))
args=ap.parse_args()
with (args.folder/'spin_detail.csv').open() as f:raw=list(csv.DictReader(f))
data={m:{int(x['t_ms']):float(x['yaw_deg']) for x in raw if int(x['mult'])==m} for m in (1,-1)}
S=2
bg='#0e1924';fg='#f3f7fa';soft='#b6c8d5';line='#2b4150';orange='#ff9d52';mint='#60ded0'
im=Image.new('RGB',(1920*S,1080*S),bg)
d=ImageDraw.Draw(im)
if os.name=='nt':
    fontpath='C:/Windows/Fonts/msyhbd.ttc'
    idx=0
else:
    fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
    idx=2
@lru_cache(None)
def f(n):return ImageFont.truetype(os.getenv('EP07_FONT',fontpath),n*S,index=int(os.getenv('EP07_FONT_INDEX',idx)))
def label(x,y,s,n,c=fg,a='lm'):
    bounds=d.textbbox((x*S,y*S),s,font=f(n),anchor=a)
    assert min(bounds)>=0 and bounds[2]<im.width and bounds[3]<im.height
    d.text((x*S,y*S),s,font=f(n),fill=c,anchor=a)
def stroke(pts,color,width=2):
    d.line([(round(x*S),round(y*S)) for x,y in pts],fill=color,width=width*S,joint='curve')
def dot(x,y,c,r=7):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c,outline=bg,width=2*S)

label(80,82,'把笔的角速度反过来，它会倒着转吗？',60)
label(83,156,'What if we reverse the pen’s angular velocity?',33,soft)
for x,zh,en,c in [(1320,'原样转动','Unchanged',mint),(1580,'角速度反向','Reversed at 0 ms',orange)]:
    stroke([(x,70),(x+42,70)],c,7)
    label(x+56,70,zh,31,c)
    label(x,124,en,27,fg)
stroke([(80,215),(1840,215)],line)
label(80,274,'头 60 毫秒',42)
label(327,278,'First 60 ms',28,soft)
label(965,274,'手势循环一轮',42)
label(1265,278,'One command cycle',28,soft)
stroke([(916,255),(916,963)],line)
for k,(l,r,tmax,ymax,ymin,ys,step) in enumerate([
        (172,845,60,4,-16,[4,0,-4,-8,-12,-16],10),
        (1082,1833,960,10,-190,[0,-45,-90,-135,-180],240)]):
    def xy(t,a):return (l+t/tmax*(r-l),373+(ymax-a)/(ymax-ymin)*392)
    for y in ys:
        x,b=xy(0,y)
        stroke([(l,b),(r,b)],line if y else '#738e9f',1 if y else 2)
        label(l-17,b,(str(y).replace('-','−')+'°'),26,soft,'rm')
    for t in range(0,tmax+1,step):
        x,b=xy(t,ymin)
        label(x,800,str(t)+(' ms' if t==tmax else ''),25,soft,'mm')
    for mode,c in [(1,mint),(-1,orange)]:
        pts=[xy(t,a) for t,a in data[mode].items() if t<=tmax]
        stroke(pts,c,5)
        for i,(x,y) in enumerate(pts):
            if not k or i==len(pts)-1:dot(x,y,c,6 if not k else 8)
    if k==0:
        x,y=xy(10,data[-1][10])
        stroke([(x,y-11),(x,344),(x+25,344)],orange,2)
        label(x+39,344,'+1.60°  /  10 ms',28,orange)
        label(l,874,'35 毫秒时，已越过原来的朝向',37,fg)
        label(l,930,'Past the starting angle by 35 ms',27,soft)
    else:
        for j,(m,c) in enumerate([(1,mint),(-1,orange)]):
            a=data[m][960]
            label(l+340*j,873,(f'{a:.2f}°'.replace('-','−')),43,c)
        label(l,930,'一轮后的俯视转角   /   Yaw after one cycle',27,soft)
stroke([(80,981),(1840,981)],line)
label(80,1023,'物理仿真  /  MuJoCo     #9315600     手势 4 开始  /  Start of pose 4',25,soft)
label(1840,1023,'俯视逆时针为正  /  Counterclockwise is positive',25,soft,'rm')
im.resize((1920,1080),Image.Resampling.LANCZOS).save(args.folder/'spin.png')
