"""Two printable, bilingual maps. Separate from the animated film.
Pillow plus a Simplified Chinese font. CSV files are also the table view.
"""
import csv
from pathlib import Path
import os
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache

ROOT=Path("results")
FONT=os.getenv("EP07_FONT","/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
IDX=int(os.getenv("EP07_FONT_INDEX","2"))
@lru_cache(None)
def font(n):return ImageFont.truetype(FONT,n,index=IDX)
def draw(yaw,dark=False):
    name="yaw48" if yaw else "phase48"
    with (ROOT/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    fg,soft,bg,blue,blank=("#0b0b0b","#52514e","#fcfcfb","#2a78d6","#e3e6e9") if not dark else (
        "#f0efec","#c3c2b7","#1a1a19","#3987e5","#34383c")
    count,first=(24,0) if yaw else (128,845230)
    dy=34 if yaw else 12
    x0,y0,dx=190,284,32
    foot=y0+count*dy+34
    img=Image.new('RGB',(1810,foot+126),bg)
    d=ImageDraw.Draw(img)
    def put(x,y,s,n,fill=fg,a='lm'):
        box=d.textbbox((x,y),s,anchor=a,font=font(n))
        assert 0<=box[0] and box[2]<img.width and box[3]<img.height
        d.text((x,y),s,fill=fill,font=font(n),anchor=a)
    put(66,60,('笔每转 7.5°，起点就往回移两格' if yaw else '把每次落笔的 48 个起点都试一遍'),48)
    put(68,121,('Every 7.5° of pen rotation shifts the chosen start back two ticks' if yaw
                else 'All 48 starts for each of 128 drops'),29,soft)
    put(1742,60,'24 / 24' if yaw else '111 / 128',43,fg,'rm')
    put(1742,118,'原程序通过  /  Policy passes',25,soft,'rm')
    d.line((68,169,1740,169),fill=blank,width=2)
    put(65,211,'方向' if yaw else '种子',24)
    put(65,245,'Yaw' if yaw else 'Seed',22,soft)
    put(190,211,'起点编号  /  Starting tick     ·     20 ms',24)
    def cell(x,y,win,selected=False,h=dy):
        if win:
            d.rounded_rectangle((x+1,y+1,x+dx-2,y+h-2),radius=min(4,h//4),fill=blue)
        else:
            d.ellipse((x+13,y+h//2-3,x+19,y+h//2+3),fill=blank)
        if selected:
            r=min(9,h//2-2)
            cx,cy=x+16,y+h//2
            d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=bg,outline=fg,width=2)
    for x,lab,v,sel in [(914,'通过  Pass',1,0),(1132,'未过  Fail',0,0),(1352,'程序选的起点  Chosen start',1,1)]:
        cell(x,193,v,sel,34)
        put(x+46,209,lab,23)
    for k in [*range(0,48,3),47]:
        put(x0+16+dx*k,y0-29,str(k),21,soft,'mm')
    assert len(rows)==count*48
    for i in range(count):
        y=y0+dy*i
        if yaw or i%4==0:
            put(x0-32,y+dy//2,(f'{i*7.5:g}°' if yaw else str(i+first)),21,soft,'rm')
        group=rows[i*48:(i+1)*48]
        for j,r in enumerate(group):
            assert int(r['seed'])==i+first and int(r['phase'])==j
            cell(x0+dx*j,y,int(r['passed']),int(r['chosen'])==j)
    d.line((68,foot-9,1740,foot-9),fill=blank,width=2)
    put(66,foot+30,('固定落点和高度，关闭观测噪声。每行只改起始方向。' if yaw else
                   '每行固定同一次落笔。128 行里，每行都至少有一个起点能通过。'),27)
    put(68,foot+78,('Fixed position and height, no sensor noise. Only the initial yaw changes between rows.' if yaw else
                   'Each row repeats the same drop. Every row has at least one successful starting tick.'),23,soft)
    put(1740,foot+32,'Dex5-S   /   MuJoCo',25,fg,'rm')
    put(1740,foot+78,'仿真  /  Simulation    ·    60 s',22,soft,'rm')
    img.save(ROOT/(name+('-dark' if dark else '')+'.png'))
if __name__=='__main__':
    for yaw in [True,False]:
        for dark in [False,True]:draw(yaw,dark)
