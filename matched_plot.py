"""Create a matched table. Each individual drop must have identical prefix hashes.
Reading this module does not require Pillow. Rendering the PNG does.
"""
from pathlib import Path
from functools import lru_cache
import argparse,csv,os
TIMES=(60,600,1800,3600)


def compare(root):
    def data(name):
        with (root/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
    box=data('slot_long')
    groups=[
        ('eight',[r for r in box if r['mask']=='31']),
        ('seven',[r for r in box if r['mask']=='0']),
        ('six_E',data('six_matched')),
        ('five_race',data('five_race_matched')),
        ('five_blocks',data('five_blocks_matched')),
        ('four_polish',data('four_polish_matched'))]
    prefix={int(r['seed']):(r['prefix_sha'],float(r['cut_s'])) for r in groups[0][1]}
    assert len(prefix)==32
    total={}
    for name,rows in groups:
        assert len(rows)==len(prefix) and set(int(r['seed']) for r in rows)==set(prefix)
        points=[]
        for r in rows:
            assert (r.get('prefix_sha',r.get('prefix')),float(r['cut_s']))==prefix[int(r['seed'])]
            assert int(r.get('ready',1))
            if 'floor_after' in r:floor=r['floor_after']
            elif 'seconds' in r:floor=r['seconds'] if int(r['floor']) else ''
            else:floor=r['floor_s']
            assert (not floor)==bool(int(r['active']))
            points.append(float(floor) if floor else float('inf'))
        total[name]=[sum(v>t for v in points) for t in TIMES]
    return total


def build(root):
    from PIL import Image,ImageFont,ImageDraw
    counts=compare(root)
    with (root/'matched_4to8.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','n']+['no_floor_'+str(t)+'s' for t in TIMES])
        for name,values in counts.items():w.writerow([name,32]+values)
    image=Image.new('RGB',(1920,1080),'#101a24')
    draw=ImageDraw.Draw(image)
    fg='#f0f5f9';soft='#b8cad7';rule='#30404e';blue='#3987e5'
    @lru_cache(None)
    def font(n):
        return ImageFont.truetype(os.getenv('EP07_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'),
                                 n,index=int(os.getenv('EP07_FONT_INDEX','2')))
    def label(x,y,s,n,ink=fg,align='lm',limit=1900):
        opts=dict(font=font(n),anchor=align)
        l,t,r,b=draw.textbbox((x,y),s,**opts)
        assert l>=0 and t>=0 and r<1920 and b<1080 and r-l<=limit,(s,l,t,r,b)
        draw.text((x,y),s,fill=ink,**opts)
    label(86,82,'少用几个手势，笔还能转多久？',54)
    label(87,150,'How long can the hand keep spinning with fewer poses?',30,soft)
    label(1833,81,'同一组 32 次落笔',39,fg,'rm')
    label(1833,144,'32 matched drops   /   MuJoCo',28,soft,'rm')
    draw.line((86,200,1834,200),fill=rule,width=2)
    label(88,235,'手势',30,soft)
    label(88,271,'Poses',23,soft)
    label(233,252,'循环  /  Loop',30,soft)
    for j,t in enumerate(TIMES):label(592+336*j,252,f'{t//60} min',32,fg)
    tags=[(8,'原版','Original'),(7,'延长第七拍','Hold pose 7'),(6,'优化版 6E','Tuned 6E'),(5,'第四式用两次','Repeat pose 4'),(5,'各用一次','Each once'),(4,'各用一次','Each once')]
    for i,((n,cn,en),values) in enumerate(zip(tags,counts.values())):
        y=346+106*i
        draw.line((86,y-53,1834,y-53),fill=rule,width=1)
        label(100,y-1,str(n),48,fg)
        label(232,y-20,cn,30,fg,limit=338)
        label(232,y+21,en,24,soft,limit=338)
        for j,num in enumerate(values):
            x=592+336*j
            draw.rectangle((x,y-9,x+172,y+9),fill=rule)
            length=round(172*num/32)
            if length:
                draw.rounded_rectangle((x,y-9,x+length,y+9),radius=min(4,length//2),fill=blue)
                draw.rectangle((x,y-9,x+min(4,length),y+9),fill=blue)
            label(x+230,y-2,str(num),35,fg,'rm')
    draw.line((86,932,1834,932),fill=rule,width=2)
    label(87,971,'柱长表示切换后尚未触地的次数，满格为 32 次。所有版本都用原版八手势接笔。',29)
    label(87,1016,'Bar length counts drops still off the floor after the switch, out of 32. All trials start with the original eight-pose catch.',24,soft)
    image.save(root/'matched_4to8_v2.png')
    print(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?',default=Path('results'))
    build(parser.parse_args().root)
