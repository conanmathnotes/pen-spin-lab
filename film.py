"""Real time and synchronised slow-motion views. Requires capture.py outputs."""
from functools import lru_cache
from PIL import ImageDraw, ImageFont
from studio import *
import imageio_ffmpeg as ff
import subprocess
import time
import sys
import json

FPS=30
W,H=1920,1080
FG='#f0f5f9'
SOFT='#b8cad7'
GOLD='#ff9b4e'
TEAL='#6be3cf'
BG='#101a24'
AUDIT=json.loads(Path('asset-audit.json').read_text())['trials']

@lru_cache(None)
def font(size,face):
    if face=='zh':
        return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',size,index=2)
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+face+'.ttf',size)
def label(draw,x,y,text,size,color=FG,anchor='lm',face=''):
    draw.text((x,y),text,font=font(size,face),anchor=anchor,fill=color)
def cn(draw,x,y,text,size,color=FG,anchor='lm'):
    label(draw,x,y,text,size,color,anchor,'zh')
def meter(d,x,y,phase):
    for i in range(8):
        d.rounded_rectangle((x+i*36,y,x+i*36+28,y+10),3,fill=GOLD if phase==i else '#526572')
def frame_main(stage,track,i):
    t=(i+1)/FPS
    # Cuts only: every shot is an unbroken sample of the same clock.
    if i<240:
        stage.setview((.40,.50,2.1),(-.092,0,.153),.343)
    elif i<630:
        stage.setview((.2,1.,1.2),(-.088,0,.126),.274)
    elif i<990:
        stage.setview((.3,.68,4.2),(-.091,0,.131),.307)
    elif i<1350:
        stage.setview((.15,1.,.7),(-.095,0,.117),.243)
    else:
        stage.setview((.4,.5,2.1),(-.092,0,.135),.309)
    img=stage.draw(track,t,samples=12)
    dr=ImageDraw.Draw(img)
    dr.rounded_rectangle((71,64,78,148),3,fill=GOLD)
    label(dr,100,85,'Dex5-S',49,FG,face='-Bold')
    cn(dr,101,137,'物理仿真',26,SOFT)
    label(dr,218,138,'/  Physics simulation',25,SOFT)
    label(dr,1848,88,f'{t:05.2f} s',44,FG,'rm','Mono')
    label(dr,1846,139,'1×   /   60 s',26,SOFT,'rm')
    # The score is a net area integral, not a raw count of wrist or motor cycles.
    score=track.score[round(t*200)]
    label(dr,70,924,f'{score:.2f}',63,FG,face='Mono-Bold')
    cn(dr,72,987,'有效净圈',29,SOFT)
    label(dr,205,989,'/  Effective turns',26,SOFT)
    cn(dr,1847,925,'手势',29,SOFT,'rm')
    label(dr,1772,926,'Pose',27,SOFT,'rm')
    meter(dr,1567,981,track.ids[min(2999,(i+1)*50//30)])
    dr.rectangle((0,H-5,round((i+1)*W/1800),H),fill=GOLD)
    return img

def frame_pair(stage,traces,i):
    first=i<252
    f=i if first else i-252
    speed=.25 if first else .20
    t=(0 if first else 9.38)+speed*f/FPS
    if first:
        stage.setview((.4,.5,2.1),(-.093,.016,.122),.411)
        names=['main','wrong']
        labels=[('本次落笔的读数','Matched reading'),('另一次落笔的读数','Mismatched reading')]
    else:
        stage.setview((.16,1.,.74),(-.075,-.004,.115),.351)
        names=['normal','push']
        labels=[('不额外横推','No added push'),('第 10 秒横推一次','One sideways push at 10 s')]
    img=Image.new('RGB',(W,H),BG)
    dr=ImageDraw.Draw(img)
    for j,name in enumerate(names):
        x=j*960
        tile=stage.draw(traces[name],t,samples=8,speed=speed)
        img.paste(tile,(x,127))
        cx=x+480
        color=TEAL if not j else GOLD
        cn(dr,cx,39,labels[j][0],39,FG,'mm')
        label(dr,cx,91,labels[j][1],30,SOFT,'mm')
        dr.rectangle((cx-50,121,cx+50,126),fill=color)
        if not first and j and 10<=t<AUDIT[name]['floor']:
            label(dr,x+42,179,'+0.50 m/s',32,GOLD,face='Mono-Bold')
        if j and t>=AUDIT[name]['floor']:
            cn(dr,x+37,181,'触地',32,GOLD)
            label(dr,x+118,182,'/  Floor contact',26,GOLD)
    dr.line((959,16,959,978),fill='#475865',width=2)
    cn(dr,55,1030,'物理仿真',29,SOFT)
    label(dr,190,1031,'/  Physics simulation',26,SOFT)
    label(dr,960,1030,f't = {t:05.2f} s',37,FG,'mm','Mono')
    label(dr,1862,1030,f'#{AUDIT[names[0]]["seed"]}    /    {speed:.2f}×',32,SOFT,'rm','Mono')
    return img

def encode(kind,stage,sources,frames,look):
    name='Dex5S-'+kind+'-v1'
    start=time.monotonic()
    if not look:
        cmd=[ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
             '-framerate','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
             '-c:v','libx264','-threads','10','-crf','16','-preset','fast','-g','60','-colorspace','bt709',
             '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',name+'.mp4']
        enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    samples=[0,22,238,241,630,1054,1421,1799] if kind=='60s' else [0,50,201,248,265,360,427,459]
    sheet=Image.new('RGB',(1280,1440))
    for i in (samples if look else range(frames)):
        img=frame_main(stage,sources['main'],i) if kind=='60s' else frame_pair(stage,sources,i)
        if i in samples:
            n=samples.index(i)
            sheet.paste(img.resize((640,360),Image.Resampling.LANCZOS),((n%2)*640,(n//2)*360))
        if not look:
            enc.stdin.write(img.tobytes())
            if i%300==0:print(kind,i,round(time.monotonic()-start,2),flush=True)
    if not look:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save(name+'-sheet.jpg',quality=93)
    print(name, 'finished',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    look='--check' in sys.argv
    sources={k:Trace(k) for k in AUDIT}
    if '--pair' not in sys.argv:
        encode('60s',Stage(W,H),sources,1800,look)
    if '--main' not in sys.argv:
        encode('compare',Stage(960,856),sources,460,look)
