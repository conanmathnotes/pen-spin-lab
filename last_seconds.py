"""The late fall and the last seconds of one full hour. No looping or audio."""
from film import *
import json
from pathlib import Path

NAME='Dex5S-hour-v1'
tests=json.loads(Path('results/endings.json').read_text())
clips=[Trace('end'+str(r['seed'])) for r in tests]
assert tests[0]['floor']==326.49 and tests[1]['stop']==3600
stage=Stage(1112,918)

def frame(i):
    k=int(i>=150)
    clip,trial=clips[k],tests[k]
    t=(i+1-150*k)/30
    clock=t+trial['begin']
    canvas=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(canvas)
    stage.setview((.24,.75,2.2),(-.094,0,.135),.355)
    canvas.paste(stage.draw(clip,t,10,1.),(808,78))
    col=[GOLD,TEAL][k]
    d.rectangle((80,88,87,135),fill=col)
    label(d,113,110,'Dex5-S',37,FG,face='-Bold')
    cn(d,306,111,'物理仿真',29,SOFT)
    label(d,444,112,'/  Physics simulation',26,SOFT)
    late=not k and trial['seed']==845296
    cn(d,76,274,('快到一小时了' if late else '转过一分钟以后') if not k else '转满一小时的最后八秒',54)
    label(d,82,339,('Almost an hour' if late else 'Beyond the first minute') if not k else 'The final eight seconds of one hour',32,SOFT)
    v=round(t*200)
    sec=round(clock*100)
    mins,rem=divmod(sec,6000)
    label(d,78,501,f'{mins:02d}:{rem//100:02d}.{rem%100:02d}',96,col,'lm','Mono-Bold')
    cn(d,81,593,'仿真时间',31,SOFT)
    label(d,226,594,'/  Simulation time',29,SOFT)
    d.line((82,670,730,670),fill='#405566',width=2)
    label(d,80,771,f'{clip.score[v]:.2f}',69,FG,'lm','Mono-Bold')
    cn(d,81,852,'有效净圈',30,SOFT)
    label(d,226,853,'/  Effective turns',28,SOFT)
    label(d,80,997,f"#{trial['seed']}    /    1×",31,SOFT,'lm','Mono')
    if not k and clock>=trial['floor']:
        cn(d,1364,956,'笔触地，距一小时还差 30.08 秒' if late else '笔在 326.49 秒触地',39,GOLD,'mm')
        label(d,1364,1013,'Floor contact, 30.08 s short of an hour' if late else 'Floor contact at 326.49 s',29,FG,'mm')
    else:
        meter(d,1221,1016,clip.ids[int(t*50+1e-6)])
    return canvas

def build(test):
    picks=[0,57,95,104,115,145,150,272,366,389]
    sheet=Image.new('RGB',(1024,1440))
    if not test:
        cmd=[ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1920x1080','-framerate','30','-i','-','-an',
             '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
             '-threads','5','-crf','16','-preset','fast','-g','60','-colorspace','bt709',
             '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4']
        enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i in picks if test else range(390):
        im=frame(i)
        if i in picks:
            n=picks.index(i)
            sheet.paste(im.resize((512,288),Image.Resampling.LANCZOS),((n%2)*512,(n//2)*288))
        if not test:enc.stdin.write(im.tobytes())
    if not test:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save(NAME+'-sheet.jpg',quality=95)
if __name__=='__main__':build('--check' in sys.argv)
