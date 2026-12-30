"""Silent 30 fps visual comparison. Uses both complete trajectories from phase_pair.py."""
from film import *
from pathlib import Path
import json

NAME="Dex5S-one-tick-v1"
audit=json.loads(Path("results/phase_pair.json").read_text())
left,right=audit['trials']
clips=[Trace("phase36"),Trace("phase37")]
assert [r['change'] for r in audit['trials']]==[.12,.10]
assert left['floor']==.97 and left['seed']==right['seed']==845239
s=Stage(960,808)
def pair(d,x,y,zh,en,size=39,small=28,c=FG,anchor="mm"):
    cn(d,x,y,zh,size,c,anchor)
    label(d,x,y+size+6,en,small,SOFT,anchor)
def frame(i):
    im=Image.new("RGB",(1920,1080),BG)
    d=ImageDraw.Draw(im)
    first=i<240
    t=(i+1)*.005 if first else 57+(i-239)/30
    if first:
        s.setview((.14,.48,2.3),(-.095,-.007,.173),.403)
        for j,(tr,x,col) in enumerate(zip(clips,[480,1440],[GOLD,TEAL])):
            tile=s.draw(tr,t,8,.15)
            im.paste(tile,(j*960,133))
            ms=120-j*20
            pair(d,x,44,f'第 {36+j} 格   ·   {ms} 毫秒时换手势',f'Start {36+j}   /   First switch at {ms} ms',39,28)
            d.rectangle((x-54,124,x+54,130),fill=col)
            # A shared clock makes a 20 ms difference visible at 0.15x speed.
            meter(d,x-141,955,tr.ids[int(round(t*200))//4])
        d.line((959,28,959,984),fill='#405566',width=2)
        label(d,960,1024,f'{round(t*1000):4d} ms',40,FG,'mm','Mono-Bold')
        label(d,1848,1025,'#845239   /   0.15×',32,SOFT,'rm','Mono')
    else:
        s.setview((.33,.5,2.1),(-.095,0,.132),.313)
        im.paste(s.draw(clips[1],t,10,1.),(960,133))
        pair(d,1440,44,'第 37 格   ·   最后三秒','Start 37   /   Final three seconds',39,28)
        d.rectangle((1386,124,1494,130),fill=TEAL)
        pair(d,90,190,'同一次落笔，首次切换的时间差','Same drop, first switch offset by',39,30,FG,'lm')
        label(d,86,354,'20 ms',104,FG,'lm','-Bold')
        d.line((90,475,871,475),fill='#445966',width=2)
        pair(d,91,577,'第 36 格   ·   笔触地','Start 36   /   Floor contact',39,28,FG,'lm')
        label(d,871,600,'0.97 s',50,GOLD,'rm','Mono-Bold')
        pair(d,91,769,'第 37 格   ·   有效净圈','Start 37   /   Effective turns',39,28,FG,'lm')
        label(d,871,792,f'{clips[1].score[round(t*200)]:.2f}',50,TEAL,'rm','Mono-Bold')
        d.line((959,65,959,975),fill='#405566',width=2)
        label(d,1440,1025,f'{t:05.2f} s    /    1×',36,FG,'mm','Mono')
    cn(d,68,1023,'物理仿真',29,SOFT)
    label(d,202,1025,'/  Physics simulation',26,SOFT)
    return im
def build(test):
    picks=[0,20,53,68,104,160,193,225,240,329]
    sheet=Image.new('RGB',(1152,1620))
    if not test:
        cmd=[ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1920x1080','-framerate','30','-i','-','-an',
             '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
             '-threads','5','-crf','16','-preset','fast','-g','60','-colorspace','bt709',
             '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4']
        encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i in picks if test else range(330):
        image=frame(i)
        if i in picks:
            k=picks.index(i)
            sheet.paste(image.resize((576,324),Image.Resampling.LANCZOS),((k%2)*576,(k//2)*324))
        if not test:encoder.stdin.write(image.tobytes())
    if not test:
        encoder.stdin.close()
        assert encoder.wait()==0
    sheet.save(NAME+('-proof' if test else '-sheet')+'.jpg',quality=93)
if __name__=='__main__':build('--check' in sys.argv)
