"""Side-on replay of one matched C drop. The world vertical is the
screen vertical. 5 ms solver samples are interpolated only for display.
"""
from film import *
from slot_probe import slot
from unittest.mock import patch
from copy import copy
import csv,mujoco,sixscreen as sc
NAME='Dex5S-eighth-slot-v2'
def create():
    with (sc.OUT/'lift.csv').open() as f:
        data={(int(r['seed']),int(r['mask'])):r for r in csv.DictReader(f)}
    def height(s,m,t):return float(data[s,m]['mm_'+str(t)])
    # Representative, selected after observing the data, never another trial.
    seeds=sorted({s for s,k in data})
    lag=lambda s:int(data[s,0]['first130'])-int(data[s,31]['first130'])
    seed=min([s for s in seeds if lag(s)==15],key=lambda s:abs(height(s,31,120)-127.50)+abs(height(s,0,120)-119.65))
    m,d,fr,k,cut,pre=sc.prefix(seed)
    tracks=[]
    for mask in [31,0]:
        state=copy(d)
        tr=Trace.__new__(Trace)
        tr.pos=np.empty((64,25,3))
        tr.q=np.empty((64,25,4))
        orig=mujoco.mj_step
        counter=[0]
        def step(model,obj):
            orig(model,obj)
            i=counter[0]
            tr.pos[i]=obj.xpos
            tr.q[i]=obj.xquat
            counter[0]+=1
        with patch.object(mujoco,'mj_step',step):
            sc.advance(m,state,fr,slot(mask)[:16],np.empty((64,7)))
        assert all(abs(tr.pos[i,24,2]*1000-height(seed,mask,i*5))<1.e-8 for i in range(61))
        tracks.append(tr)
    print(seed,[(height(seed,m,120),data[seed,m]['first130']) for m in [31,0]],flush=True)
    return seed,tracks

def render(stage,seed,tracks,ms,still):
    im=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(im)
    for i,tr in enumerate(tracks):
        x=i*960;cx=x+480
        col=TEAL if i==0 else GOLD
        time=ms/1000
        tile=stage.draw(tr,time,6,speed=.03)
        im.paste(tile,(x,153))
        cn(d,cx,46,['第八个手势','继续保持第七个手势'][i],40,FG,'mm')
        label(d,cx,104,['Pose 8','Hold pose 7'][i],30,SOFT,'mm')
        d.rounded_rectangle((cx-57,141,cx+57,148),3,fill=col)
        p=tr.pos[ms//5,24]*(1-(ms%5)/5)+tr.pos[ms//5+1,24]*((ms%5)/5)
        projection=stage.V@np.r_[p,1.]
        u=x+480*(projection[0]+1)
        v=153+367*(1-projection[1])
        ref=153+367*(1-(stage.V@np.array([0.,0.,.13,1.]))[1])
        for k in range(42,915,23):
            d.line((x+k,ref,x+k+12,ref),fill='#cadbe3',width=2)
        d.ellipse((u-11,v-11,u+11,v+11),fill=col,outline=BG,width=4)
        label(d,x+49,ref-31,'130 mm',26,FG,face='Mono-Bold')
        cn(d,cx-236,922,'笔心高度',30,SOFT,'mm')
        label(d,cx-147,923,'/  Center height',28,SOFT)
        label(d,cx+305,920,f'{p[2]*1000:.1f} mm',39,col,'rm','Mono-Bold')
    d.line((960,23,960,958),fill='#496171',width=2)
    cn(d,61,1020,'物理仿真',28,SOFT)
    label(d,190,1020,'/  Physics simulation',25,SOFT)
    if still:
        cn(d,865,1019,'第八拍结束',30,FG,'rm')
        label(d,875,1020,'/  End of slot 8',26)
        label(d,1247,1020,'120 ms',34,FG,'rm','Mono-Bold')
    else:label(d,960,1020,f'{ms} ms',37,FG,'mm','Mono-Bold')
    label(d,1852,1020,f'#{seed}    /    '+('0×' if still else '0.03×'),30,SOFT,'rm','Mono')
    return im

def main():
    seed,tracks=create()
    s=Stage(960,734)
    s.setview((.87,.47,0),(-.092,0,.114),.234)
    args=[ff.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','1920x1080','-framerate','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
          '-c:v','libx264','-threads','4','-crf','16','-preset','fast','-g','60','-colorspace','bt709',
          '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4']
    enc=subprocess.Popen(args,stdin=subprocess.PIPE)
    sheet=Image.new('RGB',(1280,1080))
    picks=[0,80,130,195,240,330]
    for j in range(360):
        if j<=120 or j>=180:
            im=render(s,seed,tracks,j if j<=120 else j-60,j==120)
        enc.stdin.write(im.tobytes())
        if j in picks:
            k=picks.index(j)
            sheet.paste(im.resize((640,360),Image.Resampling.LANCZOS),(640*(k%2),360*(k//2)))
    enc.stdin.close()
    assert enc.wait()==0
    sheet.save(NAME+'-sheet.jpg',quality=95)
if __name__=='__main__':main()
