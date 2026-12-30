"""Selected comparisons from two matched drops. Motion comes only from pose_clips."""
from film import *
from pose_clips import CUTS,A,B
import json,hashlib
from pathlib import Path
NAME='Dex5S-876-v2'
audit={(v['seed'],v['poses']):v for v in json.loads(Path('results/pose_clips.json').read_text())}
stage=Stage(640,710)
stage.setview((.14,.50,2.25),(-.096,0,.13),.365)
COLS=(TEAL,'#8dbbff',GOLD)
class Window(Trace):
    def at(self,t):
        return super().at(min(t,(len(self.pos)-2)/200))
tracks={}
for (seed,n),item in audit.items():
    if not item['segments']:continue
    file=Path(item['source'])
    assert hashlib.sha256(file.read_bytes()).hexdigest()==item['motion_sha']
    with np.load(file) as z:
        for index,a,b in item['segments']:
            tr=Window.__new__(Window)
            tr.pos,tr.q=z[f'pos{index}'],z[f'rot{index}']
            tracks[index,n]=tr
def clock(t):
    n=round(t*100)
    return f'{n//6000:02d}:{n//100%60:02d}.{n%100:02d}'
def hit_time(t):
    n=round(t*1000)
    return f'{n//60000:02d}:{n//1000%60:02d}.{n%1000:03d}'
def pair(d,x,y,zh,en,s=34,t=26,col=FG):
    cn(d,x,y,zh,s,col,'mm')
    label(d,x,y+s+6,en,t,SOFT,'mm')
def frame(index,j):
    seed,a,b=CUTS[index]
    elapsed=(j+1)/30
    t=a+elapsed
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    cn(d,63,61,'物理仿真',31,SOFT)
    label(d,211,63,'/  Physics simulation',26,SOFT)
    label(d,960,63,clock(t),46,FG,'mm','Mono-Bold')
    label(d,1850,64,f'#{seed}    /    1×',31,FG,'rm','Mono')
    if index==3:
        cn(d,1144,62,'另一次落笔',26,TEAL)
        label(d,1285,64,'/  New drop',23,SOFT)
    for i,n in enumerate([8,7,6]):
        cx=320+i*640
        rec=audit[seed,n]
        hit=rec['first_floor']
        pair(d,cx,148,[ '八手势','七手势','六手势 A'][i],['8 poses','7 poses','6 poses A'][i],40,27)
        d.rounded_rectangle((cx-54,223,cx+54,230),3,fill=COLS[i])
        if (index,n) in tracks:
            tile=stage.draw(tracks[index,n],elapsed,8,1.)
            im.paste(tile,(640*i,239))
        else:
            assert hit and hit<a
            pair(d,cx,530,'已触地','Floor contact',43,32)
            label(d,cx,680,hit_time(hit),54,SOFT,'mm','Mono-Bold')
        if hit and t>=hit:
            if (index,n) in tracks:
                pair(d,cx,987,'触地  '+hit_time(hit),'Floor contact at '+hit_time(hit),31,24,GOLD)
        elif t<rec['cut_s']:
            pair(d,cx,987,'八手势接笔','Eight-pose catch',30,24)
        elif index==4:
            pair(d,cx,987,'切换后计时  '+clock(t-rec['cut_s']),
                 'Since switch   '+clock(t-rec['cut_s']),29,24,TEAL)
        else:
            # Highlight the command currently issued, including the repeated slots.
            x0=cx-157
            q=int(np.floor((t-rec['cut_s'])*50+1.e-8))%48
            pos=(q//6+7)%8
            group=([0,1,2,3,4,5,6,7],[0,1,2,3,4,5,6,6],[0,1,2,3,3,5,6,6])[i]
            for start in sorted(set(group)):
                lo=group.index(start)
                hi=lo+group.count(start)
                d.rounded_rectangle((x0+40*lo,990,x0+40*hi-6,1008),4,fill=COLS[i] if group[pos]==start else '#4a616f')
    for x in (639,1279):d.line((x,114,x,1040),fill='#4e6270',width=2)
    return im

def build(test):
    total=sum((b-a)*30 for s,a,b in CUTS)
    assert total==720
    if not test:
        args=[ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s','1920x1080','-framerate','30','-i','-','-an',
              '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
              '-c:v','libx264','-threads','4','-crf','16','-preset','fast','-g','60',
              '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4']
        enc=subprocess.Popen(args,stdin=subprocess.PIPE)
    sheet=Image.new('RGB',(1152,1620))
    for ix,(seed,a,b) in enumerate(CUTS):
        count=30*(b-a)
        picks=[[19,107],[69,119],[39,96],[30,130],[15,119]][ix]
        for j in picks if test else range(count):
            im=frame(ix,j)
            if j in picks:sheet.paste(im.resize((576,324),Image.Resampling.LANCZOS),(576*picks.index(j),ix*324))
            if not test:enc.stdin.write(im.tobytes())
        print('segment',ix,flush=True)
    if not test:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save(NAME+('-proof' if test else '-sheet')+'.jpg',quality=94)
if __name__=='__main__':build('--check' in sys.argv)
