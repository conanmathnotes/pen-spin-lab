"""Opening switch and final seconds of a reduced controller.
Use reduced_replay outputs. The two samples are explicitly separated by a cut.
"""
from film import *
import argparse,hashlib
from pathlib import Path

class Window(Trace):
    def at(self,t):
        return super().at(min(t,(len(self.pos)-2)/200))

def clock(s):
    x=int(round(100*s))
    return f'{x//6000:02}:{x//100%60:02}.{x%100:02}'

def draw(stage,track,j,info,method):
    tail=j>=150
    t=(j+1-(150 if tail else 0))/30
    post=t+info['tail_start'] if tail else t-1
    switch=post>=0
    im=stage.draw(track,t,12)
    d=ImageDraw.Draw(im)
    color=TEAL if switch else SOFT
    d.rounded_rectangle((72,69,80,155),4,fill=color)
    n=info['targets']
    cn(d,106,83,str(n)+' 种手势转笔' if switch else '八手势接笔',46,FG)
    label(d,106,140,(str(n)+'-pose spin' if switch else 'Eight-pose catch'),30,SOFT)
    label(d,1846,88,clock(abs(post)) if switch else '−'+clock(-post),53,FG,'rm','Mono-Bold')
    cn(d,1842,146,'切换后计时' if switch else '距离切换',26,SOFT,'rm')
    label(d,1687,146,'Since switch   /' if switch else 'To switch   /',25,SOFT,'rm')
    if tail:
        cn(d,73,222,'同一次落笔',29,GOLD)
        label(d,236,222,'/  Same drop',26,GOLD)
        cn(d,73,270,'最后七秒' if info['active'] else '触地前后',31,FG)
        label(d,215,270,'/  Final 7 s' if info['active'] else '/  Floor contact',27,FG)
    if switch:
        score=track.score[min(round(t*200),len(track.score)-1)]
        label(d,72,905,f'{score:,.2f}',56,FG,'lm','Mono-Bold')
        cn(d,74,970,'有效净圈',29,SOFT)
        label(d,204,970,'/  Effective turns',26,SOFT)
        # Rotate the strip at a slot boundary so a held pose crossing phase 0
        # appears only once. Repeated (nonadjacent) labels use the same number.
        pattern=np.asarray(info['layout'])
        shift=int(np.flatnonzero((pattern==0)&(np.roll(pattern,1)!=0))[0])
        now=(int(np.floor(post*50+1.e-7))-shift)%48
        ids=np.roll(pattern,-shift)
        bounds=list(np.flatnonzero(ids!=np.roll(ids,1)))+[48]
        cn(d,1320,895,'手势',30,SOFT)
        label(d,1394,895,'/  Pose',26,SOFT)
        label(d,1846,893,'960 ms',27,SOFT,'rm','Mono')
        if post<info['seconds'] or info['active']:
            for a,b in zip(bounds,bounds[1:]):
                lo=1320+11*a;hi=1320+11*b-5
                on=a<=now<b
                d.rounded_rectangle((lo,957,hi,975),4,fill=TEAL if on else '#526572')
                label(d,(lo+hi)/2,934,str(ids[a]+1),25,FG if on else SOFT,'mm','-Bold')
        else:
            cn(d,1320,955,'已触地',30,GOLD)
            label(d,1432,955,'/  Floor contact',26,GOLD)
    label(d,1847,222,f'#{info["seed"]}    /    1×',30,SOFT,'rm','Mono')
    cn(d,1846,271,'物理仿真',27,SOFT,'rm')
    label(d,1722,271,'Physics simulation   /',25,SOFT,'rm')
    return im

def build(stem,test):
    method=stem.removesuffix('_film').replace('_','-')
    info=json.loads(Path('results/'+stem+'.json').read_text())
    assert len(set(info['layout']))==info['targets']
    assert hashlib.sha256(Path(stem+'.npz').read_bytes()).hexdigest()==info['motion_sha']
    name='Dex5S-'+method+'-'+str(info['seed'])+'-v1'
    tracks=[]
    with np.load(stem+'.npz') as z:
        for i in [0,1]:
            tr=Window.__new__(Window)
            tr.pos,tr.q,tr.score=[z[v+str(i)] for v in ['pos','rot','score']]
            tracks.append(tr)
    stage=Stage(W,H)
    stage.setview((.18,.52,2.55),(-.092,.001,.138),.338)
    picks=[12,35,92,149,151,202,286,359]
    sheet=Image.new('RGB',(1280,1440))
    if not test:
        args=[ff.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s','1920x1080','-framerate','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
              '-c:v','libx264','-threads','4','-crf','16','-preset','fast','-g','60','-colorspace','bt709',
              '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',name+'.mp4']
        enc=subprocess.Popen(args,stdin=subprocess.PIPE)
    for j in picks if test else range(360):
        im=draw(stage,tracks[int(j>=150)],j,info,method)
        if j in picks:
            ix=picks.index(j)
            sheet.paste(im.resize((640,360),Image.Resampling.LANCZOS),(640*(ix%2),360*(ix//2)))
        if not test:enc.stdin.write(im.tobytes())
    if not test:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save(name+('-proof' if test else '-sheet')+'.jpg',quality=95)
    print(name,'done')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stem',required=True)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    build(a.stem,a.check)
