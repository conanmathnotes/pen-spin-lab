"""Bilingual silent comparison from the first eligible trial. Run after capture.py.
The split-screen data are from MuJoCo steps, positions and orientations are never
hand animated. Keep the reference positions and model assets local.
"""
from unittest.mock import patch
from pathlib import Path
import csv, json, subprocess, sys
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg as ff
from stability import sc, mj, initial, sha, ROOT
from stability_feedback import execute
from film import Stage, Trace, cn, label, TEAL, FG, SOFT, GOLD, BG

NAME='Dex5S-feedback-v1'
PICKS=(4,60,107,109,121,144,168,199,223,250,274,275,276,292,329,392)
N=408
def capture():
    with (ROOT/'feedback.csv').open() as f:rows=list(csv.DictReader(f))
    chosen=min(int(r['seed']) for r in rows)
    assert chosen==9142700
    actual=mj.mj_step
    pos=[];rot=[]
    def grab(m,d):
        actual(m,d)
        pos.append(d.xpos.copy())
        rot.append(d.xquat.copy())
    sc.prefix.cache_clear()
    with patch.object(mj,'mj_step',grab):
        m,d,fr,inf=initial(chosen)
    assert inf['ready']==1 and len(pos)==round(200*inf['cut_s'])
    prepos=pos[-500:]
    prerot=rot[-500:]
    refpath,ref,base,_=execute(m,d,fr,0,'normal',0.)
    out=dict(seed=chosen,offset_s=inf['cut_s'],pose=8,kick_x=.10,reference=base['motion_sha'])
    traces=[]
    for mode in ['normal','noPD']:
        pos.clear();rot.clear()
        with patch.object(mj,'mj_step',grab):
            path,_,obs,err=execute(m,d,fr,0,mode,.10,ref)
        row=next(r for r in rows if (int(r['seed']),r['mode'],r['pose'],float(r['kick']))==(chosen,mode,'8',.10))
        assert row['motion_sha']==obs['motion_sha'] and row['nominal_hash']==base['motion_sha']
        assert str(obs['floor_s'])==row['floor_s'] and len(pos)>282
        q=np.array(prerot+rot)
        x=np.array(prepos+pos)
        np.testing.assert_allclose(x[500:,24],path[:-1,:3],atol=1e-10)
        tr=SimpleNamespace(pos=x,q=q)
        tr.at=Trace.at.__get__(tr)
        traces.append(tr)
        group=[r for r in rows if r['mode']==mode and float(r['kick'])!=0.]
        out[mode]=dict(**obs,force_error=err,n=len(group),passes=sum(int(r['active']) for r in group))
    assert out['noPD']['floor_s']==1.4 and out['normal']['active']==1
    assert np.array_equal(traces[0].pos[:501],traces[1].pos[:501])
    (ROOT/'movie.json').write_text(json.dumps(out,indent=2)+'\n')
    return traces,out

def clock(i):
    if i<60:return -2.4+i/30,1.
    if i<324:return (i-108)/120,.25
    return 1.8+(i-324)/30,1.

def frame(i,s,traces,data):
    t,v=clock(i)
    img=Image.new('RGB',(1920,1080),BG)
    dr=ImageDraw.Draw(img)
    for j,(tr,mode) in enumerate(zip(traces,['normal','noPD'])):
        x=j*960
        cx=x+480
        col=(TEAL,GOLD)[j]
        text=('关节实时调节力矩','重放未拨笔时的力矩')[j]
        en=('Live joint feedback','Unperturbed torque replay')[j]
        cn(dr,cx,45,text,45,FG,'mm')
        label(dr,cx,99,en,32,SOFT,'mm')
        if j==1 and t>=1.4:
            if not hasattr(s,'still'):
                s.still=s.draw(tr,3.90,8,0.)
            tile=s.still
        else:
            tile=s.draw(tr,2.50+t,8,v)
        img.paste(tile,(x,134))
        dr.rectangle((cx-100,126,cx+100,133),fill=col)
        def pixel(p):
            a=s.V@np.r_[p,1.]
            return np.array([cx+480*a[0],531-397*a[1]])
        if 0<=t<.18:
            # World +X projected through the same orthographic camera as the pen.
            anchor=tr.pos[500,24]
            uv=pixel(anchor)
            axis=pixel(anchor+[.05,0,0])-uv
            axis/=np.linalg.norm(axis)
            side=np.array([-axis[1],axis[0]])
            tip=uv-32*axis
            color=tuple(int(v) for v in (np.array([110,238,214])*min(1,(.18-t)/.045)))
            dr.line([tuple(tip-142*axis),tuple(tip-19*axis)],fill=color,width=9)
            dr.polygon([tuple(tip),tuple(tip-30*axis+17*side),tuple(tip-30*axis-17*side)],fill=color)
        if j==1 and t>=1.4:
            u=sc.assets()[-1].axis(tr.q[780,24])
            pt=tr.pos[780,24]-np.sign(u[2])*.115*u
            px,py=pixel(pt)
            dr.ellipse((px-35,py-35,px+35,py+35),outline=GOLD,width=4)
            dr.rounded_rectangle((1000,159,1550,228),14,fill=BG)
            cn(dr,1020,190,'触地定格',32,GOLD)
            label(dr,1165,193,'/  Floor contact    1.40 s',28,GOLD)
        if i>=324:
            r=data[mode]
            cn(dr,cx-355,993,'通过十秒测试',34)
            label(dr,cx-354,1033,'Passed 10 s test',27,SOFT)
            label(dr,cx+354,1010,f"{r['passes']} / {r['n']}",52,col,'rm','Mono-Bold')
    dr.line((959,26,959,938 if i<324 else 1060),fill='#435264',width=2)
    if i<324:
        cn(dr,48,984,'物理仿真',31,SOFT)
        label(dr,48,1028,'Physics simulation',26,SOFT)
        if i<60:
            zh,en='转稳后，复制同一状态','Same initial state on both sides'
        elif i<108:
            zh,en='即将同时横拨两支笔','Same sideways push in a moment'
        else:
            zh,en='两支笔同时横拨一次','One push each    /    Δv = 0.10 m/s'
        cn(dr,960,977,zh,39,FG if i<108 else TEAL,'mm')
        label(dr,960,1029,en,31,FG,'mm')
        label(dr,1866,982,f'{t:+.3f} s',37,FG,'rm','Mono-Bold')
        label(dr,1866,1029,'1×' if v==1 else '0.25×',29,SOFT,'rm')
    return img

def render(test):
    traces,data=capture()
    s=Stage(960,794)
    s.setview((.15,-1.,.86),(-.092,0,.109),.335)
    sheet=Image.new('RGB',(1920,1080))
    if not test:
        args=[ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s','1920x1080','-framerate','30','-i','-','-an',
              '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
              '-crf','16','-preset','fast','-threads','5','-g','60','-colorspace','bt709',
              '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4']
        enc=subprocess.Popen(args,stdin=subprocess.PIPE)
    for i in PICKS if test else range(N):
        im=frame(i,s,traces,data)
        if i in PICKS:
            j=PICKS.index(i)
            sheet.paste(im.resize((480,270),Image.Resampling.LANCZOS),((j%4)*480,(j//4)*270))
        if not test:enc.stdin.write(im.tobytes())
    if not test:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save(NAME+('-proof' if test else '-sheet')+'.jpg',quality=94)
if __name__=='__main__':render('--check' in sys.argv)
