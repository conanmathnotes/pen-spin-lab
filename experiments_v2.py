"""Short silent experiment cut. All clocks refer to recorded MuJoCo states."""
from film import *
from PIL import ImageChops
import csv
from functools import lru_cache

NAME="Dex5S-experiments-v2"
A=845233
with open("results/kick.csv") as f:
    allk=list(csv.DictReader(f))
with open("results/paired.csv") as f:
    allp=list(csv.DictReader(f))
row=next(r for r in allk if int(r['seed'])==A and float(r['speed_mps'])==.1)
def rate(dv):
    tests=[r for r in allk if float(r['speed_mps'])==dv and int(r['baseline_pass'])]
    return sum(int(r['passed']) for r in tests),len(tests)
assert rate(.1)==(111,111) and rate(.5)==(108,111)
assert sum(float(r['mm_50'])<=8 and float(r['deg_50'])<=5 for r in allk
    if r['mm_50'] and float(r['speed_mps'])==.1)==54
for mode,n in [('baseline',111),('swapped',43)]:
    assert sum(int(r['passed']) for r in allp if r['mode']==mode)==n
tracks={k:Trace(k) for k in [*AUDIT,"light_ctrl","light_push"]}
s=Stage(960,856)
colors=[TEAL,GOLD]
def text2(d,x,y,zh,en,size=40,sz=31,c=FG,anchor='lm'):
    cn(d,x,y,zh,size,c,anchor)
    label(d,x,y+size+7,en,sz,SOFT,anchor)
def slate():
    im=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((95,83,102,120),3,fill=GOLD)
    label(d,128,102,'Dex5-S',33,FG,face='-Bold')
    cn(d,295,101,'物理仿真',29,SOFT)
    label(d,427,102,'/  Physics simulation',27,SOFT)
    return im,d
def plate(d,y,top,bottom,data,color=TEAL):
    cn(d,100,y,top,42)
    label(d,102,y+55,bottom,31,SOFT)
    label(d,920,y+22,data,54,color,'rm','Mono-Bold')
def header(d,zh,en):
    text2(d,95,248,zh,en,58,35)
    d.line((100,409,926,409),fill='#3c5260',width=2)
def mark(d,xy,r,c):
    x,y=xy
    d.ellipse((x-r,y-r,x+r,y+r),fill=c,outline=BG,width=3)
def project(track,t):
    pose=np.frombuffer(track.at(t),'f4').reshape(25,4,4)[24].T
    p=pose[:3,3]
    v=.115*pose[:3,0]
    xyz=np.array([p-v,p,p+v])
    return (xyz@s.V[:2,:3].T+s.V[:2,3])*np.array([480,-428])+[480,428]

def axis(im,tr,t,col,w=6):
    pts=[tuple(v) for v in project(tr,t)]
    d=ImageDraw.Draw(im)
    d.line(pts,fill=BG,width=w+4)
    d.line(pts,fill=col,width=w)
    for p in pts:mark(d,p,10,col)
    mark(d,pts[1],14,col)

def light(i):
    first=i<180
    speed=.4 if first else .2
    t=9+i/30*speed if first else 57.1+(i-180)/30*speed
    im=Image.new('RGB',(W,H),BG)
    dr=ImageDraw.Draw(im)
    s.setview((.02,.36,2.4),(-.098,0,.133),.345)
    for j,key in enumerate(('light_ctrl','light_push')):
        tile=s.draw(tracks[key],t,8,speed)
        if not first:axis(tile,tracks[key],t,colors[j])
        im.paste(tile,(960*j,127))
        x=480+960*j
        desc=[('不额外横推','No added push'),('第 10 秒轻推一次','One gentle push at 10 s')][j]
        text2(dr,x,39,*desc,39,30,FG,'mm')
        dr.rectangle((x-50,121,x+50,126),fill=colors[j])
        if j and first and t>=10:label(dr,1006,179,'+0.10 m/s',32,GOLD,face='Mono-Bold')
    dr.line((959,16,959,978),fill='#475865',width=2)
    cn(dr,55,1030,'物理仿真',29,SOFT)
    label(dr,190,1031,'/  Physics simulation',26,SOFT)
    label(dr,960,1030,f't = {t:05.2f} s',37,FG,'mm','Mono')
    label(dr,1862,1030,f'#{A}    /    {speed:.2f}×',32,SOFT,'rm','Mono')
    return im

def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)
@lru_cache(None)
def feather():
    v,u=np.ogrid[:856,:960]
    r=np.maximum((u-480)**2/480**2,(v-428)**2/428**2)
    return Image.fromarray((255*smooth((1-r)/.49)).astype('uint8'))
def right(im,tr,t,view=(.24,.65,1.4),height=.386):
    s.setview(view,(-.094,0,.123),height)
    tile=s.draw(tracks[tr],t,12,.30 if tr=='light_push' else 1.)
    im.paste(tile,(956,112),feather())

def sample(i):
    im,d=slate()
    header(d,'第 58.1 秒，两支笔都在转','Both pens are spinning at 58.1 s')
    s.setview((.02,.36,2.4),(-.098,0,.133),.345)
    a,b=tracks['light_ctrl'],tracks['light_push']
    tile=s.draw(a,58.1,8,0.)
    tile=Image.blend(tile,Image.new('RGB',tile.size,BG),.46)
    axis(tile,a,58.1,TEAL,8)
    both=tile.copy()
    axis(both,b,58.1,GOLD,8)
    tile=Image.blend(tile,both,float(smooth((i-7)/23)))
    im.paste(tile,(956,112),feather())
    plate(d,529,'笔心相距','Center separation',f"{float(row['mm_50']):.1f} mm")
    plate(d,706,'笔轴夹角','Angle between axes',f"{float(row['deg_50']):.1f}°",GOLD)
    for j,(zh,en) in enumerate([('未推','No push'),('轻推','Gentle push')]):
        x=107+j*374
        mark(d,(x,941),12,colors[j])
        cn(d,x+27,940,zh,32)
        label(d,x+109,941,en,29,SOFT)
    return im
def montage(i):
    if i<150:
        im,d=slate()
        right(im,'main',i/30,(.4,.50,2.1),.416)
        text2(d,96,390,'只看一眼，','One look at the falling pen.',78,38)
        text2(d,96,615,'能转满一分钟吗？','Can it keep spinning for a minute?',72,38)
        return im
    if i<402:return frame_pair(s,tracks,i-150)
    if i<570:
        im,d=slate()
        right(im,'main',2.1+(i-402)/30)
        header(d,'同样落笔，多少次过关？','Same 128 drops. How many passed?')
        plate(d,514,'读数匹配','Matched readings','111 / 128')
        plate(d,693,'读数错配','Mismatched readings','43 / 128',GOLD)
        text2(d,102,877,'碰到笔，60 秒不落地，至少 10 个有效净圈','Touch the pen, keep it off the floor for 60 s',37,31)
        label(d,102,962,'and reach at least 10 effective turns.',31,SOFT)
        return im
    if i<778:return frame_pair(s,tracks,i-570+252)
    if i<950:
        im,d=slate()
        right(im,'normal',10.77+(i-778)/30)
        header(d,'刚才掉笔的是少数','Only a few trials failed after the push')
        plate(d,513,'横推后仍通过','Still passed','108 / 111')
        plate(d,690,'横推后失败','Failed after the push','3 / 111',GOLD)
        text2(d,102,891,'原本通过的 111 次，横向速度增加 0.50 m/s','111 initial successes. Sideways push of Δv = 0.50 m/s.',35,30)
        return im
    if i<1280:return light(i-950)
    if i<1460:return sample(i-1280)
    if i<1640:
        im,d=slate()
        right(im,'light_push',58.1+(i-1460)/100,(.02,.36,2.4),.37)
        header(d,'还能转，位置也一样吗？','Still spinning, but in the same place?')
        plate(d,514,'轻推后仍通过','Still passed after a gentle push','111 / 111')
        plate(d,691,'两项都接近','Close in both measures','54 / 111',GOLD)
        text2(d,102,880,'58.1 s   ·   笔心距离 ≤ 8 mm，笔轴夹角 ≤ 5°','At 58.1 s, centers within 8 mm and axes within 5°',33,29)
        return im
    im,d=slate()
    right(im,'main',53+(i-1640)/30,(.4,.5,2.1),.354)
    for y,zh,en,who,english in [
        (316,'灵巧手模型','Hand model','宇树科技','Unitree Robotics'),
        (532,'转笔程序','Controller','翁家翌','Jiayi Weng'),
        (748,'实验与动画','Tests and animation','Conan 的数学笔记',"Conan's Math Notes")]:
        text2(d,100,y,zh,en,39,28,SOFT)
        text2(d,486,y-5,who,english,50,32,FG)
    d.line((100,448,918,448),fill='#3c5260',width=2)
    d.line((100,664,918,664),fill='#3c5260',width=2)
    return im

LENGTH=1850
check=[0,115,256,390,451,745,830,1048,1217,1349,1533,1800]
def build(test):
    if not test:
        enc=subprocess.Popen([ff.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo',
           '-pix_fmt','rgb24','-s','1920x1080','-framerate','30','-i','-','-an','-vf',
           'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-threads','10',
           '-preset','fast','-crf','16','-g','60','-colorspace','bt709','-color_trc','bt709',
           '-color_primaries','bt709','-movflags','+faststart',NAME+'.mp4'],stdin=subprocess.PIPE)
    sheet=Image.new("RGB",(1152,1944))
    for i in (check if test else range(LENGTH)):
        frame=montage(i)
        if i in check:
            n=check.index(i)
            sheet.paste(frame.resize((576,324),Image.Resampling.LANCZOS),((n%2)*576,(n//2)*324))
        if not test:enc.stdin.write(frame.tobytes())
    if not test:
        enc.stdin.close()
        assert enc.wait()==0
    sheet.save('experiments-sheet.jpg',quality=93)
if __name__=='__main__':build('--test' in sys.argv)
