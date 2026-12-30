"""Plot the first 300 ms of the actual same-state comparison."""
from pathlib import Path
import argparse,csv
from statistics import mean,median
from PIL import Image,ImageDraw
from hour_plot import font,FG,SOFT,BG,GRAY,colors

def make(folder):
    with (folder/'lift.csv').open() as f:
        source=list(csv.DictReader(f))
    data={k:{int(r['seed']):r for r in source if int(r['mask'])==mask} for k,mask in [(8,31),(7,0)]}
    assert len(data[8])==112 and data[8].keys()==data[7].keys()
    shift=[float(data[8][s]['mm_120'])-float(r['mm_120']) for s,r in data[7].items()]
    lag=[int(r['first130'])-int(data[8][s]['first130']) for s,r in data[7].items()]
    assert min(shift)>0
    series={k:[mean(float(r['mm_'+str(i)]) for r in g.values()) for i in range(0,301,5)] for k,g in data.items()}
    img=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(img)
    def txt(x,y,s,size,col=FG,align='lm'):
        opt=dict(font=font(size),anchor=align)
        a,b,c,e=d.textbbox((x,y),s,**opt)
        assert a>=0 and b>=0 and c<1920 and e<1080,(s,a,b,c,e)
        d.text((x,y),s,fill=col,**opt)
    txt(77,70,'第八个手势让笔提前抬起',53)
    txt(78,139,'The eighth pose lifts the pen earlier',32,SOFT)
    txt(1840,76,'112 次配对落笔',36,FG,'rm')
    txt(1840,135,'112 matched drops    /    MuJoCo',26,SOFT,'rm')
    d.line((76,191,1844,191),fill=GRAY,width=2)
    txt(78,242,'笔心平均高度  /  Mean pen center height (mm)',28)
    for k,xx in [(8,749),(7,1064)]:
        d.line((xx,243,xx+52,243),fill=colors[k],width=5)
        txt(xx+70,242,f'{k} 手势  /  {k} poses',25,colors[k])
    X=lambda ms:150+round(ms*3.8)
    Y=lambda mm:849-round((mm-110)*13.4)
    d.rectangle((X(0),Y(150),X(120),Y(110)),fill='#eef3f9')
    for mm in range(110,151,10):
        y=Y(mm)
        d.line((X(0),y,X(300),y),fill='#d5d9dd',width=2)
        txt(123,y,str(mm),26,SOFT,'rm')
    for ms in range(0,301,60):
        txt(X(ms),887,str(ms),26,FG if ms==120 else SOFT,'mm')
    d.line((X(120),Y(150),X(120),Y(110)),fill='#8492a2',width=2)
    txt(X(60),355,'第八拍',30,FG,'mm')
    txt(X(60),407,'Eighth slot',27,SOFT,'mm')
    for k,a in series.items():
        d.line([(X(i*5),Y(mm)) for i,mm in enumerate(a)],fill=colors[k],width=6,joint='curve')
        x=X(120);y=Y(a[24])
        d.ellipse((x-12,y-12,x+12,y+12),fill=colors[k],outline=BG,width=3)
        txt(x-26,y-25 if k==8 else y+34,f'{a[24]:.2f}',28,colors[k],'rm')
    txt(720,963,'从第八拍开始计时  /  Time from the start of the eighth slot (ms)',28,FG,'mm')
    d.line((1362,236,1362,971),fill=GRAY,width=2)
    x=1412
    txt(x,292,'第八拍结束时',32)
    txt(x,344,'At 120 ms',26,SOFT)
    txt(x,445,f'+{mean(shift):.2f} mm',55,colors[8])
    txt(x,526,'112 次笔心都更高',29)
    txt(x,572,'Higher on all 112 drops',25,SOFT)
    d.line((x,636,1844,636),fill=GRAY,width=2)
    txt(x,702,'笔心到达 130 mm',30)
    txt(x,751,'Reaching 130 mm',26,SOFT)
    txt(x,840,f'提前 {median(lag):.0f} ms',43,colors[8])
    txt(x,911,f'{median(lag):.0f} ms earlier',27,SOFT)
    txt(x,963,'配对中位数  /  Paired median',23,SOFT)
    img.save(folder/'lift_timing.png')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path,nargs='?',default=Path('results'))
    make(ap.parse_args().folder)
