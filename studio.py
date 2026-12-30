"""GPU studio for the pen-spin experiment. Static cameras, true rigid-link poses."""
import numpy as np
import moderngl as gl
from pathlib import Path
from PIL import Image

VERT = """
#version 430
in vec3 p;
in vec3 normal;
in float body;
in float mat;
uniform mat4 model[25];
uniform mat4 camera;
out vec3 wp;
out vec3 wn;
out float localX;
flat out float surface;
void main() {
    mat4 mv = model[int(body)];
    wp = (mv*vec4(p,1.)).xyz;
    wn = mat3(mv)*normal;
    surface = mat;
    localX = p.x;
    gl_Position = camera*vec4(wp,1.);
}
"""
GEO = """
#version 430
in vec3 wp;
in vec3 wn;
in float localX;
flat in float surface;
layout(location=0) out vec4 gbuf;
void main(){
    float m=surface;
    if(m==2.) {
        float x=1000.*localX;
        if(x>105. || (x>86.&&x<89.) || (x>91.&&x<93.) || x< -110.)m=3.;
        if((x>94.&&x<104.) || (x< -99.&&x> -109.))m=4.;
        if(x< -98.&&x> -104.)m=3.;
        if(x>109.)m=2.;
    }
    gbuf=vec4(normalize(wn),m+1.);
}
"""
QUAD = """
#version 430
out vec2 uv;
void main() {
   uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
   gl_Position=vec4(2.*uv-1.,0,1);
}
"""
SHADE = """
#version 430
in vec2 uv;
out vec4 pixel;
uniform sampler2D normTex,depthTex,shadowTex;
uniform mat4 world, light;
uniform vec3 eye, sun;
uniform vec2 scale;
uniform float jitter;

float hash(vec2 p) {
   return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));
}
vec3 point(vec2 u,float d) {
   return (world*vec4(2.*vec3(u,d)-1.,1.)).xyz;
}
float shade(vec3 p,float ndl,float seed){
    vec3 l=(light*vec4(p,1.)).xyz*.5+.5;
    float bias=0.00011+0.00032*(1.-ndl);
    float total=0.;
    float center=texture(shadowTex,l.xy).r;
    float delta=clamp((l.z-center)*1.8,0.,.05);
    float rad=.001+delta*.26;
    for(int i=0;i<16;i++){
       float a=seed+2.39996*float(i);
       vec2 offset=rad*sqrt((float(i)+.5)/16.)*vec2(cos(a),sin(a));
       total+=smoothstep(-.00023,.00022,texture(shadowTex,l.xy+offset).r-l.z+bias);
    }
    return total/16.;
}
float ao(vec3 p,vec3 n,float seed) {
    float occ=0.;
    for(int i=0;i<18;i++){
       float t=(float(i)+.5)/18.;
       float a=seed+float(i)*2.39996;
       vec2 s=uv+vec2(cos(a),sin(a))*(.00045+.030*t*t)/scale;
       vec3 delta=point(s,texture(depthTex,s).r)-p;
       float d=max(length(delta),.00001);
       occ+=max(0.,dot(delta,n)/d-.09)*(1.-smoothstep(.001,.038,d));
    }
    return clamp(1.-occ*.109,.24,1.);
}
float spec(vec3 n,vec3 l,float sharp) {
    return pow(max(0.,dot(n,normalize(l+eye))),sharp);
}
vec3 surface(vec3 p, vec3 n,int mat,float seed){
    vec3 fill=normalize(vec3(-.6,.25,.15));
    vec3 rim=normalize(vec3(-.35,-.65,.35));
    vec3 gold=normalize(vec3(.35,-.6,.22));
    float k=max(dot(n,sun),0.);
    float contact=ao(p,n,seed);
    float vis=shade(p+n*.00008,k,seed);
    float rough=mat==0? .19:mat==1?.46:.24;
    vec3 base=mat==0?vec3(.53,.606,.68):mat==1?vec3(.034,.049,.068):
        mat==2?vec3(.99,.158,.009):mat==3?vec3(.017,.019,.023):vec3(.935,.91,.825);
    float nv=clamp(dot(n,eye),0.,1.);
    float fres=pow(1.-nv,3.);
    float shine=mat==0?.62:mat==1?.085:.285;
    vec3 amb=mix(vec3(.068,.083,.111),vec3(.37,.45,.56),n.z*.5+.5);
    vec3 lum=amb+vec3(1.13,1.06,.96)*k*mix(.16,1.,vis)
            +vec3(.23,.29,.38)*max(dot(n,fill),0.)
            +vec3(.34,.49,.70)*max(dot(n,rim),0.);
    vec3 refl=reflect(-eye,n);
    vec3 strip=vec3(.44,.77,1.)*smoothstep(.87,1.,dot(refl,rim))+
        vec3(.75,.90,1.)*smoothstep(.72,.99,dot(refl,fill))+
        vec3(1.,.89,.72)*smoothstep(.75,1.,dot(refl,gold));
    float gloss=2./(rough*rough);
    vec3 specular=vec3(1.,.97,.89)*(spec(n,sun,gloss)+.86*spec(n,sun,gloss*4.))*vis+
        vec3(.56,.76,1.)*spec(n,rim,gloss*1.45)+.36*vec3(1.,.93,.86)*spec(n,gold,gloss*1.7);
    vec3 result=base*lum*contact+(specular+strip*.82)*shine*contact+
        vec3(.41,.65,.85)*fres*(.27+.65*max(dot(n,rim),0.))*contact;
    if(mat==2)result+=vec3(.145,.016,0.);
    return result;
}
vec3 floorColor(vec3 p) {
    vec2 delta=p.xy-vec2(-.078,.0);
    float r=length(delta);
    vec2 loc=uv-.5;
    vec3 color=vec3(.007,.012,.021)+vec3(.041,.069,.098)*
       exp(-4.9*dot(loc-vec2(-.08,.11),loc-vec2(-.08,.11)));
    float shade=exp(-dot(delta*vec2(7.3,11.8),delta*vec2(7.3,11.8)));
    color*=1.-.8*shade;
    color*=.72;
    return color;
}
void main(){
    float d=texture(depthTex,uv).r;
    vec3 p=point(uv,d);
    vec3 rgb;
    if(d>=.99999) {
       p-=eye*(p.z/eye.z);
       rgb=floorColor(p);
    }else{
       vec4 g=texture(normTex,uv);
       rgb=surface(p,normalize(g.xyz),int(g.w+.5)-1,6.283185*fract(jitter+hash(gl_FragCoord.xy)));
    }
    pixel=vec4(rgb,1.);
}
"""
POST = """
#version 430
in vec2 uv;
uniform sampler2D tex;
uniform float count;
out vec4 out_rgb;
void main(){
   vec3 linear=texture(tex,uv).rgb/count;
   vec3 rgb=linear*(1.+linear*.24)/(1.+linear*.88);
   rgb=pow(rgb,vec3(1.09));
   float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5;
   out_rgb=vec4(pow(max(vec3(0),rgb),vec3(.454545))+noise*.005,1.);
}
"""
def unit(a):
    return np.asarray(a)/np.linalg.norm(a)

def camera(view,center,w,h):
    z=unit(view)
    x=unit(np.cross((0,0,1),z))
    y=np.cross(z,x)
    M=np.eye(4)
    M[:3,:3]=np.stack([2*x/w,2*y/h,-z/.9])
    M[:3,3]=-M[:3,:3]@np.array(center)
    return M

def pen():
    v,f=[],[]
    profile=[(-.115,0,-1,0),(-.115,.00735,-1,0),(-.11481,.00781,-.707,.707),
             (-.11435,.008,0,1),(.11435,.008,0,1),(.11481,.00781,.707,.707),
             (.115,.00735,1,0),(.115,0,1,0)]
    n=112
    for i,(x,r,nx,nr) in enumerate(profile):
        for j in range(n):
            a=j*2*np.pi/n
            c,s=np.cos(a),np.sin(a)
            v.append((x,c*r,s*r,nx,c*nr,s*nr,24,2))
            if i:
                k=(i-1)*n+j
                l=(i-1)*n+(j+1)%n
                f.extend([(k,l,k+n),(l,l+n,k+n)])
    return np.array(v,dtype='f4'),np.array(f,dtype='u4')

class Trace:
    def __init__(self,name):
        with np.load(name+'.npz') as a:
            self.pos,self.q,self.score,self.ids=(a[k] for k in ('pos','rot','cum','ids'))
    def at(self,t):
        t=min(12000.,max(0.,t*200))
        i=min(11999,int(t))
        mix=t-i
        out=np.tile(np.eye(4),(25,1,1))
        out[:,:3,3]=self.pos[i]*(1.-mix)+self.pos[i+1]*mix
        a,b=self.q[i],self.q[i+1]
        q=a*(1.-mix)+np.where((a*b).sum(1,keepdims=True)<0,-b,b)*mix
        w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
        out[:,:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                                 [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                                 [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]).transpose(2,0,1)
        return out.transpose(0,2,1).astype('f4').tobytes()
class Stage:
    def __init__(self,width,height):
        self.w,self.h=width,height
        c=self.c=gl.create_standalone_context(require=430,backend="egl")
        print("GPU",c.info["GL_RENDERER"],flush=True)
        self.g=c.program(vertex_shader=VERT,fragment_shader=GEO)
        self.depth=c.program(vertex_shader=VERT,fragment_shader="#version 430\nvoid main(){}")
        self.shader=c.program(vertex_shader=QUAD,fragment_shader=SHADE)
        self.post=c.program(vertex_shader=QUAD,fragment_shader=POST)
        self.quad=c.vertex_array(self.shader,[])
        self.final=c.vertex_array(self.post,[])
        src=np.load('visuals.npz')
        pv,pf=pen()
        vb=c.buffer(np.concatenate([src['v'],pv]).astype("f4").tobytes())
        ib=c.buffer(np.concatenate([src['f'],pf+len(src['v'])]).astype("u4").tobytes())
        self.va=c.vertex_array(self.g,[(vb,'3f 3f 1f 1f','p','normal','body','mat')],ib)
        self.dva=c.vertex_array(self.depth,[(vb,'3f 12x 1f 4x','p','body')],ib)
        self.ntex=c.texture((width,height),4,dtype='f2')
        self.ztex=c.depth_texture((width,height))
        self.stex=c.depth_texture((2048,2048))
        self.frame=c.framebuffer([self.ntex],self.ztex)
        self.shadow=c.framebuffer(depth_attachment=self.stex)
        self.acc=c.texture((width,height),4,dtype="f2")
        self.rgb=c.texture((width,height),4)
        self.accum=c.framebuffer([self.acc])
        self.result=c.framebuffer([self.rgb])
        for i,(name,tex) in enumerate(zip(('normTex','depthTex','shadowTex'),(self.ntex,self.ztex,self.stex))):
            if i: tex.compare_func=''
            tex.repeat_x=False
            tex.repeat_y=False
            tex.filter=(gl.NEAREST,gl.NEAREST)
            self.shader[name].value=i
        sun=unit([.32,.72,.93])
        self.shader['sun'].value=tuple(sun)
        L=camera(sun,[-.09,0,.133],.48,.48)
        self.depth['camera'].write(L.T.astype("f4").tobytes())
        self.shader['light'].write(L.T.astype("f4").tobytes())
        self.post["tex"].value=3
        self.setview()
    def setview(self,view=(.4,.5,2.1),center=(-.092,0,.153),height=.343):
        self.V=camera(view,center,height*self.w/self.h,height)
        self.shader['eye'].value=tuple(unit(view))
        self.shader['scale'].value=(height*self.w/self.h,height)
    def draw(self,trace,t,samples=6,speed=1.):
        c=self.c
        self.accum.clear()
        for i in range(samples):
            model=trace.at(t+((i+.5)/samples-.5)*speed/60)
            c.enable_only(gl.DEPTH_TEST)
            self.shadow.use()
            self.shadow.clear(depth=1.)
            self.depth['model'].write(model)
            self.dva.render()
            self.frame.use()
            self.frame.clear(depth=1.)
            view=self.V.copy()
            view[0,3]+=2*((i+.5)/samples-.5)/self.w
            view[1,3]+=2*(((i*(samples//2+1 if samples==4 else 5))%samples+.5)/samples-.5)/self.h
            self.g['camera'].write(view.T.astype('f4').tobytes())
            self.g['model'].write(model)
            self.va.render()
            self.accum.use()
            c.enable_only(gl.BLEND)
            c.blend_func=gl.ONE,gl.ONE
            self.ntex.use(0)
            self.ztex.use(1)
            self.stex.use(2)
            self.shader['jitter'].value=i*.61803399
            self.shader['world'].write(np.linalg.inv(view).T.astype("f4").tobytes())
            self.quad.render(vertices=3)
        c.enable_only(0)
        self.result.use()
        self.acc.use(3)
        self.post['count'].value=samples
        self.final.render(vertices=3)
        data=self.result.read(components=4,alignment=1)
        return Image.frombytes('RGBX',(self.w,self.h),data,'raw','RGBX',0,-1).convert('RGB')

if __name__=='__main__':
    from time import monotonic
    main=Trace('main')
    s=Stage(1280,720)
    for k,(t,v,h) in enumerate([(0,(.4,.5,2.1),.343),(.63,(.4,.5,2.1),.343),
                                  (2.1,(.2,1,1.2),.306),(7,(.6,-.5,1),.318)]):
        s.setview(v,height=h)
        s.draw(main,t).save('check%d.png'%k)
    a=monotonic()
    for i in range(24):s.draw(main,3+i/30)
    print('seconds/frame',(monotonic()-a)/24)
