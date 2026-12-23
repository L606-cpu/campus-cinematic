#version 330
in vec3 world,normal,base;
flat in float kind;
in vec2 st;
out vec4 color;
uniform vec3 eye,sun,zenith,horizon,key,fill;
uniform mat4 lightvp, vp;
uniform sampler2DShadow shadow;
uniform sampler2D letters, reflection, facades;
uniform int season;
uniform float night, time, mist;
uniform bool mirror;

float hash(vec2 p){
    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);
}
float noise(vec2 p){
    vec2 f=fract(p);f=f*f*(3.-2.*f);p=floor(p);
    return mix(mix(hash(p),hash(p+vec2(1,0)),f.x),mix(hash(p+vec2(0,1)),hash(p+1.),f.x),f.y);
}
float fbm(vec2 p){
    float v=0.;
    for(int i=0;i<5;i++){v+=noise(p)*exp2(-1.-float(i));p=mat2(1.6,1.2,-1.2,1.6)*p+12.;}
    return v;
}
vec3 sky(vec3 d) {
    float e=clamp(d.z,0.,1.);
    float shine=max(dot(sun,d),0.);
    vec3 air=mix(horizon,zenith,pow(smoothstep(0.,.84,e),.43));
    vec2 uv=d.xy/(.12+e)*vec2(1.4,2.1)+vec2(.024*time,-.005*time);
    float v=fbm(uv);
    float cloud=smoothstep(.48,.726,v)*smoothstep(.015,.26,e);
    vec3 lit=mix(horizon*.79,vec3(1.,.976,.946)*key,.88);
    air=mix(air,lit,cloud*.88);
    air+=vec3(1.,.79,.44)*(.18*pow(shine,7.)+.43*pow(shine,109.)+1.1*pow(shine,1800.));
    air+=vec3(.9,.75,.46)*smoothstep(.99965,.99974,shine);
    return air;
}
float visibility(vec3 p,vec3 N){
    vec3 q=(lightvp*vec4(p+N*.09,1.)).xyz*.5+.5;
    if(max(abs(q.x-.5),abs(q.y-.5))>.497)return 1.;
    float v=0.;
    float r=1.08/float(textureSize(shadow,0).x);
    q.z-=.000091;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)
        v+=texture(shadow,vec3(q.xy+vec2(a,b)*r,q.z));
    return v/9.;
}
void main(){
    vec3 view=world-eye;
    vec3 ray=normalize(view);
    if(kind<0.){color=vec4(sky(ray),1.);return;}
    int k=int(kind+.5);
    if(mirror && (world.z<.11||k==3))discard;
    vec3 n=normalize(normal);
    if(dot(n,ray)>0.)n=-n;
    vec3 c=base;
    vec2 uv=abs(n.z)>.65?world.xy:vec2(dot(world.xy,vec2(n.y,-n.x)),world.z);
    float dist=length(view);
    float ao=1.;
    float snow=season==3?1.:0.;
    if(k==15)c=texture(facades,st).rgb;
    if(k==5){
        float a=texture(letters,st).r;
        c=mix(vec3(.102,.198,.22),vec3(1.,.864,.49),a);
    }
    if(k==2){
        float autumn=clamp((base.r-.24)*4.,0.,1.);
        if(season==0)c=mix(c*1.12,vec3(1.,.73,.76),smoothstep(.38,.44,base.r));
        if(season==2)c=mix(vec3(.76,.207,.049),vec3(1.,.73,.111),autumn);
        if(season==3)c=mix(vec3(.22,.37,.35),vec3(.96,.97,.994),smoothstep(-.11,.63,n.z));
        c*=.85+.22*noise(world.xy*3.);
    }
    if(k==7){
        c*=(.78+.28*noise(uv*.13)+.11*noise(uv*1.6));
        if(season==2)c*=vec3(1.3,1.,.75);
        if(season==3)c=mix(c,vec3(.92,.947,.965),.95);
    }
    if(k==6 && dist<95.){
        vec2 p=uv*vec2(2.,5.);
        p.x+=.5*floor(p.y);
        c*=.93+.1*hash(floor(p));
        c=mix(c,vec3(.93,.73,.59),(.6-.6*smoothstep(20.,95.,dist))*step(.95,max(fract(p).x,fract(p).y)));
    }
    if(k==8){
        vec2 cells=fract(uv*.67);
        c*=.94+.07*hash(floor(uv*.67));
        c*=1.-.13*step(.975,max(cells.x,cells.y))*(1.-smoothstep(18.,55.,dist));
    }
    if(k==10)c*=.91+.14*sin(52.*uv.x)*(1.-smoothstep(15.,65.,dist));
    if(k==14)c*=.84+.19*fbm(world.xy*.07);
    if(k==12 && abs(n.z)<.3) {
        vec2 q=fract(uv/vec2(2.95,3.68));
        c*=mix(.67,1.,float(q.x>.67||q.y>.68));
    }
    if(k!=2 && k!=7 && k!=3 && k!=9 && n.z>.42)c=mix(c,vec3(.92,.95,.99),snow*.88);
    float vis=visibility(world,n);
    float ndl=max(0.,dot(n,sun));
    float sd=vis*ndl;
    if(k==2)sd=vis*(.22+.81*ndl);
    ao*=mix(.71,1.,smoothstep(.05,2.6,world.z)+0.)+(n.z>.8 && world.z<.32?.27:0.);
    vec3 lighting=fill*(.86+.18*n.z)+key*(.69*sd);
    vec3 result=c*lighting*ao;
    vec3 refl=reflect(ray,n);
    if(k==1) {
        float fres=pow(1.-max(dot(-ray,n),0.),2.);
        result=mix(c*(.31+lighting*.35),sky(refl)*vec3(.71,.85,.93),.27+.5*fres);
        result+=vec3(1.,.69,.31)*night*1.04*smoothstep(.38,.49,base.r);
    }
    if(k==3){
        vec4 clip=vp*vec4(world,1.);
        vec2 wuv=clip.xy/clip.w*.5+.5;
        float a=noise(uv*vec2(.6,5.)+time*.72);
        float b=noise(uv*vec2(1.9,19.)-time*.74);
        vec3 env=texture(reflection,clamp(wuv+vec2(.004,.016)*(a+.4*b-.7),.002,.998)).rgb;
        result=mix(c*(.33+lighting*.38),env,.55+.31*pow(1.-abs(ray.z),2.));
        result+=key*smoothstep(1.,1.29,a+.5*b)*(.11+pow(max(dot(refl,sun),0.),18.));
    }
    if(k==4)result+=vec3(1.,.72,.41)*(.26+night*.82);
    if(k==5)result+=c*vec3(.44,.32,.17);
    vec3 fog=horizon+vec3(.21,.13,.09)*pow(max(dot(sun,ray),0.),6.);
    float amount=1.-exp(-max(0.,dist-20.)*mist*(1.-.52*max(-ray.z,0.)));
    result=mix(result,fog,amount);
    color=vec4(result,1.);
}
