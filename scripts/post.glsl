#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D picture,depthmap,caption;
uniform float opacity,time,aspect,clipNear;
uniform int season;
uniform bool overlay;
float hash(vec2 p){
    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);
}
float depth(vec2 p){return clipNear/(1.-texture(depthmap,p).r*(1.-clipNear/3500.));}
void main(){
    vec2 q=vec2(uv.x,1.-uv.y);
    vec3 c=texture(picture,q).rgb;
    float d=depth(q);
    vec2 px=1./vec2(textureSize(picture,0));
    float shade=0.;
    vec3 glow=vec3(0.);
    for(int i=0;i<12;i++){
        float t=float(i)*2.4;
        vec2 dir=vec2(cos(t),sin(t));
        vec2 off=px*dir*(2.+float(i)*1.7);
        float dd=(d-depth(q+off))/max(1.,d);
        shade+=smoothstep(.0015,.014,dd)*(1.-smoothstep(.04,.17,dd));
        glow+=max(texture(picture,q+off*1.7).rgb-.855,0.);
    }
    c*=1.-.28*shade/12.;
    c+=glow*.035;
    // Sparse wind-blown petals, leaves or snow in camera space.
    if(season!=1)for(int i=0;i<3;i++){
        float l=float(i);
        vec2 f=vec2(uv.x*aspect,uv.y)*(4.+l*4.);
        f.y-=time*(.48+l*.09);
        f.x-=sin(f.y*.65+time*.85+l)*.4+time*.21;
        vec2 cell=floor(f);
        float r=hash(cell+19.1*l);
        vec2 a=fract(f)-.12-.76*vec2(r,hash(cell.yx+11.));
        float size=(season==3?.015:.026)*(.4+.89*r);
        float v=length(a*vec2(season==3?1.:1.7+.6*sin(time*3.+r*50.),1.));
        vec3 petal=season==0?vec3(1.,.76,.8):(season==2?vec3(1.,.59,.09):vec3(1.));
        if(r>(season==3?.29:.84))c=mix(c,petal,(1.-smoothstep(.4*size,1.6*size,v))*.77);
    }
    c=(c-.46)*1.075+.47;
    c*=1.-.45*dot(uv-.5,uv-.5);
    c+=.012*(hash(gl_FragCoord.xy+fract(time*7.))-.5);
    if(overlay){
        vec4 title=texture(caption,uv);
        c=mix(c,title.rgb,opacity*title.a);
    }
    color=vec4(c,1.);
}
