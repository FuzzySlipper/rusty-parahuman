// Asset Studio relief/shader.ts. Positions are metres, directions are unit
// length. The renderer supplies the rest-to-world rotation after skinning.
struct CrunchParams {
    grid: vec4f, offsetLift: vec4f, eyesSeam: vec4f, steps: vec4f,
    regions: array<vec4f, 5>, reserved: vec4f,
}
@group(2) @binding(0) var<uniform> crunch: CrunchParams;
@group(2) @binding(1) var<storage, read> crunchPages: array<vec2u>;
@group(2) @binding(2) var<storage, read> crunchSamples: array<u32>;
@group(2) @binding(3) var<storage, read> crunchPalette: array<u32>;

// x is local pitch and y is outward displacement, both in fine cells.
fn crunch_envelope(p: vec3f, part: u32) -> vec2f {
    let ey = crunch.eyesSeam.y;
    let head = smoothstep(ey-.21,ey-.14,p.y);
    let hand = smoothstep(.13*ey,.16*ey,abs(p.x))*smoothstep(.4,.5,p.y/ey);
    var pitch = mix(4.,2.,max(head,hand));
    if part==1u || part>3u { pitch=mix(pitch,1.,head); }
    var outer = max(1.-smoothstep(.45,.6,p.y/ey),max(hand,head));
    if part==2u || part==3u {outer=1.;}
    if part>3u {outer=0.;}
    return vec2f(pitch,pitch*crunch.offsetLift.w*outer);
}

fn crunch_page(c: vec3i) -> vec2u {
    let p = (c >> vec3u(2u))+vec3i(crunch.offsetLift.xyz);
    let dim = vec3i(crunch.grid.xyz);
    if any(p<vec3i(0)) || any(p>=dim) {return vec2u(0);}
    return crunchPages[p.x+dim.x*(p.y+dim.y*p.z)];
}
fn crunch_match(id:u32,owner:u32)->u32{
    if id==0u {return 0u;}
    let part = crunchPalette[3u*(id-1u)+1u]>>24u;
    return select(0u,id,(part==2u)==(owner==2u));
}
fn crunch_cell(c:vec3i,owner:u32)->u32{
    let page=crunch_page(c).x;
    if page==0u {return 0u;}
    let local=vec3u(c)&vec3u(3);
    return crunch_match(crunchSamples[(page-1u)*64u+local.x+4u*local.y+16u*local.z],owner);
}
fn crunch_closest(p:vec3f,n:vec3f,owner:u32)->u32{
    var id=crunch_cell(vec3i(floor(p)),owner);
    for(var i=1;i<=4 && id==0u;i++){
        let v=f32(i)*n;
        id=crunch_cell(vec3i(floor(p-v)),owner);
        if id==0u {id=crunch_cell(vec3i(floor(p+v)),owner);}
    }
    if id==0u {id=crunch_match(crunch_page(vec3i(floor(p))).y,owner);}
    return id;
}
struct CrunchHit {
    // Zero id means the lifted carrier missed. Discard that fragment.
    id:u32, part:u32, albedo:vec3f, ao:f32, normal:vec3f, wall:vec3f,
    local:vec3f, shift:f32,
}
fn crunch_trace(rest:vec3f,source:vec3f,ray:vec3f,envelope:vec2f,owner:u32)->CrunchHit{
    let pitch=envelope.x;
    let margin=envelope.y;
    let facing=max(.18,dot(ray,source));
    let ahead=max(0.,max(2.*pitch,3.)-margin)/max(.5,facing);
    let limit=ahead+(margin+1.8*pitch)/facing;
    let p=rest/crunch.grid.w;
    let start=p+ray*ahead;
    var cell=vec3i(floor(start));
    let stride=vec3i(sign(-ray));
    let delta=1./max(abs(ray),vec3f(.00001));
    var next=mix(fract(start),1.-fract(start),step(vec3f(0.),-ray))*delta;
    var travel=0.;
    var hit:CrunchHit;
    for(var i=0;i<24;i++){
        hit.id=crunch_cell(cell,owner);
        if hit.id!=0u {break;}
        let k=select(select(2,1,next.y<next.z),select(2,0,next.x<next.z),next.x<next.y);
        travel=next[k];
        if travel>limit {break;}
        next[k]+=delta[k];
        cell[k]+=stride[k];
        hit.wall=vec3f(0.);
        hit.wall[k]=-f32(stride[k]);
    }
    if hit.id==0u {
        if margin>.2 && dot(ray,source)<.44 {return hit;}
        hit.id=crunch_closest(p-margin*source,source,owner);
        if hit.id==0u {return hit;}
    } else {
        hit.shift=(ahead-travel)*crunch.grid.w;
    }
    hit.local=rest+ray*hit.shift;
    let at=(hit.id-1u)*3u;
    let paint=unpack4x8unorm(crunchPalette[at]);
    let info=crunchPalette[at+1u];
    hit.normal=normalize(unpack4x8unorm(info).xyz*2.-1.);
    hit.part=info>>24u;
    hit.ao=paint.w;
    hit.albedo=mix(unpack4x8unorm(crunchPalette[at+2u]).rgb,paint.rgb,crunch.steps.w);
    if dot(hit.wall,hit.wall)<.5 {hit.wall=hit.normal;}
    return hit;
}

// WebGPU depth is clip z/w, with no OpenGL remapping. Project the displaced
// world hit only where the envelope actually expanded.
fn crunch_depth(clip:vec4f,source:vec3f,hit:CrunchHit)->f32{
    return clamp(clip.z/clip.w+.00012*(1.-dot(normalize(source),hit.normal)),0.,1.);
}
struct CrunchLight {normal:vec3f, diffuse:f32}
fn crunch_light(hit:CrunchHit,rotation:mat3x3f,bend:vec3f,ink:f32,sun:vec3f)->CrunchLight{
    var response=crunch.regions[min(hit.part,3u)].xyz;
    var bands=crunch.steps.y;
    if hit.part==1u {
        bands=crunch.steps.x;
        let y=(hit.local.y-crunch.eyesSeam.y)/crunch.grid.w+crunch.eyesSeam.w;
        response=mix(response,crunch.regions[4].xyz,smoothstep(-15.,-6.,y))*(1.-ink*crunch.steps.z);
    } else if hit.part>3u {response=vec3f(0.);}
    let n=normalize(hit.normal+.55*bend);
    let plane=normalize(floor(hit.normal*2.+.5));
    let form=normalize(rotation*(n+(plane-hit.normal)*response.z));
    let normal=normalize(mix(form,normalize(rotation*hit.wall),response.x));
    let direct=max((dot(normal,sun)+.10)/1.1,0.);
    let x=direct*bands;
    let stepped=(floor(x)+smoothstep(.28,.72,fract(x)))/bands;
    return CrunchLight(normal,mix(direct,stepped,response.y));
}

// Reference lightResponse in display sRGB. Consumers with a linear target
// can instead use crunch_light with their own light and shadow evaluation.
fn crunch_shade(hit:CrunchHit,light:CrunchLight,view:vec3f,sun:vec3f,daylight:f32)->vec3f{
    let n=light.normal;
    let fill=mix(vec3f(.31,.162,.156),vec3f(.30,.40,.66),.5+.5*n.y);
    let rim=max(0.,dot(n,normalize(vec3f(.8,.5,-.52))));
    let gloss=pow(max(dot(n,normalize(sun+view)),0.),select(16.,28.,hit.part==3u));
    let direct=vec3f(1.34,1.08,.80)*light.diffuse*mix(.075,1.,daylight);
    let spec=select(select(select(.006,.017,hit.part==1u),.058,hit.part==3u),.069,hit.part==2u);
    let color=pow(hit.albedo,vec3f(2.2))*(fill+direct+vec3f(.95,.83,.73)*rim*rim)*hit.ao;
    return pow(max(vec3f(0.),color+spec*gloss*light.diffuse*hit.ao*daylight),vec3f(1./2.2));
}
