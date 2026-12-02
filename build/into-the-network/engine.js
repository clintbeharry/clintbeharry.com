// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Clint Beharry
/* ---------------------------------------------------------------------------
   The five-step sequence, as a function of one question.

   It used to read a `G` baked into the page, which is why it only ever ran
   for one question. G is now whatever `play()` is handed: a recorded capture
   for the suggested questions, or something derived from the model in this
   tab for anything typed. The two are the same shape, so nothing below can
   tell them apart.
--------------------------------------------------------------------------- */
let G=null, NQ=0;
const $=id=>document.getElementById(id);
const FONT='ui-sans-serif,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif';
const MONO='ui-monospace,"SF Mono",Menlo,Consolas,monospace';
const CLAY=0xd97757, GREY=0x6e6e6e, WIRE=0xa96c55;
const CLAYC="#d97757", INKC="#d4d4d4";

/* ------------------------------------------------------------------ stage */
const gl=$("gl"), ov=$("ov"), stageEl=$("stage"), ctx=ov.getContext("2d");
const renderer=new THREE.WebGLRenderer({canvas:gl,antialias:true,alpha:false});
renderer.setClearColor(0x191919,1);   /* the thread background, not a frame */
const scene=new THREE.Scene();
const cam=new THREE.PerspectiveCamera(38,16/9,1,6000);
let DPR=Math.min(2,window.devicePixelRatio||1), VW=1000, VH=540;
/* The sequence is laid out in world units that come out about one-to-one with
   pixels on a 1000px stage, which is what it was built against. Positions
   scale with the stage automatically, because they project to normalised
   coordinates and get multiplied by the width. Anything measured in pixels
   does not, so on a narrower stage the type stayed put while the layout
   closed up around it and the words collided. PXS carries that scale to
   everything drawn in pixel space. */
let PXS=1;
function resize(){
  VW=stageEl.clientWidth||1000; VH=stageEl.clientHeight||Math.round(VW*.54);
  /* Type cannot scale all the way down with the stage or a phone gets four
     pixel words. Below about 600px it holds a floor and the layout, which
     does scale, simply carries fewer things per inch. */
  PXS=cl(VW/1000,.95,1.25);
  renderer.setPixelRatio(DPR); renderer.setSize(VW,VH,false);
  ov.width=Math.round(VW*DPR); ov.height=Math.round(VH*DPR);
  ov.style.width=VW+"px"; ov.style.height=VH+"px";
  cam.aspect=VW/VH; cam.updateProjectionMatrix();
}
addEventListener("resize",resize);

const MAXE=3600;
const egeo=new THREE.BufferGeometry();
egeo.setAttribute("position",new THREE.BufferAttribute(new Float32Array(MAXE*6),3));
egeo.setAttribute("color",new THREE.BufferAttribute(new Float32Array(MAXE*8),4));
const lineMat=new THREE.LineBasicMaterial({vertexColors:true,transparent:true,
  blending:THREE.AdditiveBlending,depthWrite:false,depthTest:false});
const lines=new THREE.LineSegments(egeo,lineMat);
lines.frustumCulled=false; scene.add(lines);

/* ------------------------------------------------------------------ model */
let NODES=[], EDGES=[], HITS=[], LATE=null;
let CAMR=565, CAMY=0, CAMA=0, CAMB=0, LOOK=new THREE.Vector3(0,0,0);
let BOXR=[400,150,190];
const V3=(x,y,z)=>new THREE.Vector3(x,y,z);
const cl=(v,a,b)=>Math.max(a===undefined?0:a,Math.min(b===undefined?1:b,v));
const io=k=>k<.5?4*k*k*k:1-Math.pow(-2*k+2,3)/2;
const out=k=>1-Math.pow(1-k,3);
const seg=(t,a,b)=>cl((t-a)/(b-a));
const lerp=(a,b,k)=>a+(b-a)*k;
const rotY=(v,a)=>V3(v.x*Math.cos(a)-v.z*Math.sin(a),v.y,v.x*Math.sin(a)+v.z*Math.cos(a));

function mkNode(w,x,y,z,o){
  const n={w,p:V3(x,y,z),h:V3(x,y,z),op:(o===undefined?1:o),clay:false,size:1,dr:0,
    am:7+Math.random()*9,sp:.00030+Math.random()*.00045,
    ph:[Math.random()*6.283,Math.random()*6.283,Math.random()*6.283]};
  NODES.push(n); return n;
}
function mkEdge(a,b,col,o,w){
  const e={a,b,col:new THREE.Color(col===undefined?GREY:col),
           op:(o===undefined?1:o),w:(w===undefined?.5:w)};
  EDGES.push(e); return e;
}
function hash3(w){
  let h=2166136261>>>0;
  for(let i=0;i<w.length;i++){h^=w.charCodeAt(i);h=Math.imul(h,16777619)>>>0;}
  return [((h)&1023)/1023-.5,((h>>>10)&1023)/1023-.5,((h>>>20)&1023)/1023-.5];
}
const rel1=xy=>Math.max(.1,1-Math.hypot(xy[0],xy[1]));
function faceHit(p,R){
  const d=p.clone();
  if(d.length()<1e-3) d.set(1,0,0);
  d.normalize();
  let t=1e9;
  for(let i=0;i<3;i++){ const v=[d.x,d.y,d.z][i];
    if(Math.abs(v)>1e-6) t=Math.min(t,R[i]/Math.abs(v)); }
  return d.multiplyScalar(t);
}

function sync(){
  const P=egeo.attributes.position.array, C=egeo.attributes.color.array;
  const n=Math.min(EDGES.length,MAXE);
  for(let i=0;i<n;i++){
    /* GL lines are one pixel wide whatever you ask for, so an edge's weight
       has to arrive as brightness. The range was narrow enough that a strong
       link and a weak one looked alike; it is wide now, and starts higher, so
       the mesh holds up on a small screen. */
    const e=EDGES[i], A=e.a.p, B=e.b.p, k=i*6, c=i*8, g=e.op*(.15+e.w*.44);
    P[k]=A.x;P[k+1]=A.y;P[k+2]=A.z;P[k+3]=B.x;P[k+4]=B.y;P[k+5]=B.z;
    /* strength in the alpha channel, colour left at full value: folding it
       into rgb draws an opaque dark line the moment blending is not additive */
    C[c]=C[c+4]=e.col.r; C[c+1]=C[c+5]=e.col.g; C[c+2]=C[c+6]=e.col.b;
    C[c+3]=C[c+7]=g;
  }
  egeo.setDrawRange(0,n*2);
  egeo.attributes.position.needsUpdate=true;
  egeo.attributes.color.needsUpdate=true;
}

const HX=c=>[parseInt(c.slice(1,3),16),parseInt(c.slice(3,5),16),parseInt(c.slice(5,7),16)];
const CLAYV=HX(CLAYC), INKV=HX(INKC), MONOV=HX("#9b9b9b");
/* Each set of axes gets its own accent, so a change of colour says the words
   are being associated a different way. Picked at a similar lightness to the
   clay so nothing jumps in weight when the hue turns, and the last set comes
   home to clay so the fold into the cursor opens in the house colour. */
const VIEWC=[[CLAY,CLAYC],[0x5f9fd9,"#5f9fd9"],
             [0x6cbf8f,"#6cbf8f"],[CLAY,CLAYC]];
let ACC=CLAY, ACCV=CLAYV.slice(), ACCC=CLAYC;
const mixv=(a,b,k)=>a.map((v,i)=>Math.round(v+(b[i]-v)*k));
function setAcc(hex,css){ ACC=hex; ACCC=css; ACCV=HX(css); }
/* The four views used to hand over between four fixed accents, which made
   four stops out of what is one pass through the space. The accent now turns
   continuously: clay is a hue, so a full circle from it arrives back at it,
   and the colour says how far through the sequence you are rather than which
   of four boxes you are in. Saturation and lightness are held at clay's own,
   so nothing jumps in weight as the hue goes round. */
const CLAY_H=15;
function hsl(h,sa,li){
  h=((h%360)+360)%360;
  const c=(1-Math.abs(2*li-1))*sa, x=c*(1-Math.abs((h/60)%2-1)), m=li-c/2;
  const t=h<60?[c,x,0]:h<120?[x,c,0]:h<180?[0,c,x]
         :h<240?[0,x,c]:h<300?[x,0,c]:[c,0,x];
  return t.map(v=>Math.round((v+m)*255));
}
function setHue(d){
  ACCV=hsl(d,.62,.60);
  ACCC="rgb("+ACCV.join(",")+")";
  ACC=(ACCV[0]<<16)|(ACCV[1]<<8)|ACCV[2];
}
function blendAcc(c1,c2,k){
  ACCV=mixv(HX(c1[1]),HX(c2[1]),k);
  ACCC="rgb("+ACCV.join(",")+")";
  ACC=(ACCV[0]<<16)|(ACCV[1]<<8)|ACCV[2];
}
const mixc=(a,b,k)=>"rgb("+a.map((v,i)=>Math.round(v+(b[i]-v)*k)).join(",")+")";
const REF=760;
function labels(){
  ctx.setTransform(DPR,0,0,DPR,0,0); ctx.clearRect(0,0,VW,VH);
  const list=[];
  for(const n of NODES){
    if(n.op<=.02||!n.w) continue;
    const v=n.p.clone().project(cam);
    if(v.z<-1||v.z>1) continue;
    const d=cam.position.distanceTo(n.p);
    /* the far end of the range bottomed out at .3, which on a phone stage is
       four pixels of type. Depth still reads, it just reads over a narrower
       range than it used to. */
    list.push({n,x:(v.x*.5+.5)*VW,y:(-v.y*.5+.5)*VH,s:cl(REF/d,.60,2.1),z:v.z});
  }
  list.sort((a,b)=>b.z-a.z);
  ctx.textAlign="center";
  /* Depth of field, which is what tells you there is glass in front of this
     rather than a flat picture. A word's scale is already its distance from
     the camera, so the blur comes straight off that: nothing at the front of
     the box, a little over two pixels at the back of it.

     Quantised, and only reset when the bucket changes. Setting ctx.filter
     flushes the canvas, so one change per word would be a hundred and thirty
     flushes a frame; the list is already sorted far to near, so the buckets
     arrive in order and there are six or seven changes instead. */
  let bucket=-1;
  for(const it of list){
    /* Only the back third of the box softens, and not by much. Starting it
       further forward put mid-depth words under two pixels of blur, which is
       a legibility cost for an effect that only has to be felt. */
    const want=Math.round(cl((.88-it.s)/.28)*1.7*PXS/.4)*.4;
    if(want!==bucket){ bucket=want;
      ctx.filter = want>.05 ? "blur("+want.toFixed(1)+"px)" : "none"; }
    const fs=it.n.size*12.5*it.s*PXS;
    if(fs<4.2*PXS) continue;
    /* words on the reply line share a baseline, the way type in a chat thread
       does, so a size still easing cannot ride them up or down */
    ctx.textBaseline=it.n.baseline?"alphabetic":"middle";
    /* Weight belongs to what a word IS, not to whether it happens to be lit.
       Tying bold to the clay flag meant words changed weight the moment the
       wiring front touched them, and left the cloud in mixed weights at every
       hand-off. The question's own words are bold throughout and nothing else
       ever changes weight. */
    ctx.font=(it.n.bold?"600 ":"")+fs.toFixed(1)+"px "+(it.n.mono?MONO:FONT);
    ctx.globalAlpha=cl(it.n.op*cl((it.s-.34)/.34,.14,1));
    /* a node may name its own hue, which is how the company carries which
       area of meaning it belongs to */
    ctx.fillStyle = it.n.hue!==undefined
      ? "rgb("+hsl(it.n.hue,it.n.hueS===undefined?.62:it.n.hueS,.61).join(",")+")"
      : it.n.warm!==undefined
        ? mixc(it.n.mono?MONOV:INKV,it.n.fixed?CLAYV:ACCV,cl(it.n.warm))
        : (it.n.clay?ACCC:(it.n.mono?"#9b9b9b":INKC));
    ctx.fillText(it.n.w,it.x,it.y);
  }
  ctx.filter="none";
  ctx.globalAlpha=1;
  drawHits();
  if(LATE) LATE();
}
function drawHits(){
  for(const h of HITS){
    const e=h.e, o=e?e.op:1;
    if(o<=.04) continue;
    const p=h.n.p;
    let best=0;
    for(let i=0;i<3;i++) best=Math.max(best,Math.abs([p.x,p.y,p.z][i])/(BOXR[i]||1));
    if(best<.62) continue;
    const v=p.clone().project(cam);
    if(v.z<-1||v.z>1) continue;
    ctx.globalAlpha=cl(o*.8*cl((best-.62)/.3));
    ctx.fillStyle=(e?e.col:new THREE.Color(CLAY)).getStyle();
    ctx.beginPath();
    ctx.arc((v.x*.5+.5)*VW,(-v.y*.5+.5)*VH,.7*PXS,0,6.2832);
    ctx.fill();
  }
  ctx.globalAlpha=1;
}
/* The caret is a 21-unit bar standing in the world, so the collapsing stack
   can land on exactly its size and place rather than near them. */
const CH=21;
/* Drawn at the size the ANSWER'S cursor will be, in CSS pixels, rather than
   at whatever a world-space height happens to project to. The fold used to
   end on a cursor half again as tall as the one that started typing a moment
   later, which made two stages out of what is meant to be one handover. The
   page's cursor is 2px by 1.05em of the reply's own type, so this is too. */
function caret(world,alpha,T){
  const v=world.clone().project(cam);
  const x=(v.x*.5+.5)*VW, y=(-v.y*.5+.5)*VH;
  const h=1.05*(parseFloat(getComputedStyle(document.body).fontSize)||15);
  ctx.globalAlpha=alpha*((Math.floor(T/330)%2)?.12:1);
  ctx.fillStyle=CLAYC;
  ctx.fillRect(Math.round(x-1),Math.round(y-h/2),2,Math.round(h));
  ctx.globalAlpha=1;
}
/* a point on the z=0 plane that projects to these screen pixels */
function s2w(px,py){
  const v=V3((px/VW)*2-1,-(py/VH)*2+1,.5).unproject(cam);
  const d=v.sub(cam.position).normalize();
  return cam.position.clone().add(d.multiplyScalar(-cam.position.z/d.z));
}

/* ------------------------------------------------------------------ clock */
let run=0, paused=false, drifting=true, GT=0;
/* Stepping.

   The sequence is a chain of awaited clocks, which is the right shape for
   writing it and the wrong shape for seeking through it: there is no frame
   number to jump to, only a program that has to have run. So seeking does
   not jump, it RUNS, with every clock finishing in a single frame at its own
   last tick. Each tick function is a function of progress and nothing else,
   so a clock asked for its last frame leaves the same state behind as one
   that spent two seconds getting there, and the step after it opens on
   exactly what it would have opened on.

   Forward is therefore: keep running, instantly, until the next step mark.
   Back is: start the whole thing again and run instantly until the mark
   before the one we were on. Back costs a few hundred milliseconds of real
   time on a sequence that takes twenty-five seconds to watch, which is a
   better trade than keeping a snapshot of the world at every boundary. */
/* A cancelled run must STOP, not fall out quietly. Every wait used to resolve
   when the run went stale, so the dead sequence carried on past its await,
   kept writing into the node and edge arrays the live run now owned, and
   eventually returned a caret position to a page that had moved on. Two runs
   mutating one scene is most of what "it seems buggy" was. A stale wait now
   rejects with this, every guard inside the sequence throws it, and the only
   thing that catches it is the loop in play(), which either goes round again
   for a backward seek or stops dead. */
const ABORT={aborted:true};
let seekTo=-1, curStep=0, stepsN=6, restarting=false, live=false, pendingSeek=0;
/* The mark belongs to the run that made it. A dead run crossing a boundary
   on its way out used to move the step counter and, worse, clear the seek
   the LIVE run was still travelling toward. */
function mark(me,i,label){
  if(me!==run) throw ABORT;
  curStep=i;
  $("step").textContent=label;
  if(seekTo>=0 && i>=seekTo){
    seekTo=-1;
    /* landed: stop here, because somebody stepping wants to look at where
       they landed rather than be carried off it */
    paused=true; if(window.pauseUI) window.pauseUI();
  }
  if(window.transportUI) window.transportUI(i, stepsN);
}
function clock(ms,onTick){
  const me=run;
  if(me!==run) return Promise.reject(ABORT);
  if(seekTo>=0){ onTick(1,ms); return Promise.resolve(); }
  return new Promise((res,rej)=>{
    let el=0,last=performance.now();
    (function step(t){
      if(me!==run) return rej(ABORT);
      if(seekTo>=0){ onTick(1,ms); return res(); }
      const dt=t-last; last=t; if(!paused) el+=dt;
      onTick(Math.min(1,el/ms),el);
      el>=ms?res():requestAnimationFrame(step);
    })(last);
  });
}
const sleep=ms=>clock(ms,()=>{});
function frame(now){
  requestAnimationFrame(frame);
  if(!paused) GT=now;
  for(const n of NODES){
    n.p.set(n.h.x,n.h.y,n.h.z);
    if(drifting&&n.dr){
      n.p.x+=Math.sin(now*n.sp+n.ph[0])*n.am*n.dr;
      n.p.y+=Math.sin(now*n.sp*1.17+n.ph[1])*n.am*.7*n.dr;
      n.p.z+=Math.sin(now*n.sp*0.83+n.ph[2])*n.am*1.4*n.dr;
    }
  }
  const a=Math.sin(now*.00017)*CAMA;
  cam.position.set(Math.sin(a)*CAMR,CAMY+Math.sin(now*.00011)*CAMB,Math.cos(a)*CAMR);
  cam.lookAt(LOOK);
  sync(); renderer.render(scene,cam); labels();
}

/* ------------------------------------------------------------ the pieces */
/* The question's words sit on a line, GAP apart. Fixed at 100 that line runs
   off the stage the moment a question has more than about seven words, so it
   closes up for longer ones instead. */
let GAP=118;
/* The box used to be a fixed wide slab, which is right on a desktop stage and
   wrong on a phone, where the space available is tall and narrow. Its shape
   and the camera distances now come from the stage's own proportions, so the
   same sequence fills whichever it is given. */
let RX=400, RY=150, RZ=190;
let CAM2=620, CAM3=900, ENDR=640;
const ORBIT=.16;            /* how far the box turns while it is read */
let COLS=1;                 /* question words per row in steps one and two */
let ROWG=168;               /* and how far apart those rows sit */
/* How far a neighbourhood reaches from its word. A tall stage has room above
   and below that it does not have beside, but only a little of it: stretched
   to fill the height, the top row's neighbours climbed out of the frame and a
   word's network read as a column rather than a neighbourhood. */
const KID_R=66, KID_DEPTH=110;
const kidUp=()=>lerp(1.3,1.5,cl((1.5-VW/VH)/.9));
const kidReach=()=>KID_R*kidUp()+26;
/* where the i-th question word sits while its neighbourhood is around it */
function seat(i){
  const r=Math.floor(i/COLS), c=i%COLS, rows=Math.ceil(NQ/COLS);
  const wide=Math.min(COLS, NQ-r*COLS);        /* a short last row centres */
  return { x:(c-(wide-1)/2)*GAP, y:-(r-(rows-1)/2)*ROWG };
}
const TANH=()=>Math.tan(cam.fov*Math.PI/360);
/* The distance at which something of these half-extents fits the frame.
   mz is its half-depth, and leaving it out is what cropped the box: the near
   face sits mz CLOSER than the centre, so its corners project as though the
   thing were d/(d-mz) times wider. Standing the camera off by the depth as
   well as the width is the whole correction. */
function fitCam(mx,my,pad,mz){
  const t=TANH(), A=VW/VH;
  return (mz||0) + Math.max(my*pad/t, mx*pad/(t*A));
}
/* and for the box, which also turns while it is being looked at: at orbit
   angle a it presents a wider face and a deeper one than its own half-extents */
function fitBox(rx,ry,rz,orbit,bob,pad){
  const c=Math.abs(Math.cos(orbit)), si=Math.abs(Math.sin(orbit));
  return fitCam(rx*c+rz*si, ry+bob, pad, rx*si+rz*c);
}
function fitStage(){
  const A=VW/VH;
  const wide=cl((A-.70)/(1.85-.70));      /* 0 on a tall phone, 1 on a desktop */
  /* The tray runs the full width of the page now, which on a desktop is a
     slot around three to one. The old fit stopped widening the box at the
     proportions of a card, so the camera backed off to hold the height and
     left a third of the glass empty on either side. Past the point where it
     used to stop, the box keeps widening with the slot. Everything narrower
     than that is untouched, which is the whole phone range. */
  RY=lerp(315,180,wide); RZ=lerp(128,146,wide);
  RX=lerp(205,400,wide) * (1 + cl((A-1.85)/1.7)*.78);
  /* shallower than it was, because depth costs camera distance twice over:
     once to clear the near face and again to hold the turn */
  /* a little more air than the box strictly needs: the labels are drawn
     centred on their nodes, so the outermost ones reach past the faces */
  CAM3=fitBox(RX,RY,RZ,ORBIT,32,1.12);
  ENDR=fitCam(RX*.58,RY*.58,1.12,RZ*.58);
}
const LINE_Y=104, SCALE=1.05, PER=1600;
const pct=p=> p>=.995 ? (Math.floor(p*1000)/10).toFixed(1)+"%"
            : p>=.1    ? (p*100).toFixed(0)+"%"
            : p>=.001  ? (p*100).toFixed(1)+"%"
            : p>=.00005? (p*100).toFixed(2)+"%" : "<0.01%";
/* Where the network folds down to. This used to be derived from the reply's
   first word, back when the reply was drawn here as a line of 3D words: the
   caret sat just left of it. The reply is written in the thread now, and the
   line it was measured from grew from six words to the whole answer, which
   pushed that measurement clean off the side of the stage. Nothing in the
   canvas depends on the reply any more, so the fold lands in the middle. */
let CARET=V3(0,LINE_Y,0);

/* One line, outside the stage, next to the thinking mark. It used to be two
   lines inside the frame narrating the animation; what belongs beside a
   loading indicator is what the machine is doing, not what the picture is
   doing. */
function hud(main){
  const h=$("hud"); if(!h) return;
  h.textContent=main||"";
}

/* =================================================================== build */
let recs, nodes, lay, cube, cubeHome, pins, stubs, words, kids, concepts, vis;
function buildCloud(){
  /* A hundred and thirty words at a legible size do not fit a phone. Type
     that shrinks to fit is not a fix, it is the same problem written smaller,
     so the cloud thins out instead and what is left can be read. */
  const DENSE=cl((VW-330)/(880-330));
  /* Every neighbour that was recorded, at every size. Thinning them on a
     narrow screen was meant to keep the labels apart and instead made the
     step look like the model had found a handful of associations rather than
     a neighbourhood. They are drawn with transparency and they read through
     each other, so a crowd is the better failure. */
  const POOL=Math.round(lerp(22,48,DENSE)), KIDS=99;
  recs=[];
  G.q.forEach((d,i)=>recs.push({w:d.w,role:0,parent:i,xy:null,rel:1,h3:hash3(d.w)}));
  /* A recorded neighbourhood is one word per direction, listed in order
     around the circle, so taking the first few takes an ARC rather than a
     sample. On a narrow screen, where fewer of them fit, every neighbour was
     coming out of the same lower quadrant: the word had a tail hanging off it
     instead of a neighbourhood around it. Taken evenly instead, so whatever
     number fits still arrives from all the way round. */
  const around=(a,n)=>a.length<=n?a
    :Array.from({length:n},(_,i)=>a[Math.round(i*a.length/n)%a.length]);
  G.q.forEach((d,i)=>around(d.assoc,KIDS).forEach((a,k)=>
    recs.push({w:a.w,role:1,parent:i,k,xy:a.xy,rel:rel1(a.xy),h3:hash3(a.w)})));
  const best=new Map();
  G.reply.forEach(r=>r.cands.forEach(cd=>{const k=(cd.w||"").trim();
    if(k) best.set(k,Math.max(best.get(k)||0,cd.p));}));
  const seen=new Set(recs.map(r=>r.w.toLowerCase())), pool=[];
  const take=w=>{const k=(w||"").toLowerCase();
    if(/^[A-Za-z][A-Za-z'-]{1,}$/.test(w)&&!seen.has(k)){seen.add(k);pool.push(w);}};
  /* The company step four opens on goes in first, so the handover between
     the two steps is the same words moving rather than one set leaving and
     another arriving. */
  if(G.ctx&&G.ctx.words) G.ctx.words.forEach(e=>e.pool.forEach(take));
  G.emerge.forEach(take); G.reply.forEach(r=>r.cands.forEach(cd=>take((cd.w||"").trim())));
  pool.slice(0,POOL).forEach(w=>recs.push({w,role:2,parent:-1,h3:hash3(w),
    rel:cl(Math.pow(best.get(w)||.003,.18))}));
  const cnt=[0,0,0];
  recs.forEach(r=>r.ord=cnt[r.role]++);
  recs.forEach(r=>r.ordN=cnt[r.role]);
  /* a word belongs to a view only where that view can say something true
     about it: the reply's own concepts have no source word and no measured
     direction, so they sit out those two */
  /* which roles show in which arrangement, padded to however many there are */
  recs.forEach(r=>r.vis=[r.role!==2,true,r.role!==2,true,true,true]);

  const ang=r=>r.xy?Math.atan2(r.xy[1],r.xy[0]):r.h3[0]*6.283;
  const fib=(i,n,rad)=>{const u=(i+.5)/n,ph=Math.acos(1-2*u),th=i*2.39996;
    return V3(Math.sin(ph)*Math.cos(th)*rad*RX,Math.cos(ph)*rad*RY,
              Math.sin(ph)*Math.sin(th)*rad*RZ);};
  /* Four readings, not one reading drawn four ways.
     The recording used to carry a single two-dimensional projection, and
     these four functions rearranged it under four different rules while the
     captions called them dimensions 1-3, 4-6, 7-9 and 10-12. The views
     differed; the numbers behind them did not, which made the caption the one
     thing on the page that was not true.
     capture-heads.py now lays the cloud out along the directions a real
     attention head reads with. That is not a decoration on the same idea, it
     is the idea: a head does not look at a word's 960 numbers, it projects
     them into a 64-dimensional subspace it learned and asks which earlier
     word is close IN THERE. So a head is a choice of directions, which is
     exactly what a view of this cloud is. The two beats that follow, the
     cloud and the company a word keeps, stop being separate exhibits and
     become one claim: attention picks directions, and the directions decide
     what a word means.
     Each view is one head, and the three drawn are its second, third and
     fourth: the first is thrown away because in several of these heads it
     holds 99.8% of the spread, is the channel every word shares, and is the
     attention sink rather than anything about meaning. Drawn, it is a line.
     Dropped, "sky" lands among dust, air and gas.
     Falls back to the whole-space components capture-axes.py writes, and then
     to the shapes below, which are for a question typed in the browser where
     there is no model to ask. */
  const HD_=G.heads&&G.heads.ax?G.heads.ax:null;
  const AX=HD_||G.axes||null;
  const onAxes=t=>r=>{ const a=AX&&AX[r.w]; return a
    ? V3(a[t*3]*RX, a[t*3+1]*RY, a[t*3+2]*RZ) : null; };
  const GUESS=[
    r=>{ if(r.role===2) return fib(r.ord,r.ordN,.99);
      const c=fib(r.parent,NQ,.52);
      if(r.role===0) return c;
      const R=22+(1-r.rel)*38, th=ang(r);
      return V3(c.x+Math.cos(th)*R*.75,c.y+Math.sin(th)*R*.95,c.z+r.h3[2]*2.6*R); },
    r=>{ const rad=(r.role===0?.34:(1-r.rel))*.97, th=ang(r);
      const ph=Math.acos(cl(r.h3[2]*2,-1,1));
      return V3(Math.sin(ph)*Math.cos(th)*rad*RX,Math.cos(ph)*rad*RY,
                Math.sin(ph)*Math.sin(th)*rad*RZ); },
    r=>{ const th=ang(r), rad=r.role===0?.36:.93;
      return V3(Math.cos(th)*rad*RX,
                (r.role===0?(r.parent-(NQ-1)/2)*.5:r.h3[1]*2.1)*RY*.42,
                Math.sin(th)*rad*RZ); },
    r=>fib(r.ord,r.ordN,[.24,.64,.98][r.role])
  ];
  /* One arrangement per head the recording carries, which is three: one from
     the bottom of the stack, one from the middle, one from the top. Two was
     too short to feel like a stack being climbed, and four was two views of
     noise back when the views were components of the whole space rather than
     heads. The colour wheel stretches over however many there are. */
  const NV=HD_?(G.heads.views.length):2;
  const LAYOUTS=GUESS.slice(0,NV).map((g,t)=>{ const real=onAxes(t);
    return r=>real(r)||g(r); });
  const K=LAYOUTS.length;
  lay=recs.map(r=>LAYOUTS.map(f=>f(r)));
  const pc=(a,q)=>{const b=a.slice().sort((x,y)=>x-y);
    return b[Math.min(b.length-1,Math.floor(b.length*q))]||1;};
  for(let k=0;k<K;k++){
    const live=lay.filter((L,j)=>recs[j].vis[k]).map(L=>L[k]);
    /* Inside the faces, not on them. A word's label is drawn centred on its
       node, so a node sitting exactly on the bottom face has half its label
       hanging below the box and off the frame. Real projections have longer
       tails than the old hand-made arrangements did, which is what made this
       show up. */
    const f=[RX*.90/pc(live.map(v=>Math.abs(v.x)),.88),
             RY*.86/pc(live.map(v=>Math.abs(v.y)),.88),
             RZ*.90/pc(live.map(v=>Math.abs(v.z)),.88)];
    lay.forEach(L=>L[k].set(cl(L[k].x*f[0],-RX*.97,RX*.97),
                            cl(L[k].y*f[1],-RY*.93,RY*.93),
                            cl(L[k].z*f[2],-RZ*.97,RZ*.97)));
  }
  /* step-2 home: each word in its seat, its neighbourhood around it in depth */
  recs.forEach(r=>{
    if(r.role===0){ const t=seat(r.parent); r.p2=V3(t.x,t.y,0); return; }
    if(r.role===2){ r.p2=null; return; }
    const a=seat(r.parent);
    const up=kidUp();
    const R=36+(1-r.rel)*30, th=ang(r);
    r.p2=V3(a.x+Math.cos(th)*R, a.y+Math.sin(th)*R*up, (r.rel-.45)*200);
  });
  nodes=recs.map((r,j)=>{
    const st=r.p2||lay[j][0];
    const n=mkNode(r.w,st.x,st.y,st.z,0);
    n.size=r.role===0?1.46:(r.role===1?1.0:.96);
    n.bold=r.role===0;
    n.base3=[1,.68,.60][r.role];
    n.rec=r; r.n=n; return n;
  });
  words=recs.filter(r=>r.role===0).map(r=>r.n);
  kids=recs.filter(r=>r.role===1);
  concepts=recs.filter(r=>r.role===2);
  return K;
}

/* =================================================================== play
   The sequence is run inside a loop so that stepping BACK can simply abort
   whatever is in flight and start it again, fast-forwarding to the step
   before the one we were on. The promise the page is awaiting is never
   resolved or replaced while that happens, so the reply still gets written
   when the sequence finally reaches the end, however many times it was
   rewound on the way. */
async function play(data){
  if(data) G=data;
  if(!G) return;
  /* a seek arranged from outside, before this run has started a single step */
  if(pendingSeek){ seekTo=pendingSeek; pendingSeek=0; }
  live=true;
  try{
  for(;;){
    try { return await sequence(); }
    catch(e){
      if(e!==ABORT) throw e;
      /* our own rewind goes round again; anything else that cancelled this
         run (a new question, a stop) means we are finished here */
      if(!restarting) return;
      restarting=false;
    }
  }
  } finally { live=false; seekTo=-1; restarting=false;
              if(window.transportUI) window.transportUI(curStep,stepsN); }
}
async function sequence(){
  NQ=G.q.length;
  note();
  const me=++run;
  /* a run that is seeking starts unpaused whatever the button last said; it
     will stop itself the moment it reaches the step it was sent to */
  paused=false; if(window.pauseUI) window.pauseUI();
  NODES.length=0; EDGES.length=0; HITS.length=0; LATE=null;
  lineMat.blending=THREE.AdditiveBlending; lineMat.needsUpdate=true;
  fitStage();
  /* Steps one and two seat the question's words with room around each for
     its neighbourhood. Six of those will not fit across a phone at a size
     anyone can read, so the line wraps, the way the question itself wraps in
     the bubble above. The camera is then backed off to hold whatever shape
     that came out as, which is what makes it fill the stage rather than
     float small in the middle of it. */
  COLS = (VW/VH) >= 1.45 ? NQ
       : Math.max(2, Math.min(NQ, Math.round(Math.sqrt(NQ*(VW/VH)*1.6))));
  const rows = Math.ceil(NQ/COLS);
  /* the width decides how far back the camera stands, and the rows then open
     out to use whatever height that leaves, rather than huddling in a band
     across the middle of a tall stage */
  /* the neighbourhoods carry ±110 of depth, which counts the same way */
  CAM2 = fitCam((COLS-1)/2*GAP + 95, 0, 1.08, KID_DEPTH);
  /* What is left for the rows is the half-height at the NEAR face, not at the
     centre: a neighbour sitting KID_DEPTH closer projects as if the frame were
     that much smaller, and the ones that cropped were the near ones. */
  const room = TANH()*(CAM2 - KID_DEPTH) - kidReach();
  ROWG = rows > 1 ? cl(room*2/(rows-1), 130, 300) : 168;
  CAMR=CAM2; CAMA=0; CAMB=0; CAMY=0; LOOK=V3(0,0,0); BOXR=[RX,RY,RZ];
  resize();
  /* Where the answer begins. The fold has to end on the spot the first word
     will occupy, or the cursor appears in one place and the writing starts in
     another. Derived from the seat the camera finishes the fold in, so it
     stays put whatever the stage is sized to. */
  {
    const hH=ENDR*Math.tan(cam.fov*Math.PI/360), hW=hH*(VW/VH);
    /* Across: the left edge of the READING COLUMN, not of the glass. The
       tray runs the full width of the page and the answer does not, so a
       caret at the frame's edge put the first word a third of a screen away
       from where the paragraph would live. */
    const colW=Math.min(760,VW);
    /* and down: just far enough to clear the shadow under the upper door and
       leave the candidates a row above the line, and no further. The answer
       lands at the TOP of where the tray was once the tray is gone, so every
       pixel lower than this is a pixel the sentence has to travel when the
       glass hands it over. */
    CARET=V3(-hW*(colW/VW), hH*.72, 0);
  }
  const K=buildCloud();

  /* the question, as it was typed */
  const qel=$("q"); qel.innerHTML=""; qel.style.opacity=0;
  const marks=G.prompt.split(/(?=\s)/).map(w=>{
    const b=document.createElement("b"); b.textContent=w; qel.appendChild(b); return b;});
  await sleep(120); if(me!==run) throw ABORT;
  qel.style.opacity=1;
  await sleep(760); if(me!==run) throw ABORT;

  /* ---------- 1 · the words come across ---------- */
  mark(me,1,"1 / 6");
  hud("tokenizing the prompt");
  const sr=stageEl.getBoundingClientRect();
  words.forEach((n,i)=>{
    const mk=marks.find(b=>b.textContent.trim()===recs[i].w)||marks[i];
    const r=mk.getBoundingClientRect();
    const st=s2w(r.left+r.width/2-sr.left,r.top+r.height/2-sr.top);
    n.h.copy(st); n.from=st.clone(); n.to=recs[i].p2.clone();
    setTimeout(()=>mk.classList.add("sent"),i*110+60);
  });
  await clock(NQ*110+620,(_,el)=>{
    words.forEach((n,i)=>{
      const k=out(cl((el-i*110)/560));
      n.h.lerpVectors(n.from,n.to,k); n.op=k;
    });
  });
  if(me!==run) throw ABORT;
  marks.forEach(b=>b.classList.add("sent"));

  /* ---------- 2 · each word inside its neighbourhood ---------- */
  mark(me,2,"2 / 6");
  hud("looking up each token's embedding");
  /* The whole neighbourhood, not the ten closest. This was the second cap on
     the same thing: the recorded set was being thinned to fit a narrow screen
     and then thinned again here, so a phone was showing six of thirteen. A
     neighbourhood with its far side cut off is a direction, not a
     neighbourhood. */
  const shown=new Map();
  G.q.forEach((d,i)=>{
    kids.filter(r=>r.parent===i).forEach(r=>{ shown.set(r,1);
      const e=mkEdge(words[i],r.n,GREY,0,r.rel); r.e2=e; });
  });
  const STEP=230;
  await clock((NQ-1)*STEP+900,(_,el)=>{
    G.q.forEach((d,i)=>{
      const t0=i*STEP, k=io(seg(el,t0,t0+620));
      words[i].warm=io(seg(el,t0+120,t0+520));
      kids.filter(r=>r.parent===i&&shown.has(r)).forEach(r=>{
        r.n.op=k*(.17+r.rel*.55);
        r.n.dr=.40; r.n.am=6.5;
        r.n.size=.88+r.rel*.34;
        if(r.e2) r.e2.op=k*(.25+r.rel*.6);
      });
    });
  });
  if(me!==run) throw ABORT;
  await sleep(900); if(me!==run) throw ABORT;

  /* ---------- into the box ---------- */
  hud("960 dimensions, projected down to 3");
  /* the rest of the structure, built now and revealed by the move */
  const live=recs.map((r,j)=>j);
  for(let k=0;k<K;k++){
    const inK=live.filter(j=>recs[j].vis[k]);
    const made=new Set();
    const join=(i,j,w)=>{
      const key=Math.min(i,j)+":"+Math.max(i,j);
      if(made.has(key)) return; made.add(key);
      const e=mkEdge(nodes[i],nodes[j],GREY,0,w); e.layer=k;
      e.rad=(lay[i][k].length()+lay[j][k].length())*.5;
    };
    inK.forEach(i=>{
      inK.map(j=>j===i?null:{j,d:lay[i][k].distanceTo(lay[j][k])}).filter(Boolean)
        /* nearer neighbours bind harder, and now look it */
        .sort((p,q)=>p.d-q.d).slice(0,4).forEach((o,k)=>join(i,o.j,.62-k*.11));
    });
    for(let n=0;n<Math.round(inK.length*.3);n++){
      const i=inK[(Math.random()*inK.length)|0];
      const far=inK.filter(j=>j!==i&&lay[i][k].distanceTo(lay[j][k])>RX*.55);
      if(far.length) join(i,far[(Math.random()*far.length)|0],.16);
    }
  }
  /* contact with the wall: one stub per outer word, landing on a face */
  stubs=[];
  recs.map((r,j)=>({j,d:lay[j][0].length()})).filter(o=>recs[o.j].role>0)
    .sort((a,b)=>b.d-a.d).slice(0,46).forEach(o=>{
      const pin=mkNode("",0,0,0,0); pin.base3=0; pin.dr=0;
      lay.push(lay[o.j].map(v=>faceHit(v,[RX,RY,RZ])));
      nodes.push(pin); recs.push({role:3,vis:recs[o.j].vis,n:pin});
      const e=mkEdge(nodes[o.j],pin,GREY,0,.4); e.stub=1; e.ph=Math.random(); e.own=o.j;
      stubs.push(e); HITS.push({n:pin,e});
    });
  cube=[];
  for(const sx of[-1,1])for(const sy of[-1,1])for(const sz of[-1,1]){
    const n=mkNode("",sx*RX,sy*RY,sz*RZ,0); n.base3=0; cube.push(n);
  }
  [[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]]
    .forEach(([a,b])=>{const e=mkEdge(cube[a],cube[b],WIRE,0,.22); e.frame=1;});
  cubeHome=cube.map(n=>n.h.clone());
  /* pins and cube start where the first layout puts them */
  nodes.forEach((n,j)=>{ if(recs[j].role===3) n.h.copy(lay[j][0]); });

  const from=nodes.map((n,j)=>recs[j].role===3?lay[j][0].clone()
              :(recs[j].p2?recs[j].p2.clone():lay[j][0].clone()));
  const op0=nodes.map(n=>n.op);
  await clock(1700,(_,el)=>{
    const k=io(seg(el,0,1500));
    CAMR=lerp(CAM2,CAM3,k); CAMA=lerp(0,ORBIT,k); CAMB=lerp(0,30,k);
    nodes.forEach((n,j)=>{
      const r=recs[j];
      n.h.lerpVectors(from[j],lay[j][0],k);
      if(r.role===3) return;
      n.op=lerp(op0[j],r.vis[0]?n.base3:0,k);
      n.dr=0;
      if(r.role===1) n.size=lerp(n.size,1.0,k);
      if(r.role===0) n.warm=1;
    });
    EDGES.forEach(e=>{ if(e.frame) e.op=k*.62;
                       else if(!e.layer&&e.layer!==0) e.op=(1-k)*(e.op||0); });
  });
  if(me!==run) throw ABORT;
  recs.forEach(r=>{ if(r.e2) r.e2.op=0; });

  /* ---------- 3 · the same space, along different axes ---------- */
  mark(me,3,"3 / 6");
  /* What the pass is doing, in the fewest words that are still true. */
  /* These are not four pictures of the same thing. Each reads a different
     slice of the space the words are held in, and what falls near what
     changes with the slice. That is the whole method: meaning is a position
     in a space with far more directions than a screen has. */
  /* The share each view carries is measured, not asserted: the first three
     components hold several times what the next three do, and by the tenth
     there is almost nothing left to tell words apart by. Saying so is what
     makes the fourth view worth watching rather than a repeat. */
  /* 99.8 rounds to 100, and a caption saying one direction holds 100% of the
     spread reads as a mistake rather than as the finding it is. */
  const pct=v=>(v*100).toFixed(v>=.985?1:(v<.1?1:0))+"%";
  const HV=G.heads&&G.heads.views?G.heads.views:null;
  const VAR=G.var||null;
  /* What the head is reading, in its own words: the token of the question it
     puts the most of its attention on. The early head reads the question
     WORD ("How", "Why", "What"); by the top of the stack the head is reading
     the thing the question is ABOUT ("fridge", "bread", "prime"). That turn
     is the whole arc of the step, and it is measured, not written. */
  const reads=v=>v.top&&v.top.length
    ? "reading \u201c"+v.top[0][0]+"\u201d with "+pct(v.top[0][1])+" of its attention"
    : "reading the chat template, not you";
  /* The layer number IS the round number: a transformer does one of these
     per layer, so "round 4 of 32" and "layer 4" are the same fact said
     once. The step that follows carries on the same count, which is how
     three sampled rounds read as three of thirty-two rather than as three
     of three. */
  const NAMES=(HV?HV.map((v,i)=>
      "round "+v.l+" of 32 \u00b7 attention head "+v.h+", "+reads(v)
    ):VAR?[
    "principal components 1 to 3 of 960, holding "+pct(VAR[0])+" of the difference",
    "components 4 to 6, another "+pct(VAR[1])+": other words fall together",
    "components 7 to 9, "+pct(VAR[2])+": finer distinctions",
    "components 10 to 12, "+pct(VAR[3])+": the last with any signal",
  ]:[
    "associating across the model's 960 dimensions",
    "another slice: other words fall together",
    "finer distinctions",
    "the last directions with signal",
  ]);
  /* Two arrangements can each be looked at. Four could not, which is why
     this was cut to half speed when there were four of them; with two it
     wants most of that back, and the colour wheel stretches over it. */
  const MOVE=780, WIRE_T=1180, REST=620;
  /* How long one connection takes to flare and settle. It has to be short
     next to the spread of start times below, or the band of lit edges is as
     wide as the cloud and the wiring reads as the whole thing blinking on
     rather than as something travelling outward from the middle. */
  const PULSE=230;
  /* Fired in a random order the cloud read as noise rather than as something
     spreading, so each edge now takes its turn from how far out it sits. A
     fifth of the timing stays random: pure radius order wires in visible
     concentric shells, which reads as mechanical. */
  for(let k=0;k<K;k++){
    const ly=EDGES.filter(e=>e.layer===k);
    const mx=Math.max(1,...ly.map(e=>e.rad));
    ly.forEach(e=>{ const f=cl(e.rad/mx);
      e.t0=MOVE*.55+WIRE_T*(.05+.72*(.82*f+.18*Math.random()));
      /* Not every connection flares. All of them lighting up read as noise,
         and the ones worth seeing are the short ones: a word reaching its own
         neighbours rather than across the whole cloud. */
      e.lit=Math.random() < .30+.34*(1-f); });
  }
  /* The first pass wires the layout the words have just arrived in. Treating
     it as a morph meant the move was skipped but its DESTINATION was not, so
     the cloud jumped straight to the second layout the instant step three
     began. That was the snap. */
  /* One arrangement here, not three. The other two have not been cut, they
     have moved: each one now opens a round of the step that follows, where
     the cloud it draws is immediately followed by the attention shift that
     comes out of it. Showing all three here and then all three shifts there
     was the same material in the wrong order, two lists instead of three
     rounds of a loop. This establishes the space; the loop runs next. */
  const CYCS=[[0,0,true]];
  const CLAYPAIR=[CLAY,CLAYC];
  const allN=nodes.concat(cube), base=allN.map(n=>n.h.clone());
  const c0=[CAMR,CAMA,CAMB];
  for(let ci=0;ci<CYCS.length;ci++){
    const [i,nx,still]=CYCS[ci], LASTC=ci===CYCS.length-1;
    const DUR=still?WIRE_T+REST:MOVE+WIRE_T+REST;
    nodes.forEach((n,j)=>{ if(recs[j].role) n.clay=false; });
    if(LASTC){
      /* Nothing settles here. The camera carries on orbiting straight into the
         fold, and the mesh stays the grey it happens to be: the warm to clay
         belongs to the fold, which opens on a grey cloud and colours it while
         it closes. Only the blending has to change in advance, because the
         moment every line lands on one path additive would sum past clay. */
      lineMat.blending=THREE.NormalBlending; lineMat.needsUpdate=true;
    }
    await clock(DUR,(_,el)=>{
      const tm=still?el+MOVE:el;
      const k=io(seg(tm,0,MOVE));
      /* the accent crosses over with the shape */
      setHue(CLAY_H + 360*((ci+cl(tm/DUR))/CYCS.length));
      const sc=1;
      nodes.forEach((n,j)=>{
        const r=recs[j];
        n.h.lerpVectors(lay[j][i],lay[j][nx],k).multiplyScalar(sc);
        if(r.role===3) return;
        n.op=n.base3*((r.vis[i]?1-k:0)+(r.vis[nx]?k:0));
      });
      /* The still first pass reads the same schedule the morphing passes do,
         but it begins at tm=MOVE, by which point the earliest edges were
         already part-way through their pulse: two fifths of the first cloud
         lit on frame one, which is what made it look jerky. Shifting the
         schedule by the amount the still pass skips starts it at zero. */
      const tw=tm-(still?MOVE*.45:0);
      const dir=(i%2)?1:-1;
      cube.forEach((n,j)=>n.h.copy(rotY(cubeHome[j],dir*(tm/DUR-.5)*.10)).multiplyScalar(sc));
      const wired=cl((tw-MOVE*.5)/(WIRE_T*.8));
      EDGES.forEach((e,ei)=>{
        if(e.frame) return;
        if(e.stub){
          const ow=recs[e.own];
          const vz=(ow.vis[i]?1-k:0)+(ow.vis[nx]?k:0);
          const len=e.a.p.distanceTo(e.b.p);
          /* the wall contacts are the outermost thing there is, so they
             arrive with the last and furthest of the words */
          const tf=MOVE*.55+WIRE_T*(.05+.72*(.90+.12*e.ph));
          const kk=seg(tw,tf,tf+PULSE);
          const amp=kk>0&&kk<1?Math.sin(kk*Math.PI):0;
          e.op=wired*.85*vz*cl((len-16)/26);
          e.col.setHex(amp>.25?ACC:GREY); e.w=.3+amp*.5;
        }else if(e.layer===i&&tm<MOVE*.8){
          e.op=(1-seg(tm,0,MOVE*.8))*.8; e.col.setHex(GREY); e.w=.32;
        }else if(e.layer!==nx){ e.op=0; }
        else{
          const kk=seg(tw,e.t0,e.t0+PULSE);
          const amp=kk>0&&kk<1?Math.sin(kk*Math.PI):0;
          const hot=e.lit&&amp>.22;
          e.op=kk*.84; e.col.setHex(hot?ACC:GREY); e.w=.32+amp*(e.lit?.52:.16);
          if(hot){ e.a.clay=true; e.b.clay=true; }
        }
      });
      const f=seg(tm,MOVE*.55,MOVE*1.08);
      const nm=NAMES[f>.5?nx:i];
      hud(nm);
    });
    if(me!==run) throw ABORT;
  }

  /* ---------- 4 · the company a word keeps ----------
     Step two put each word inside its neighbourhood: the company it keeps in
     the embedding table, which is the company it keeps for everybody, in
     every sentence. This is what the next thirty-two layers do to that.

     "things" starts with stuff, matters, anything. It ends with food, ice,
     contents, because "fridge" and "cold" are in the sentence with it. The
     word does not move. Its company changes, and that is what attention is
     for: the embedding table cannot tell a river bank from a savings bank,
     and the layers can.

     An earlier version of this step drew the attention weights and was right
     to look repetitive: the weights say where a position reads FROM, and the
     meaning changes in what the reading writes INTO. A version after that
     drew how far the word had travelled, which is a number, not a meaning.
     This draws the company.

     Every frame is one pool of candidates ranked by a measurement taken at
     that depth, so a word drawing closer drew closer. Nothing is tweened
     between two endpoints. */
  if(G.ctx&&G.ctx.words&&G.ctx.words.length){
    mark(me,4,"4 / 6");
    const C=G.ctx, ALL=C.words;
    /* Ten readings close together had each word drifting in and out as the
       middle layers disagreed by a little, which reads as jitter rather than
       as a journey. Four of them, far apart, and each word mostly travels one
       way: the embedding, then a third of the way, then most of the way, then
       the end. Every one is still a measurement; there are simply fewer of
       them between here and there. */
    /* Four readings, chosen to sit just past each head the step shows: the
       embedding, then layer 5, 17 and 31 against heads at layer 4, 15 and
       27. So each round draws a head and then reads the company at the
       depth that head was working at, rather than at some depth picked for
       spacing. */
    const PICK=C.taps.length>=9?[0,2,5,C.taps.length-1]
              :C.taps.map((_,i)=>i);
    /* every word of the question, because the sentence is the thing doing
       the changing and half a sentence cannot show it. What gives on a
       narrow screen is how much company each one keeps, not how many of
       them there are. */
    const MAXP=VW<560?5:(VW<900?9:11);
    const W=ALL.map(e=>{
      if(e.pool.length<=MAXP) return e;
      /* the company that never comes close says nothing by being there */
      const keep=e.pool.map((w,j)=>[Math.max.apply(null,e.at.map(r=>r[j])),j])
        .sort((a,b)=>b[0]-a[0]).slice(0,MAXP).map(([,j])=>j).sort((a,b)=>a-b);
      return { w:e.w, pool:keep.map(j=>e.pool[j]), from:keep.map(j=>e.from[j]),
               grp:keep.map(j=>(e.grp||[])[j]||0), pull:e.pull||[],
               at:e.at.map(r=>keep.map(j=>r[j])) };
    });
    const TAPS=PICK.map(i=>C.taps[i]);
    W.forEach(e=>{ e.at=PICK.map(i=>e.at[i]); });
    const N=W.length;
    /* where each word is standing RIGHT NOW, at the end of the last step, so
       this one can start from there instead of cutting to a new scene */
    const was=new Map();
    NODES.forEach(n=>{ if(n.w && !was.has(n.w)) was.set(n.w, n.h.clone()); });
    /* The last cloud stays on screen and fades while this one arrives, rather
       than being deleted the instant the step changes. Deleting it took a
       hundred and thirty words away in one frame and put eighty back, which
       is the flicker. Everything that carries over starts exactly where it
       was standing; everything new grows out of the word it belongs to. */
    const old=NODES.slice(), oldE=EDGES.slice();
    /* A word that carries over is about to exist twice: once as the cloud
       node standing where it stands, and once as the new node starting at
       exactly that spot and travelling to its seat. Both drawn, the label is
       painted on itself and the carried words come out bolder than the rest,
       and when the new one leaves, the old one is still there dimming. The
       old copy of anything that carries over is dropped on the first frame,
       so what the eye follows is one word, moving. */
    const keeps=new Set();
    ALL.forEach(e=>{ keeps.add(e.w); e.pool.forEach(w=>keeps.add(w)); });
    const oldOp=old.map(n=>keeps.has(n.w)?0:n.op);
    /* The mesh is not dropped with them. Lines are thin and grey and a
       duplicated one is invisible, while pulling every line whose end carries
       over would strip the cloud of its mesh in a single frame, which is the
       flicker this was fixing. The lines fade; only the doubled labels go. */
    const oldEOp=oldE.map(e=>e.op);
    const cam0=[CAMR,CAMA,CAMB,CAMY], look0=LOOK.clone(), box0=BOXR;
    BOXR=[1e9,1e9,1e9];
    setHue(CLAY_H);

    const FIT=Math.max(1,Math.min(N,Math.round(Math.sqrt(N*(VW/VH)*1.15))));
    const ROWS=Math.ceil(N/FIT), PER=Math.ceil(N/ROWS);
    const SPX=2*RX*.94/PER;
    const ROUT=Math.min(SPX*.46, RX*.62);
    /* close, but still a ring: pulled all the way in they land on the word
       and on each other, and a pile is not a neighbourhood */
    const RIN=ROUT*.42;
    const ZF=140, ZB=430;               /* toward the camera, and away into the dark */
    const RY2=ROUT*.82, ROWG2=RY2*2.0;
    const TOP=(ROWS-1)*ROWG2*.5;
    const seatOf=i=>{ const r=Math.floor(i/PER), c=i%PER,
        wide=Math.min(PER,N-r*PER);
      return [(c-(wide-1)/2)*SPX, TOP-r*ROWG2]; };

    const mid=[], ring=[], spoke=[], from0=[];
    W.forEach((e,i)=>{
      const [x,y]=seatOf(i);
      /* the word is the thing its company is company TO, so it is set above
         them and stands a little in front */
      const a=mkNode(e.w,x,y,0,0); a.size=VW<560?1.7:1.45;
      a.dr=0; a.am=0; a.fixed=1; a.warm=1;
      mid.push(a);
      const row=[], sp=[], st=[];
      e.pool.forEach((w,k)=>{
        const th=(k/e.pool.length)*6.2832 + (i*1.7);
        const n=mkNode(w,x,y,0,0);
        n.size=(VW<560?1.0:.78); n.dr=.26; n.am=4.2; n.th=th;
        /* Hue says WHICH area of meaning a neighbour belongs to, measured by
           clustering the company's own embeddings, so a word reads as part of
           a family rather than only as near or far. The word in the middle
           then takes the mix of whichever families have gathered round it,
           which is how you watch it choose. */
        n.area=(e.grp&&e.grp[k])||0;
        row.push(n); sp.push(mkEdge(a,n,GREY,0,.26));
        st.push(was.get(w)||was.get(e.w)||null);
      });
      ring.push(row); spoke.push(sp); from0.push(st);
    });
    const midFrom=W.map(e=>was.get(e.w)||null);
    /* which pool words the last cloud was already showing: those do not fade
       in, they are simply still there */
    const held=W.map(e=>e.pool.map(w=>was.has(w)));

    /* three families, three hues, far enough apart to tell apart and all at
       clay's own weight so none of them shouts */
    const AREA_H=[15,196,128];
    /* The threads the rest of the sentence pulls on, measured by taking each
       other word out of the sentence and seeing how far this one's company
       falls back toward the dictionary.

       This used to draw a line for every pair above a threshold, which on a
       seven word question is a line between almost everything, and a mesh
       says only that everything is connected, which nobody doubted. Two
       things fix it. Each word keeps ONE thread, from whichever other word
       is doing the most of its disambiguation, so there are as many threads
       as there are words and each one is a claim. And the thread goes
       THROUGH the company word it is responsible for, which the capture now
       measures: taking "fridge" out of the sentence drops "contents" further
       than anything else in the company of "things", so the thread from
       fridge to things is drawn through the word "contents", already sitting
       in the ring with its name on it. The picture stops saying "these words
       are related" and starts saying what the relation is. */
    /* Two filters on what gets a thread, and both are about not drawing a
       measurement artefact.

       The first: the influencer has to be carrying meaning. The ablation
       swaps a word for a neutral one, and swapping out "How" or "does"
       leaves a sentence that is no longer a sentence, so everything in it
       moves and the function words come back as the biggest influence on
       everything. That is grammar being broken, not meaning being supplied,
       and it is the reason a closed-class list is worth having here even
       though lists are usually a smell.

       The second: a bridge the SENTENCE put there beats one the dictionary
       had anyway, because "fridge" holding "store" in the company of "keep"
       is a thing worth drawing and "sky" holding "orange" in the company of
       "blue" is mostly what blue means already. Preferred, not required: on
       three of the five questions requiring it left nothing on screen, and
       a weaker true thread beats an empty picture. */
    const STOP=new Set(("a an the this that these those is are was were be been am "
      +"do does did doing done of to in on at for from with by and or but if then "
      +"so as how what why when where who whom whose which you your yours it its "
      +"i me my we our they them their he him his she her not no yes there here "
      +"can could will would shall should may might must have has had").split(" "));
    const byW=new Map(W.map((e,i)=>[e.w,i]));
    const helps=[];
    W.forEach((e,i)=>{
      let best=null;
      (e.pull||[]).forEach(([cw,v,bw,bd])=>{
        const j=byW.get(cw);
        if(j===undefined||j===i||v<.45) return;
        if(STOP.has(cw.toLowerCase())) return;
        const q=e.pool.indexOf(bw);
        if(q<0) return;                        /* trimmed off this screen's ring */
        const sc=v*(e.from[q]?.55:1);          /* the dictionary had it already */
        if(!best||sc>best.sc) best={j:j,v:v,sc:sc,bw:bw,bd:(bd===undefined?1:bd)};
      });
      if(!best) return;
      const k=e.pool.indexOf(best.bw);
      /* through the bridge where the bridge is on screen, and straight to
         the word where this screen's shorter ring trimmed it away */
      helps.push(k>=0
        ? { v:best.v, from:best.j, to:i, via:ring[i][k],
            e:mkEdge(mid[best.j],ring[i][k],CLAY,0,.4),
            e2:mkEdge(ring[i][k],mid[i],CLAY,0,.4) }
        : { v:best.v, from:best.j, to:i, via:null,
            e:mkEdge(mid[best.j],mid[i],CLAY,0,.4), e2:null });
    });
    /* And one word is usually doing most of it. On the fridge question
       "fridge" is what holds "remain" in the company of keep, "contents" in
       the company of things and "inside" in the company of cold: three of
       the threads leave from it. It grows, comes forward and leans into the
       words it is holding, so the picture has a subject. Nothing is
       nominated by hand; it is whichever word the ablations point at. */
    /* What comes out is usually a chain rather than a star: on the fridge
       question "fridge" decides the company of "keep", which decides the
       company of "things", which decides the company of "cold". The hub is
       the head of that chain, the one word that decides another and is
       decided by none, which is the sentence's own subject arrived at by
       measurement. fridge, sky, prime, happens, makes: one per question,
       and the right one every time. */
    const score=new Float32Array(N);
    const fed=new Set(helps.map(h=>h.to));
    helps.forEach(h=>{ score[h.from]+=h.v; });
    let HUB=-1, hb=.4;
    score.forEach((v,i)=>{ if(v>hb && !fed.has(i)){ hb=v; HUB=i; } });
    const hubAim=(()=>{ if(HUB<0) return null;
      const ts=helps.filter(h=>h.from===HUB); if(!ts.length) return null;
      let x=0,y=0; ts.forEach(h=>{ const q=seatOf(h.to); x+=q[0]; y+=q[1]; });
      const o=seatOf(HUB);
      return [x/ts.length-o[0], y/ts.length-o[1]]; })();
    const MIDS=mid.map(m=>m.size);

    CAMA=0; CAMB=0; CAMY=0;
    /* the outermost ring word still has a label, and the word in the middle
       is set larger than any of them */
    const CAMT=fitCam((PER-1)*SPX*.5+ROUT+48,(ROWS-1)*ROWG2*.5+RY2+82,1.05,ZF);

    /* which word the sentence changed most, by how much of its close company
       the sentence put there rather than the dictionary */
    const turned=k=>{ let b=-1,bi=0;
      W.forEach((e,i)=>{ let v=0,n=0;
        e.at[k].forEach((sc,j)=>{ if(sc>.55){ n++; if(!e.from[j]) v++; } });
        const f=n?v/n:0; if(f>b){b=f;bi=i;} });
      return [bi,b]; };
    const [SUBJ]=turned(TAPS.length-1);

    /* Catmull-Rom through the nine measurements. Straight lines between them
       change direction at every one, which is what made the climb read as a
       run of separate moves however continuously it was timed. */
    const cr=(a,k,f)=>{
      const g=i=>a[Math.max(0,Math.min(a.length-1,i))];
      const p0=g(k-1),p1=g(k),p2=g(k+1),p3=g(k+2);
      return .5*((2*p1)+(-p0+p2)*f+(2*p0-5*p1+4*p2-p3)*f*f
                 +(-p0+3*p1-3*p2+p3)*f*f*f);
    };
    /* The cloud does not cut to the sentence, it lands on it: every word
       still on screen flies to the seat it will keep, and the camera comes
       round with them.

       And then it does it twice more, because that is what the model does.
       A transformer holds a representation, reads across positions, holds
       the representation again, reads again: thirty-two times. The two
       halves of this piece were the two halves of that loop, shown as two
       separate exhibits with all the holding first and all the reading
       after. They are interleaved now. Each round expands the company back
       out into a cloud laid along the directions one real attention head
       reads with, holds it long enough to be looked at, then contracts it
       into rings ranked at the depth that head works at.

       Three rounds, not thirty-two, and the caption says so. The other
       thing the page is skipping is the MLP that follows each attention:
       real work, and not drawable as a change of neighbours.

       The sentence itself never moves through any of it. It is the one
       fixed thing on screen, which is what lets the space around it
       reorganise three times without the camera having to cut. */
    const SEGS=TAPS.length-1;
    const HVS=(G.heads&&G.heads.views)||null;
    const ROUNDS=Math.max(1,Math.min(HVS?HVS.length:1,SEGS));
    const LEAD=1500, OUT_T=760, HOLD_T=820, IN_T=760, READ_T=1250;
    const PH=[{k:"dock",d:LEAD}];
    for(let r=0;r<ROUNDS;r++){
      if(r){ PH.push({k:"out",d:OUT_T,v:r}); PH.push({k:"hold",d:HOLD_T,v:r});
             PH.push({k:"in",d:IN_T,v:r}); }
      PH.push({k:"read",d:READ_T,seg:r});
    }
    const STARTS=[]; { let q=0; for(const x of PH){ STARTS.push(q); q+=x.d; } }
    const TOTAL=STARTS[PH.length-1]+PH[PH.length-1].d;
    /* how many reads are behind each phase, so tap progress carries across
       the expansions instead of restarting at every round */
    const DONE=PH.map((_,i)=>PH.slice(0,i).filter(x=>x.k==="read").length);
    const phaseAt=t=>{
      let i=PH.length-1;
      for(let q=0;q<PH.length;q++) if(t<STARTS[q]+PH[q].d){ i=q; break; }
      const p=PH[i], f=cl((t-STARTS[i])/p.d);
      return { p:p, f:f, i:i,
               u:Math.min(SEGS, DONE[i]+(p.k==="read"?f:0)),
               ck:p.k==="out"?io(f):(p.k==="hold"?1:(p.k==="in"?io(1-f):0)),
               vw:p.v||0 };
    };
    /* where each company word stands in each head's own reading of the
       space, scaled to the frame the rings already live in so the camera
       barely has to move between a cloud and a sentence */
    const AXM=(G.heads&&G.heads.ax)||null;
    const SX=((PER-1)*SPX*.5+ROUT)*1.06, SY=((ROWS-1)*ROWG2*.5+RY2)*1.04,
          SZ=(ZF+ZB)*.42;
    const CPOS=ring.map(row=>row.map(n=>{
      const q=AXM&&AXM[n.w];
      return q?[0,1,2].map(v=>q.length>v*3+2
        ? [q[v*3]*SX,q[v*3+1]*SY,q[v*3+2]*SZ] : null):null;
    }));
    const pullTo=W.map(()=>new Float32Array(AREA_H.length));
    let said="";
    await clock(TOTAL,(_,t)=>{
      const S=phaseAt(t);
      const CLOUDY=S.ck, VIEW=S.vw;
      /* across all the reads, ignoring the expansions, so the threads and
         the hub keep their place in the arc while the cloud breathes */
      const prog=S.u/SEGS;
      /* the first beat is the words walking out of the cloud they were
         standing in, and the camera walking with them */
      const a=io(cl(t/LEAD));
      CAMR=lerp(cam0[0],CAMT,a)*(1+.09*CLOUDY); CAMA=lerp(cam0[1],0,a);
      CAMB=lerp(cam0[2],0,a);    CAMY=lerp(cam0[3],0,a);
      LOOK=V3(lerp(look0.x,0,a),lerp(look0.y,0,a),lerp(look0.z,0,a));
      const gone=io(cl(t/(LEAD*.66)));
      old.forEach((n,i)=>n.op=oldOp[i]*(1-gone));
      oldE.forEach((e,i)=>e.op=oldEOp[i]*(1-gone));

      const k=Math.min(SEGS-1,Math.floor(S.u)), f=S.u-k;
      pullTo.forEach(v=>v.fill(0));
      W.forEach((e,i)=>{
        mid[i].op=a;
        const [x,y]=seatOf(i);
        /* the hub leans a fifth of the way toward the words it is holding,
           comes forward, and grows: enough to be the subject of the picture,
           not so much that the sentence stops reading left to right */
        const hg=(i===HUB&&hubAim)?io(cl((prog-.70)/.28)):0;
        mid[i].h.set(x+(hubAim?hubAim[0]:0)*hg*.20,
                     y+(hubAim?hubAim[1]:0)*hg*.20, ZF*(.55+.62*hg));
        mid[i].size=MIDS[i]*(1+.40*hg);
        if(midFrom[i]) mid[i].h.lerpVectors(midFrom[i],mid[i].h.clone(),a);
        e.pool.forEach((w,j)=>{
          const s=cl(cr(e.at.map(r=>r[j]),k,f));
          const n=ring[i][j];
          /* drawn in hard and flung back far: the close company sits on the
             word and the rest recedes until it is nearly gone */
          /* Gone, or here. The company that loses is meant to leave rather
             than hang about dimly: below a quarter it is out, above seven
             tenths it is fully present, and the band between is the handover.
             A word the last cloud was already showing does not fade in on top
             of that, it was already on the screen. */
          const vis=cl((s-.22)/.46);
          const r=RIN+(ROUT-RIN)*Math.pow(1-s,1.35);
          const z=lerp(-ZB,ZF,vis*vis);
          n.h.set(x+Math.cos(n.th)*r, y+Math.sin(n.th)*r*.80, z);
          if(from0[i][j] && a<1) n.h.lerpVectors(from0[i][j],n.h,a);
          /* The hub's own company steps back while the hub grows into it.
             By then the point is no longer what fridge means, it is what
             fridge is doing to the other words, and its ring was the only
             thing the grown word had left to collide with. */
          n.op=(held[i][j]?Math.max(a,gone):a)*(.02+vis*vis*.96)*(1-.55*hg);
          n.size=(VW<560?.90:.64)+vis*.60;
          /* and out into the head's own reading of the space, and back.
             Everything comes back up in the cloud, including the company
             that had receded almost to nothing: a cloud is the whole space,
             and what the ring shows is a ranking of it. Sizes level out for
             the same reason, so the expansion reads as the frame changing
             rather than as a word suddenly mattering more. */
          const cp=CPOS[i]&&CPOS[i][j]&&CPOS[i][j][VIEW];
          if(CLOUDY>0&&cp){
            n.h.x=lerp(n.h.x,cp[0],CLOUDY);
            n.h.y=lerp(n.h.y,cp[1],CLOUDY);
            n.h.z=lerp(n.h.z,cp[2],CLOUDY);
            n.op=Math.max(n.op, a*CLOUDY*.80);
            n.size=lerp(n.size,(VW<560?.94:.70),CLOUDY);
          }
          /* the company names its family quietly; the word it is company to
             is the one that gets to be the colour */
          n.hue=AREA_H[n.area%AREA_H.length]; n.hueS=.30;
          pullTo[i][n.area%AREA_H.length]+=vis*vis;
          /* the spokes thin out in the cloud without going: they are what
             says which word each of these belongs to, and in the cloud that
             is the only thing holding the picture to the sentence */
          const sk=spoke[i][j];
          sk.op=a*vis*vis*.6*(1-CLOUDY*.72); sk.w=.2+vis*.9;
          sk.col.setHex(!e.from[j]&&s>.55?CLAY:GREY);
        });
      });
      /* the word takes the colour of whatever has gathered round it, mixed
         around the wheel rather than up the numbers, so you watch it settle
         into one area of meaning instead of averaging to grey */
      W.forEach((e,i)=>{
        const v=pullTo[i]; let x=0,y=0,tot=0;
        AREA_H.forEach((h,q)=>{ const r=h*Math.PI/180;
          x+=Math.cos(r)*v[q]; y+=Math.sin(r)*v[q]; tot+=v[q]; });
        mid[i].hue=tot?Math.atan2(y,x)*180/Math.PI:AREA_H[0];
        mid[i].hueS=.74;
      });
      /* the rest of the sentence, arriving late, because it is the answer to
         the question the step has spent its length asking */
      const lateK=cl((prog-.66)/.30);
      helps.forEach(h=>{
        /* the first leg runs, then the second, so the eye is walked from the
           word that is doing it, through the company word it is responsible
           for, to the word it is doing it to. Drawn at once they are one long
           line that happens to pass near something. */
        const l1=io(cl(lateK*2)), l2=io(cl(lateK*2-1));
        h.e.op=a*l1*(.16+h.v*.6); h.e.w=.3+h.v*1.6; h.e.col.setHex(CLAY);
        if(h.e2){ h.e2.op=a*l2*(.16+h.v*.6); h.e2.w=.3+h.v*1.6;
                  h.e2.col.setHex(CLAY); }
        /* The bridge word joins the thread rather than watching it pass. It
           brightens, grows a little and takes the thread's own clay, so the
           line reads as one move with a word written on the middle of it:
           fridge, through "store", to keep. Left in its area colour it was
           furniture the line happened to go near. */
        if(h.via){ h.via.op=Math.max(h.via.op, a*l1*(.45+.5*h.v));
                   h.via.hue=lerp(h.via.hue===undefined?CLAY_H:h.via.hue,CLAY_H,l1);
                   h.via.hueS=.30+.34*l1;
                   h.via.size=Math.max(h.via.size,(VW<560?.90:.64)+.60+.34*l1); }
      });

      const e0=W[SUBJ];
      const near=e0.pool.map((w,j)=>[cr(e0.at.map(r=>r[j]),k,f),j])
        .sort((p,q)=>q[0]-p[0]).slice(0,3).map(([,j])=>e0.pool[j]).join(", ");
      const L=Math.round(lerp(TAPS[k],TAPS[k+1],f));
      /* In a cloud phase the caption names the head whose directions the
         words have just flown out along. In a reading phase it names the
         depth and what the subject word is keeping company with. One voice,
         two things to say, and which one depends on what is on screen. */
      const HV_=HVS&&HVS[VIEW];
      const msg=CLOUDY>.5&&HV_
        ? "round "+HV_.l+" of 32 \u00b7 attention head "+HV_.h
          +(HV_.top&&HV_.top.length
            ? ", reading \u201c"+HV_.top[0][0]+"\u201d with "
              +(HV_.top[0][1]*100).toFixed(0)+"% of its attention" : "")
        : C.live
          ? "with the sentence around it \u00b7 \u201c"+e0.w+"\u201d keeps company with "+near
          : (L<1 ? "the embedding, before any layer has run"
                 : "layer "+L+" of 32")
            +" \u00b7 \u201c"+e0.w+"\u201d sits with "+near;
      /* written only when it changes, or the line flickers every frame */
      if(msg!==said){ said=msg; hud(msg); }
    });
    if(me!==run) throw ABORT;
    /* and now the last cloud really is gone */
    NODES.splice(0,old.length); EDGES.splice(0,oldE.length);
    {
      const e=W[SUBJ];
      const was=e.pool.map((w,j)=>[e.at[0][j],j]).sort((p,q)=>q[0]-p[0]);
      const now=e.pool.map((w,j)=>[e.at[TAPS.length-1][j],j]).sort((p,q)=>q[0]-p[0]);
      hud("\u201c"+e.w+"\u201d kept company with "
        +was.slice(0,3).map(([,j])=>e.pool[j]).join(", ")
        +" \u00b7 in this sentence it keeps company with "
        +now.slice(0,3).map(([,j])=>e.pool[j]).join(", "));
      await clock(2300,()=>{});
      if(me!==run) throw ABORT;
    }
    /* and it does NOT hand back to the cloud. Putting the box and its
       hundred and thirty words back so the fold could close on them was a cut
       in the opposite direction, and the fold does not need them: it folds
       whatever is standing there. The words that are standing there are the
       ones the sentence just finished choosing, which is a better thing to
       compress into a cursor than a box they left two steps ago. */
  }

  /* ---------- 5 · compressed into the cursor ---------- */
  mark(me,5,"5 / 6");
  hud("32 layers, one forward pass");
  /* whatever is on screen, which is the company step's words when there was
     one and the cloud and its frame when there was not */
  const R4=NODES.slice();
  const CAMSTART=CAMR;
  const xs=R4.map(n=>n.h.x), lo=Math.min.apply(null,xs), hi=Math.max.apply(null,xs);
  const ys=R4.map(n=>n.h.y), ylo=Math.min.apply(null,ys), yhi=Math.max.apply(null,ys);
  /* The bundle's width is derived, not guessed. The caret is drawn 3px wide
     and a line renders about 1px, so the outermost line CENTRES need to span
     2px, converted to world units at the caret's distance. Measured from the
     camera's FINAL seat, not its current one: the camera is still moving
     while this is being set up. */
  const ENDCAM=V3(0,0,ENDR);
  const pxw=VH/(2*ENDCAM.distanceTo(CARET)*Math.tan(cam.fov*Math.PI/360));
  const CW=2/pxw, TOP=CARET.y+9;
  const cam0=[CAMR,CAMA,CAMB,LOOK.y];
  R4.forEach((n,i)=>{ n.home=n.h.clone(); n.op0=n.op; n.size0=n.size; n.i4=i;
    n.rank=(n.home.x-lo)/((hi-lo)||1);
    n.v=(n.home.y-ylo)/((yhi-ylo)||1);
    n.sx=CARET.x+((i%7)/6-.5)*CW; });
  EDGES.forEach(e=>e.op0=e.op);
  /* what the fold inherits: a grey mesh, and words lit or not as step three
     left them. Held so the colour can be driven from it rather than replacing
     it, which is what let the stage open already clay. */
  const col0=EDGES.map(e=>e.col.clone());
  const warm0=R4.map(n=>n.warm===undefined?(n.clay?1:0):n.warm);
  /* A word that came out of the company step is carrying an area-of-meaning
     hue, and hue beats warm when the label is drawn, so without this the
     stack folds into a green and blue cursor. The whole cycle drains back to
     clay as it packs: the colour was a way of reading the cloud, and the
     cursor is not the cloud. Nearest turn of the wheel, so a word sitting at
     330 goes forward to 375 rather than most of the way round to 15. */
  const hue0=R4.map(n=>{ if(n.hue===undefined) return null;
    let h=n.hue; while(h-CLAY_H>180) h-=360; while(CLAY_H-h>180) h+=360;
    return [h, n.hueS===undefined?.62:n.hueS]; });
  const CC=new THREE.Color(CLAY);
  let said=0;
  /* Once the stack is a cursor there is nothing left to watch, so the hold
     between the squeeze finishing and the cloud clearing is dead time. The
     fade now starts almost on the beat the squeeze lands. */
  await clock(2820,(_,t)=>{
    const close=io(seg(t,1600,2460));
    const packed=io(seg(t,760,2050));
    const gone=seg(t,2500,2700), bye=seg(t,120,620);
    /* The fold starts from wherever the camera happens to be, orbiting and
       off centre, and the camera finds its way head-on while the fold runs.
       Nothing waits for the shot. The cloud scales with the dolly so its
       apparent size holds until the fold itself takes it. */
    const warm=io(seg(t,800,2180));
    const ck=io(seg(t,0,1760)), sc=lerp(1,ENDR/CAMSTART,ck);
    CAMR=lerp(cam0[0],ENDR,ck); CAMA=lerp(cam0[1],0,ck); CAMB=lerp(cam0[2],0,ck);
    LOOK=V3(0,lerp(cam0[3],22,ck),0);
    BOXR=[RX*sc,RY*sc,RZ*sc];
    R4.forEach(n=>{
      /* One ramp, not two. The pull to the centre line and the ride up the
         box used to be separate windows 250ms apart, which read as the cloud
         squeezing flat and then, as a second move, rising. A word now travels
         diagonally: it goes in and up at once, and only the final squeeze into
         the caret's own 21px band is left as a beat of its own. */
      const k=io(cl((t-600-n.rank*570)/880)), g=k;
      const hx=n.home.x*sc, hy=n.home.y*sc, hz=n.home.z*sc;
      /* The staging band used to be 170px deep, which left three quarters of
         the climb to the final squeeze and so split the fold in two: in, then
         up. Shallow, the per-node ramp carries most of the rise itself and the
         squeeze is only a tightening. The top of the band stays on the caret's
         top edge, so nothing ever travels above it. */
      const yl=TOP-(1-n.v)*72, ry=hy+(yl-hy)*g;
      const yc=CARET.y+(n.v-.5)*CH;
      n.h.set(hx+(n.sx-hx)*k, ry+(yc-ry)*close, hz*(1-k));
      n.size=n.size0*(1-close*.94);
      n.warm=lerp(warm0[n.i4],1,warm);
      const h0=hue0[n.i4];
      if(h0){ if(warm>=1){ n.hue=undefined; n.hueS=undefined; }
              else { n.hue=lerp(h0[0],CLAY_H,warm); n.hueS=lerp(h0[1],.62,warm); } }
      n.op=n.op0*(1-gone)*(1-.35*packed);
    });
    EDGES.forEach((e,ei)=>{
      e.col.copy(col0[ei]).lerp(CC,warm);
      e.op=e.op0*(1-gone)*(1-.45*packed)*(e.stub?1-bye:1);
    });
    /* The moment the cursor exists, the page stops saying it is thinking:
       the thinking mark hands over to the cursor, because from here it is
       answering rather than working out what to answer. */
    if(t>2180 && !said){ said=1; if(window.onCursor) window.onCursor(); }
    LATE=()=>{ if(t>2180) caret(CARET,seg(t,2180,2420),t); };
  });
  if(me!==run) throw ABORT;
  NODES.length=0; EDGES.length=0; HITS.length=0;
  lineMat.blending=THREE.AdditiveBlending; lineMat.needsUpdate=true;
  /* One blink, not two. A cursor blinking on an empty line is a wait, and
     the wait was longer than anything it was waiting for. */
  await clock(700,(_,el)=>{ LATE=()=>caret(CARET,1,el); });
  if(me!==run) throw ABORT;

  /* ---------- and out ----------
     The reply used to be drawn here, in the canvas, as 3D words on a line.
     It is written into the thread itself now: real text, wrapping over real
     lines, in the message where an answer belongs. A reply is not a thing to
     watch inside a frame, it is a thing to read.

     So the sequence ends on the blinking cursor it folded into, and the page
     takes over from there. What it hands back is where that cursor is, in
     page coordinates, so the writing can begin from exactly the spot the
     network became. */
  mark(me,6,"writing");
  hud("sampling from 49,152 candidates");
  const v=CARET.clone().project(cam);
  const r=stageEl.getBoundingClientRect();
  return { x:r.left+(v.x*.5+.5)*r.width, y:r.top+(-v.y*.5+.5)*r.height };
}

window.playRun=play;
/* the page has put its own caret on the glass at the same spot, so the
   canvas one steps aside rather than blinking underneath it */
window.dropCaret=()=>{ LATE=null; };
window.stopRun=()=>{ run++; LATE=null; NODES.length=0; EDGES.length=0; HITS.length=0;
  ctx.clearRect(0,0,ov.width,ov.height); renderer.render(scene,cam); };
window.isPaused=()=>paused;
window.setPaused=v=>{paused=v;};
/* Forward skips to the next mark by running the rest of this step in one
   frame. Back starts the run again and does the same until the mark before
   the one we were on. Either way the sequence arrives paused, because
   somebody who is stepping wants to look at where they landed, not to be
   carried off it. */
window.stepAt=()=>curStep;
window.stepCount=()=>stepsN;
window.isLive=()=>live;
/* Set from outside before a fresh run, for the one case the engine cannot
   serve on its own: stepping back out of the written answer, where the
   sequence has already finished and handed over to the page. */
window.setPendingSeek=n=>{ pendingSeek=n; };
window.seekStep=d=>{
  if(!G || !live) return false;
  /* Counting from the step being travelled TO, not the one last marked, so
     that two quick presses move two steps instead of twice to the same one.
     This is the whole of the rapid-clicking fix: a press during a seek
     retargets it rather than racing a second one against it. */
  const from=seekTo>=0?seekTo:curStep;
  const want=Math.max(1,Math.min(stepsN,from+d));
  if(want===from) return false;
  seekTo=want;
  paused=false; if(window.pauseUI) window.pauseUI();
  /* Forward is free: every wait from here finishes in a frame until the
     sequence reaches the mark. Back cannot run time in reverse, so it aborts
     what is in flight and play() runs the whole thing again, at speed, to
     the step before the one we were on. */
  if(want<curStep){ restarting=true; run++; }
  return true;
};
/* The provenance line has to change with the question, because the two kinds
   of run are honest about different things. A recorded question carries a real
   MDS projection of the embedding matrix. A typed one cannot: that table is
   not on this page. What it carries instead is measured rather than invented,
   and the wording says which is which rather than claiming the stronger one
   both times. */
function note(){
  const real = G && G.live
    ? "Your question was run through the model in this tab. Every candidate and "
      +"every share in step five is its own next-token distribution. The "
      +"neighbourhoods are measured too, but differently: a word sits where it "
      +"does because of how strongly each of your words predicts it, read off "
      +"the same forward pass. Direction therefore means words your question "
      +"predicts alike, not words near each other in the embedding matrix."
    : "The neighbourhoods are a real MDS projection of the model's embedding "
      +"matrix, sampled one per direction from each word's 45 nearest. The "
      +"candidates and their shares in step five are the model's actual "
      +"next-token distributions.";
  /* The two arrangements in step three are each one real attention head.
     Every word shown is run through the model on its own, its key vector at
     that layer is read out of the KV cache, and the cloud is drawn along
     three of the sixty-four directions that head reads with: the second,
     third and fourth. The first is dropped, and that is worth saying out
     loud, because in some of these heads it holds 99.8% of the spread. Every
     word has a large component along it, so nothing is told apart by it; it
     is the channel a head pushes its softmax down when it has nothing to
     say, which is the attention sink. Draw it and you get a line. */
  /* How big the dropped direction is varies by head, from a sixth of the
     spread to very nearly all of it, so the note states this question's own
     number and only calls it the sink where it is actually behaving like
     one. A fixed sentence would have been false on four questions in five. */
  const HVN=G.heads&&G.heads.views;
  const sh=HVN?HVN[0].shared:0;
  const sink=HVN
    ? " The two arrangements in step three are two real attention heads: layer "
      +HVN[0].l+" head "+HVN[0].h+", then layer "+HVN[1].l+" head "+HVN[1].h
      +". Each word is placed by its key vector at that layer, along three of "
      +"the sixty-four directions the head reads with: the second, third and "
      +"fourth. The first is dropped, because every word has a large component "
      +"along it and it therefore separates nothing. It holds "
      +(sh*100).toFixed(sh>=.985?1:0)+"% of the spread in this head"
      +(sh>=.5
        ? ", which is the attention sink: the channel a head pushes its softmax "
          +"down when it has nothing to say. Drawn, it is a line."
        : ", and as much as 99.8% in some of the other heads here, where it is "
          +"the attention sink and drawn it is a line.")
    : "";
  $("note").innerHTML="<b>What is real here.</b> "+real+sink
   +" The box, the collapse and the spreading front are staging.";
}
window.setNote=note;
resize(); requestAnimationFrame(frame);
