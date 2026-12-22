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
/* White, and moving.

   A word of the QUESTION acting on another word of the question needed to be
   told apart from company, which is clay, and from what a word already had,
   which is grey. A cool blue did tell them apart and brought a third hue
   onto a page that has two, which made it the loudest thing in the frame and
   the ugliest. White was already in use for exactly this idea: the caption
   above the glass is dim type with a white wave crossing it, and the wave
   means the machine is working on it right now.

   So the influence line is white and the white TRAVELS, from the word doing
   the pushing to the word being pushed. The direction is the claim. A static
   line says these two are related; a pulse leaving one word and arriving at
   the other says which way round it goes, which is the whole of what the
   ablation measured. */
const PULSE=2700;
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
/* ---- THE CAMERA, WHEN SOMEBODY ELSE WANTS IT ----

   The volume is a volume. It is drawn in three dimensions, out of positions
   measured in nine, and the sequence looks at it from one slow sweep because
   a sequence has to choose. Held still, there is no reason for it to keep
   choosing: the one thing anybody does when shown a three dimensional thing
   is try to turn it, and the thing they learn by turning it is that the two
   words sitting on top of each other were never near each other at all.

   Taken by hand, the sweep stops. A camera that is being dragged and also
   drifting on its own is a camera fighting its owner, and the drift is only
   there to say the picture is alive while nobody is holding it. Given back
   on the next run; kept across a pause, since a view somebody chose is not
   something to undo for them. */
let ORBA=0, ORBP=0, ORBED=false;
/* the words a step insists on keeping inside the glass, and how much of it
   they may fill. Empty for every step that does not ask. */
let FITW=null, FITM=.86, FITR=1;
/* CAMA and CAMB are AMPLITUDES, not angles: frame() multiplies each by a
   free-running sine, so setting them animates the size of a sway, never a
   direction. A step that wanted to travel from one viewpoint to another got
   whatever phase the 37-second sine happened to be in when the step started,
   which is why the move read as one-sided, off-centre and different every
   time. AUTO turns that off and hands the step ORBA, ORBP and CAMR directly,
   so a camera move can be written as the path it is. A drag still wins: the
   orbit handler clears it. */
let AUTO=false;
/* Gentle. The first setting turned the volume ninety-six degrees for a drag
   across a third of the stage, which is a trackball, and a trackball is
   wrong here: the layout is a slab rather than a ball, so a quarter turn
   puts you edge-on to it and the thing you were reading is gone. A drag the
   width of the stage is about seventy degrees, which is enough to take two
   words that were sitting on top of each other and show they were never
   near, and not enough to lose the cloud. */
const ORBYAW=.0032, ORBPIT=.0026, ORBPMAX=.85;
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
    /* EACH END IS ITS OWN WORD'S END.

       A line had one colour and one alpha from end to end, which gave the
       web two faults at once. It ran grey through a volume where the words
       are coloured by where they sit, so the one thing drawing the regions
       together was the one thing not admitting there were regions. And it
       held full strength all the way to a word that might not be drawn at
       all, so lines ran out to the edge of the cloud and stopped dead at
       nothing, several of them at the same nothing, which looks arbitrary
       because you cannot see the reason: the reason is a word too faint to
       read.

       Both ends now carry their own word's colour and their own word's
       opacity. A line between two regions is a gradient between them, and a
       line to a word that is not there fades out on the way rather than
       arriving somewhere. Nothing is culled and nothing is special-cased;
       the line simply stops being visible where its reason does. */
    /* and an edge is grey until the wash reaches each of its ends */
    const ka=tintOf(e.a), kb=tintOf(e.b);
    const ca=(ka>0&&e.a.hc)?mixrgb(e.col,e.a.hc,ka):e.col;
    const cb=(kb>0&&e.b.hc)?mixrgb(e.col,e.b.hc,kb):e.col;
    C[c]=ca.r; C[c+1]=ca.g; C[c+2]=ca.b;
    C[c+4]=cb.r; C[c+5]=cb.g; C[c+6]=cb.b;
    C[c+3]=g*(.12+.88*cl(e.a.op*2.6));
    C[c+7]=g*(.12+.88*cl(e.b.op*2.6));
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
/* THE DISTANCE AT WHICH A WORD IS DRAWN AT ITS NOMINAL SIZE.

   Apparent size is REF over distance, so every time the volume was widened
   and the camera pulled back to take it in, every word in it got smaller.
   That was not a decision anyone made; it is the arithmetic quietly
   undoing the readability of the step each time the step got bigger. The
   room is now a good deal larger than it was when this number was chosen,
   so the number moves with it. */
const REF=1010;
/* the way the camera is pointing this frame, and somewhere to do the
   subtraction, both kept out of the per word loop */
const FWD=new THREE.Vector3(), DTMP=new THREE.Vector3();
/* the axes table and which head's three columns of it the volume is laid out
   along, kept where the colour map can reach them */
let HUEAX=null, HUEHVI=0;
/* HOW FAR THE COLOUR HAS WASHED ACROSS THE VOLUME.

   The spectrum used to arrive in step two, while the reader is still being
   told what a token is. That is the earliest possible moment and the worst
   one. Colour is the most insistent thing on a screen, so the step whose
   whole content is "each word has a place" opened by making every word a
   different colour, which is a claim about regions of meaning that nothing
   has earned yet and that nobody has been told how to read. By the time the
   space is actually about regions, the colour has been up so long it has
   stopped carrying information.

   So the volume is grey until it is the subject. The sentence's own words
   stay clay throughout, which is the one distinction the earlier steps need
   and the one they already made. Then colour is a beat of its own: it
   washes across from one side, and because a word's hue IS the direction it
   lies in from the centre, what the wash uncovers is that the grey cloud
   was sorted the whole time.

   TK is how far through that wash we are. A node's tx is where it stands in
   it, so the front of the wash is a soft edge crossing the space rather
   than everything coming up at once. */
let TK=0;
const tintOf=n=>TK<=0?0:TK>=1?1:
  cl((TK*1.85-(n.tx===undefined?.5:n.tx)*.85)/.42);
const mixrgb=(a,b,k)=>({r:a.r+(b.r-a.r)*k,
                        g:a.g+(b.g-a.g)*k,
                        b:a.b+(b.b-a.b)*k});
const huev=n=>hsl(n.hue,n.hueS===undefined?.62:n.hueS,
                        n.hueL===undefined?.61:n.hueL);
/* THE WHEEL, WORKED OUT ONCE AND EARLY.

   It used to be computed at the top of the haystack, because that is where
   it is used. But the step before wants it too: the embedding's words arrive
   grey, the way a lookup result arrives, and then take the colour of where
   they sit, so that the space the next step turns is a space you have
   already watched being coloured in. A cut from grey type to a full spectrum
   was the one hard edge left in the sequence.

   So it is derived from the layout as soon as the layout exists, and both
   steps read the same arrays. */
let HUEA=[], SATA=[], HOFF=0, HNX=1, HNZ=1;
const DEG=180/Math.PI;
function buildHues(lay, qIdx){
  const n=lay.length;
  const ax=k=>{ const a=lay.map(L=>Math.abs(L[0][k])).sort((p,q)=>p-q);
    return Math.max(1e-3, a[Math.floor(a.length*.92)]); };
  HNX=ax("x"); HNZ=ax("z");
  const nx=j=>cl(lay[j][0].x/HNX,-1,1), nz=j=>cl(lay[j][0].z/HNZ,-1,1);
  /* seated so the first needle's own region lands on clay, which is the
     colour the sentence arrives wearing */
  const q0=(qIdx&&qIdx.length)?qIdx[0]:0;
  HOFF=CLAY_H-Math.atan2(nx(q0),nz(q0))*DEG;
  HUEA=[]; SATA=[];
  for(let j=0;j<n;j++){
    const x=nx(j), z=nz(j);
    HUEA[j]=Math.atan2(x,z)*DEG+HOFF;
    /* MORE COLOUR IN THE COLOUR.

       .80 of the distance out, floored at .12 and capped at .64, which on a
       dark ground at 61% lightness is a grey with a suggestion in it. The
       whole claim of this step is that a word's place in the space is
       legible as its colour, and at that range two words a long way apart
       were two slightly different greys: true, measured, and not visible
       across a room or in a video at any sensible bitrate. The MAPPING is
       unchanged -- hue is still the direction, saturation is still how far
       out -- it is only driven harder: a word near the middle still reads
       as barely characterised, a word at the edge now actually says where
       it is. */
    SATA[j]=cl(Math.hypot(x,z)*1.02,.28,.88);
  }
}
/* and the short way round from clay, so a word crossing from one to the
   other does not take the long way through the whole wheel */
const nearClay=h=>{ while(h-CLAY_H>180) h-=360; while(CLAY_H-h>180) h+=360; return h; };
/* Where every word ended up on the glass this frame, so that a pointer can
   be told which one it is over. Only gathered while the run is held: it
   costs a text measurement per word, and there is nothing to point at while
   the thing is moving. */
const HOT=[];
function labels(){
  const hold=!!(window.canOrbit&&window.canOrbit());
  HOT.length=0;
  ctx.setTransform(DPR,0,0,DPR,0,0); ctx.clearRect(0,0,VW,VH);
  cam.getWorldDirection(FWD);
  /* NO LIGHT IS DRAWN. THE WORDS ARE THE LIGHT.

     There was a soft grey disc under each pool, which is what a spotlight
     looks like and the wrong thing to put on this screen. The words here
     are grey on near-black and the dimmer ones are the whole point: laying
     a pale wash behind them lifts the floor under exactly the type that had
     the least contrast to spare, so the faintest associations -- the ones
     the reveal below is working to show you -- got harder to read the
     moment they were lit.

     The pool's own type carries it instead. Near the word it is at full
     strength, further out it fades, and past the edge it is not there at
     all. A gradient made of the thing being looked at rather than of
     lighting over the top of it. */
  const list=[];
  /* how far the camera is standing off the middle of whatever it is
     looking at, which is what the two fades below are measured against:
     they have to mean the same thing whether the volume is a sentence a
     few hundred units across or the deep cloud of step three */
  const CDIST=Math.max(120, cam.position.length());
  for(const n of NODES){
    if(n.op<=.02||!n.w) continue;
    const v=n.p.clone().project(cam);
    if(v.z<-1||v.z>1) continue;
    /* DEPTH, NOT DISTANCE.

       This was the straight line distance from the camera to the word, which
       is not what a lens does. A perspective projection scales by how far
       along its own axis a thing is, so two words side by side on one plane
       are the same size however far out to the side either of them sits; and
       a lens focuses on a plane, so those two words are equally sharp. Using
       the distance instead made both fall off towards the edges of the
       frame, and the wider the layout the worse it got: with the sentence
       opened out across the whole pane the first and last words came out
       noticeably smaller and softer than the ones in the middle, as though
       the sentence were curved away from you. It is not. It is flat, and it
       is all the same distance away.

       The far end of the range bottoms out at .60 rather than .3, which on a
       phone was four pixels of type. Depth still reads, over a narrower
       range than it used to. */
    const d=Math.max(80, FWD.dot(DTMP.subVectors(n.p, cam.position)));
    /* IN AND OUT OF VIEW BY DISTANCE, NOT ONLY AT THE EDGES OF THE GLASS.

       Size carried the whole of depth, and over a deliberately narrow range:
       a word twice as far away was drawn a bit smaller and just as solidly,
       so every word in the volume was equally present and the only way for
       one to leave was to cross a side of the frame. That is what made it
       read as a finite set of things arranged in front of you.

       They fade now, at both ends. Far off they go into the dark, so there
       is no back wall and no sense of having seen all of them. Very close
       they go too, because a word three feet from your eye is not something
       you read, it is something you are inside: it thins out and passes
       rather than sliding across the glass at full strength. Turning the
       volume is then a thing moving through a volume, which is what it is. */
    const near=cl((d-CDIST*.26)/(CDIST*.30));
    const far=cl((CDIST*1.62-d)/(CDIST*.34));
    /* and how visible it is at this moment: how far out it sits in its own
       pool, against how far the reveal has got. Two terms. The front edge
       is where the reveal has reached, with a soft band on it so words
       arrive rather than switch on; the falloff is permanent, so even once
       everything is out the near ones are still the bright ones and the
       pool reads from its middle. SPOT decides how much of either applies,
       which is how the whole thing dissolves into the attention volume. */
    let sp=1;
    if(SPOT>0&&n.rad!==undefined){
      const edge=cl((REVEAL*1.14-n.rad)/.19);
      sp=edge*Math.max(0,1-Math.pow(n.rad,1.3)*.97);
    }
    list.push({n,x:(v.x*.5+.5)*VW,y:(-v.y*.5+.5)*VH,
               s:cl(REF/d,.60,2.1),z:v.z,f:near*far*(1-SPOT*(1-sp))});
  }
  list.sort((a,b)=>b.z-a.z);
  ctx.textAlign="center";
  /* THE DEPTH OF FIELD IS GONE, AND IT WAS THE SLOWDOWN.

     It softened the back of the box by a pixel or two, on the reasoning that
     a little blur is what says there is glass in front of this rather than a
     flat picture. It was quantised into a handful of buckets and the list is
     sorted far to near, so there were six or seven ctx.filter changes a
     frame rather than one per word, and by every measure of the JavaScript
     it was costing nothing: the labels pass timed at two or three
     milliseconds.

     The cost was not in the JavaScript. A filtered 2D canvas draw is handed
     to the rasteriser, which does the work after the call has returned, so
     it never appears in a timer wrapped around the call. Counting frames
     instead of timing them found it at once. Embedding, with sixty-five
     words on the glass: four frames a second with the blur, seventy-one
     without. The whole of the step-two-into-step-three choppiness was this,
     and so was most of the rest.

     Depth still reads, because it was never only the blur carrying it: a
     word's size comes off its distance and so does its opacity, which is two
     cues for the price of none. */
  for(const it of list){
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
    ctx.globalAlpha=cl(it.n.op*cl((it.s-.34)/.34,.14,1)*(it.f===undefined?1:it.f));
    /* a node may name its own hue, which is how the company carries which
       area of meaning it belongs to */
    /* THE GREY IT WOULD BE, AND THE COLOUR IT WILL BE, MIXED BY THE WASH.
       Everything upstream still works out a hue for every word exactly as
       before; this is the only place that decides whether to paint with it,
       so the volume goes grey without unpicking the eight places that
       compute one. */
    const kk=tintOf(it.n);
    /* worked out as numbers in both branches, so the two can be mixed:
       as strings the grey one could not be read back */
    const greyv = it.n.warm!==undefined
      ? mixv(it.n.mono?MONOV:INKV,it.n.fixed?CLAYV:ACCV,cl(it.n.warm))
      : (it.n.clay?ACCV:(it.n.mono?MONOV:INKV));
    ctx.fillStyle = (it.n.hue!==undefined && kk>0)
      ? "rgb("+(kk>=1?huev(it.n):mixv(greyv,huev(it.n),kk)).join(",")+")"
      : "rgb("+greyv.join(",")+")";
    /* A WORD SWITCHED OUT OF THE SENTENCE takes its company with it.
       The recording carries the whole pool re-ranked for every word it
       removed, so this is not an effect: a word that was only in this cloud
       because of the word now switched off fades out of it, and one the
       switched-off word was keeping down comes up in clay. Nothing moves.
       Position here is the embedding's geometry and the ablation did not
       change that; what it changed is which of these words belong. */
    if(OFF && it.n.abl){
      if(it.n.abl<0) ctx.globalAlpha*=cl(1+it.n.abl*2.1,.07,1);
      else if(it.n.abl>.18) ctx.fillStyle=CLAYC;
    }
    ctx.fillText(it.n.w,it.x,it.y);
    if(hold&&it.n.w&&!it.n.ghost){
      const tw=ctx.measureText(it.n.w).width;
      HOT.push({n:it.n,w:it.n.w,x:it.x,y:it.y,hw:tw/2+6,hh:fs*.62+6});
    }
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
function caret(world,alpha,T,blink){
  const v=world.clone().project(cam);
  const x=(v.x*.5+.5)*VW, y=(-v.y*.5+.5)*VH;
  const h=1.05*(parseFloat(getComputedStyle(document.body).fontSize)||15);
  /* IT BLINKS WHEN ASKED TO AND NOT BEFORE. The blink used to be built into
     the drawing, so the cursor started flashing the instant it appeared,
     which was while four hundred words were still packing themselves into
     the same two pixels. A cursor flashing underneath a thing that has not
     finished becoming it is the flicker: two events competing to be the one
     you are watching. Solid while the fold lands on it, and blinking only
     once there is nothing else on the glass. */
  ctx.globalAlpha=alpha*(blink?((Math.floor(T/330)%2)?.12:1):1);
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
let seekTo=-1, curStep=0, stepsN=7, restarting=false, live=false, pendingSeek=0;
/* ONE MEANING FOR FORWARD, which is what removed the mode.

   There were two ways to move a step. Next fast-forwarded: it set a seek,
   every wait finished in a frame, and the run stopped at the step it was
   aimed at -- a skip. Presenter mode, armed with a key, made the run stop at
   every boundary of its own accord, so the step before the stop had PLAYED
   -- a step. Two behaviours, two mechanisms, one of them a hidden mode with
   a key nobody would guess and a badge to remind you it was on.

   They are the same intention: take me to the end of this step and stop
   there. What differs is only where you are standing when you ask.

   Standing at a boundary, there is a step ahead that has not run, so running
   it is the only honest reading of forward: the step plays and stops at its
   end. Standing in the middle of one, it is already running and you are
   asking to be done with it, which is the skip. So forward sets a halt at
   the end of the current step and, if something is in flight, hurries what
   is left of it. Pressed again before it lands it goes one further, which is
   how skipping several steps still works.

   Presenter mode is then not a mode: it is the forward key, which is what
   somebody narrating would have reached for anyway. And every stop it leaves
   you at is a stop at a boundary, which is where the step is explorable. */
let haltAt=0;       /* the mark that should stop the run, 0 for none */
let atMark=false;   /* standing at a boundary rather than inside a step */
let stepped=false;  /* forward or back was used during this run */
/* The mark belongs to the run that made it. A dead run crossing a boundary
   on its way out used to move the step counter and, worse, clear the seek
   the LIVE run was still travelling toward. */
function mark(me,i,label){
  if(me!==run) throw ABORT;
  curStep=i;
  $("step").textContent=label;
  if(seekTo>=0 && i>=seekTo){
    seekTo=-1; haltAt=0;
    /* landed: stop here, because somebody stepping wants to look at where
       they landed rather than be carried off it */
    paused=true; atMark=true; if(window.pauseUI) window.pauseUI();
  } else if(haltAt>0 && i>=haltAt && seekTo<0){
    /* the step before this one has played and this one has not begun, which
       is the only place somebody who asked for one step can be left */
    haltAt=0;
    paused=true; atMark=true; if(window.pauseUI) window.pauseUI();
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
/* A frame number, so a thing drawn on the overlay can tell whether it was
   also drawn on the frame before. A label uses it to know the difference
   between moving and appearing: one eases, the other does not. */
let FRAME=0;
/* where each label was drawn last, against the pair of words it names */
const PLATEAT=new Map();
function frame(now){
  FRAME++;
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
  const free=!(ORBED||AUTO);
  const a=(free?Math.sin(now*.00017)*CAMA:0)+ORBA;
  const ph=ORBP, cp=Math.cos(ph);
  cam.position.set(Math.sin(a)*CAMR*cp,
                   CAMY+(free?Math.sin(now*.00011)*CAMB:0)+Math.sin(ph)*CAMR,
                   Math.cos(a)*CAMR*cp);
  cam.lookAt(LOOK);
  /* AND THE CAMERA IS SOLVED AGAINST THE WORDS, NOT AIMED AND HOPED FOR.

     Twice now a step has turned the view and pushed the far end of the
     question off the side of the glass, and twice the answer was a factor
     picked to pull the aim back: 0.52 of r*sin(a), which is the right shape
     and the wrong number, because the sentence is not a point. Swinging the
     camera round a line of words brings one end of it much closer than the
     other, and the near end swings across the frame several times faster
     than the middle does. No single factor describes both ends.

     So nothing is estimated. FITW holds the words that must stay on the
     glass, they are projected with the camera where it actually is, and the
     aim and the distance are corrected from the box they land in: shifted
     by however far off centre that box sits, and pulled back by however much
     it overflows. One correction a frame, which is a servo rather than a
     solve, and at these speeds it tracks inside a frame or two and then
     simply stays on it. The cost is a handful of projections.

     It also fails safe. If the arrangement is already inside the frame the
     correction is zero and the camera does exactly what the step asked. */
  if(FITW&&FITW.length){
    cam.updateMatrixWorld(); cam.updateProjectionMatrix();
    let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,dsum=0;
    for(let i=0;i<FITW.length;i++){
      const v=FITW[i].clone().project(cam);
      if(v.x<x0)x0=v.x; if(v.x>x1)x1=v.x;
      if(v.y<y0)y0=v.y; if(v.y>y1)y1=v.y;
      dsum+=cam.position.distanceTo(FITW[i]);
    }
    const M=FITM;                      /* how much of the pane they may fill */
    const cx=(x0+x1)*.5, cy=(y0+y1)*.5;
    const over=Math.max((x1-x0)/(2*M),(y1-y0)/(2*M),1);
    if(Math.abs(cx)>.002||Math.abs(cy)>.002){
      /* the NDC offset, carried back into the world along the camera's own
         right and up at the mean depth of the words it is about */
      const d=dsum/FITW.length, t=TANH();
      const hh=d*t, hw=hh*(VW/VH);
      const R=new THREE.Vector3(), U=new THREE.Vector3();
      cam.matrixWorld.extractBasis(R,U,new THREE.Vector3());
      LOOK.addScaledVector(R,cx*hw*.9);
      LOOK.addScaledVector(U,cy*hh*.9);
      cam.lookAt(LOOK);
    }
    /* the pull-back is a multiplier the step applies, not a change made to
       CAMR here: a step that rewrites CAMR every frame from its own easing
       would throw away a correction written straight into it. Eased in and
       released slowly so a momentary overflow does not snap the view. */
    if(over>1.001) FITR=Math.min(FITR*Math.min(over,1.03),1.9);
    else FITR=Math.max(1,FITR*.994);
  }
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
let CAM2=620, CAM3=900, ENDR=640, CARETF=.18;
/* how hard one word has to push another before the push gets a sentence
   printed on it, as a share of the strongest push in the same question */
/* AND IT IS NOW ALMOST NOTHING.

   This number has come down three times, .55 to .40 to .22, each time
   because the reason it was high turned out to be a fault somewhere else
   that had since been fixed. It is coming down once more, and this time the
   argument is different: there is no longer anything for it to defend.

   A floor made sense while a label was drawn at full strength or not at
   all, because then the only way to say "this one is weak" was to withhold
   it. It is not drawn that way any more. A label's strength now sets how
   solidly it is painted and how big it is set, so a weak push produces a
   small faint plate that reads as activity rather than as a claim, and the
   three or four that are beyond argument are still the ones the eye lands
   on first. Withholding the rest was throwing away the picture that there
   are dozens of these happening at once, which is the whole point of the
   step. What is left here is a guard against literal zeroes. */
const LBL=.05;

/* ---- HOW FAR A LABEL IS TO BE BELIEVED ----

   A label makes two claims and only one of them is solid. "X influences Z"
   is measured by how far Z's whole company re-ranks when X is replaced,
   which is a correlation over thirty words and holds up. "...toward Y" is
   the single word that fell furthest, and nothing else was ever asked of it:
   not whether Y could plausibly stand where Z stands, not whether Y is
   anywhere near the top of Z's company, not whether the sentence is what put
   it there. So "How" was credited with putting "regulate" in "keep"'s
   company when "regulate" sits twenty-second of twenty-five and FELL to get
   there, and with putting "network" beside "fridge" when the model scores a
   banana as a better fridge than a network.

   Four filters were tried and every one of them killed good labels along
   with bad: prominence loses "heat" suggests "oil", a margin test cannot
   separate that same label from the worst in the set, barring wh-words loses
   "What" suggests "changes", and stand-in rank alone keeps "What" suggests
   "colour". The direction half of the claim is simply at the resolution
   limit of this measurement at this model size, and no threshold rescues it.

   So nothing is thrown away and the label carries its own confidence in how
   strongly it is drawn. Three things are asked of the named word, and the
   answer to all three is one number:

     how good a stand-in it is   the pool is stored best-scoring first, so
                                 its place in that order is what the model
                                 thought of it as a word that could go there
     how high it stands          near the top of the company the sentence
                                 leaves behind, or buried in it
     whether the sentence        a word already there before the sentence was
     is what put it there        read was not put there by this

   Weighted toward the first, because that is the one that catches the
   nonsense: a word that could not stand in the slot cannot be what the slot
   came to mean. A label that passes all three is drawn at full strength and
   one that fails them is a ghost -- still there, because the line under it
   is a real measurement and the activity is real, but not asserting
   anything at a glance. */
function trust(e, via){
  if(!e || !e.pool) return .5;
  const j = e.pool.indexOf(via);
  if(j < 0) return .3;
  const L = e.at.length - 1, n = e.pool.length;
  let nA = 0; for(const f of e.from) if(f) nA++;
  const tot = Math.max(1, n - nA);
  const standin = e.from[j] ? 1 : 1 - (j - nA) / tot;
  const r1 = rankIn(e.at[L], j), prom = 1 - (r1 - 1) / n;
  const r0 = rankIn(e.at[0], j), rise = cl((r0 - r1) / n * 2 + .5);
  return Math.pow(cl(standin), .5) * Math.pow(cl(prom), .25) * Math.pow(cl(rise), .25);
}
window.caretFrac=()=>CARETF;
const ORBIT=.16;            /* how far the box turns while it is read */
let COLS=1;                 /* question words per row in steps one and two */
let ROWG=168;               /* and how far apart those rows sit */
/* How far a neighbourhood reaches from its word. A tall stage has room above
   and below that it does not have beside, but only a little of it: stretched
   to fill the height, the top row's neighbours climbed out of the frame and a
   word's network read as a column rather than a neighbourhood. */
/* Both are worked out per question, below, from the frame the type size
   leaves: a neighbourhood is as wide as its word's share of the row and as
   tall as its row's share of the glass. They were fixed, and a short
   question therefore drew five words and their people across a quarter of
   the pane with the rest of it empty. */
const KID_DEPTH=110;
let KIDR=66, KIDUP=1.3;
/* SPOTLIGHTS: HOW SEPARATE THE POOLS ARE, FROM 1 TO 0.

   At the embedding stage nothing has passed between positions yet. Every
   token is looked up on its own, in one shared table, and no word in the
   sentence has had any effect on any other: attention is the first moment
   that happens. Drawing seven neighbourhoods in one open field says the
   opposite -- that they are arranged relative to each other -- and a reader
   who takes that at face value has been told something untrue about the
   only stage where the words are genuinely independent.

   So each one gets its own light, falling off to nothing before it reaches
   the next. SPOT at 1 is the embedding: seven pools with dark between them.
   SPOT at 0 is the attention volume: one field, everything reachable. The
   step from one to the other is not a scene change, it is the claim the
   next stage makes, so it is animated rather than cut. */
/* ALLLAB lives out here with them. It used to be declared inside the
   attention step, which was true while it was only ever read and written
   there -- and stopped being true the moment the fold, which is the step
   after, took over fading the labels out. Every run threw on the first
   frame of the fold. */
let SPOT=0, REVEAL=1, ALLLAB=0;
/* which way ALLLAB is going: up, as the pile of labels arrives, or down,
   as the fold takes the whole step off the screen */
let LABDN=false; 
const kidReach=()=>KIDR*KIDUP+26;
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
/* THE FIVE STAGES, NAMED WHERE THEY HAPPEN.

   The piece runs in seven marks because seven is how many places it is worth
   being able to stop and look. That is a transport concern. The process it
   is about has five stages, and those are what a reader needs named: four of
   the seven marks are the attention stage taking its time, and the forward
   pass and the sampling were happening inside the sixth and seventh without
   either being called anything.

   Kept apart deliberately. Collapsing the marks to five would cost four
   useful places to pause, and renumbering the stages to seven would invent
   two that nobody writing about this would recognise. So the number here is
   the stage's, not the mark's, and it holds across however many marks that
   stage takes. */
function stage(n,name){
  const h=$("hs"); if(!h) return;
  h.innerHTML="";
  /* the full stop belongs to the number, not between two elements: it keeps
     "4." together when the row wraps and it is one fewer node to style */
  const i=document.createElement("i"); i.textContent=n+".";
  h.appendChild(i); h.appendChild(document.createTextNode(name));
}
/* so the page can put the pill into its opening state the moment a run is
   asked for, rather than leaving it blank until the first stage arrives */
window.setStage=stage;
/* and the page can put a line in the caption for something it is showing
   that the engine is not running, such as the branch view behind the glass */
window.hudSay=t=>hud(t);

/* =================================================================== build */
let recs, nodes, lay, words, kids, concepts;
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
  /* More of it. The haystack is meant to read as a space with a great many
     words in it that the sentence is picking its way through, and it was
     being cut to about forty: enough to make the point, few enough that the
     volume looked like a diagram of a dozen relations rather than a place.
     The words cost almost nothing, they are drawn with transparency and they
     read through each other, and a crowd is the better failure here. */
  /* HOW MANY OF THE RECORDED WORDS ACTUALLY GET INTO THE ROOM.

     Raising the capture's pool from 30 a word to 70 did nothing visible,
     and this is why: the recording got 2.5x bigger and this line went on
     taking the same 86 off the top of it. A cap set when the capture held
     about a hundred and thirty words was a cap that never bound; against
     twelve hundred it was the only thing deciding how full the space
     looked. Both numbers have to move or neither does.

     And again, for the same reason in a different place: the room of step
     three is now 1.38x the frame on each axis rather than sitting inside it
     with a margin, so about half of it is outside the glass at any moment
     and the same pool put half as many words on the screen. */
  const POOL=Math.round(lerp(150,320,DENSE)), KIDS=99;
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
    recs.push({w:a.w,role:1,ring:1,parent:i,k,xy:a.xy,rel:rel1(a.xy),h3:hash3(a.w)})));
  /* ---- A SECOND RING. ----

     The embedding step drew one word and the eleven to thirteen neighbours
     the recording carries for it, and that was the whole of it: a handful of
     small stars round each word with a lot of black between them. The
     recording's neighbour list is as long as it is and nothing here can make
     it longer. But the recording also carries coordinates for every word it
     ever saw, two hundred and sixty of them, including all sixty of those
     neighbours, and in that space a neighbour has neighbours of its own.

     So each of them gets two. They are found the same way the first ring
     was: nearest in the recorded projection of the embedding space, by
     straight distance over all twelve of its components, which is the same
     measurement on the same numbers one step further out. They read as you
     would hope. "clouds" brings "celestial" and "oceans"; "reasoning" brings
     "rationale" and "justification"; "skies" brings "heavens" and
     "astronomical".

     And it says something the first ring could not. One ring is a word and
     its associations, which is a lookup. Two is a word whose associations
     have associations, which is the beginning of a space, and a space is
     what the next step is going to turn. */
  {
    const AXE=(G.heads&&G.heads.ax)||G.axes||null;
    if(AXE){
      const dim=Math.min(12,(AXE[Object.keys(AXE)[0]]||[]).length);
      const vocab=Object.keys(AXE);
      const d2=(a,b)=>{ let t=0;
        for(let i=0;i<dim;i++){ const u=a[i]-b[i]; t+=u*u; } return t; };
      const taken=new Set(recs.map(r=>r.w.toLowerCase()));
      const ring1=recs.filter(r=>r.role===1&&r.ring===1);
      /* two each on a wide stage, one on a narrow one. A phone is showing
         the same number of words through a third of the width, and a second
         ring of two there stops being a network and becomes a smudge. */
      const RING2=(VW/VH)>=1.2?2:1;
      ring1.forEach(r=>{
        const a=AXE[r.w]; if(!a) return;
        const near=[];
        for(const k of vocab){
          if(k===r.w) continue;
          const b=AXE[k]; if(!b) continue;
          near.push([k,d2(a,b)]);
        }
        near.sort((m,n)=>m[1]-n[1]);
        let put=0;
        for(const [k] of near){
          if(put>=RING2) break;
          const lk=k.toLowerCase();
          if(taken.has(lk)) continue;
          if(!/^[A-Za-z][A-Za-z'-]{1,}$/.test(k)) continue;
          taken.add(lk); put++;
          recs.push({w:k,role:1,ring:2,parent:r.parent,pw:r.w,k:put,
                     xy:null,rel:Math.max(.12,r.rel*.6),h3:hash3(k)});
        }
      });
    }
  }
  const best=new Map();
  G.reply.forEach(r=>r.cands.forEach(cd=>{const k=(cd.w||"").trim();
    if(k) best.set(k,Math.max(best.get(k)||0,cd.p));}));
  const seen=new Set(recs.map(r=>r.w.toLowerCase())), pool=[];
  const take=w=>{const k=(w||"").toLowerCase();
    if(/^[A-Za-z][A-Za-z'-]{1,}$/.test(w)&&!seen.has(k)){seen.add(k);pool.push(w);}};
  /* The words the haystack is going to NAME go in first and are not subject
     to the cap. The pool was being filled in recorded order and then cut to
     whatever fits the screen, so on a narrow stage a word the caption was
     about ("without 'How', 'cold' would not keep company with 'inside'")
     could be missing from the cloud, and the step quietly fell back to a
     weaker line. Each word's five strongest arrivals and its one bridge word
     are seated first; the rest of the pool fills in behind them. */
  const must=[];
  if(G.ctx&&G.ctx.words) G.ctx.words.forEach(e=>{
    const last=e.at[e.at.length-1];
    e.pool.map((w,j)=>j).filter(j=>!e.from[j])
      .sort((a,b)=>last[b]-last[a]).slice(0,7).forEach(j=>must.push(e.pool[j]));
    const pl=(e.pull||[]).filter(q=>q[4]&&q[1]>=LBL).sort((a,b)=>b[1]-a[1])[0];
    if(pl) must.push(pl[2]);
  });
  must.forEach(take);
  const FLOOR=pool.length;
  if(G.ctx&&G.ctx.words) G.ctx.words.forEach(e=>e.pool.forEach(take));
  G.emerge.forEach(take); G.reply.forEach(r=>r.cands.forEach(cd=>take((cd.w||"").trim())));
  pool.slice(0,Math.max(POOL,FLOOR+8)).forEach(w=>recs.push({w,role:2,parent:-1,h3:hash3(w),
    rel:cl(Math.pow(best.get(w)||.003,.18))}));
  const cnt=[0,0,0];
  recs.forEach(r=>r.ord=cnt[r.role]++);
  recs.forEach(r=>r.ordN=cnt[r.role]);
  /* There is one arrangement now, and every word is in it. The four views
     existed so that step three could cycle through them; the haystack does
     not cycle, it turns, and a word that blinked out halfway round would be
     a word the volume had lost rather than a word facing away. */
  recs.forEach(r=>r.vis=[true]);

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
  HUEAX=AX;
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
  /* ONE head, from the middle of the stack. The early heads cluster a word's
     neighbours hardest but seat two of the question's own words almost on top
     of each other; the top head separates the question but has stopped
     holding dictionary neighbours together. The middle one does both: a
     word's recorded neighbours sit at about three fifths of the average
     distance in the space, which is why the question's words arrive here
     already wearing the neighbourhoods step two drew, and the closest pair of
     question words is still half the box apart.
     This matters because it is the claim: the haystack is not an invented
     sphere with the words arranged prettily inside it. It is a real attention
     head's reading, and the needles are where that head put them. */
  const NV=HD_?(G.heads.views.length):1;
  const HVI=HD_?Math.min(1,NV-1):0;
  HUEHVI=HVI;
  if(HD_) G.heads.shown=HVI;
  const LAYOUTS=[(function(){ const real=onAxes(HVI), g=GUESS[0];
    return r=>real(r)||g(r); })()];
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
  /* Open the arrangement up, in the box's own proportions so the push is
     round rather than along the widest axis. Two words at the same point are
     two words at the same point from every angle, and no amount of turning
     fixes it. The question's words do not move, and a word's recorded
     neighbours give way least, so the structure the head put there survives
     the shove; the free words take up the slack. */
  {
    const nrm=v=>V3(v.x/RX,v.y/RY,v.z/RZ);
    const P=lay.map(L=>nrm(L[0]));
    const give=recs.map(r=>r.role===0?0:(r.role===1?.2:.5));
    for(let pass=0;pass<34;pass++){
      for(let i=0;i<P.length;i++){
        if(!give[i]) continue;
        const a=P[i];
        for(let j=0;j<P.length;j++){
          if(i===j) continue;
          const b=P[j], dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
          const d=Math.sqrt(dx*dx+dy*dy+dz*dz)||1e-4;
          const want=recs[j].role===0?.2:.15;
          if(d<want){ const k2=(want-d)/d*give[i];
            a.x+=dx*k2; a.y+=dy*k2; a.z+=dz*k2; }
        }
        /* TO THE WALLS OF A BOX, NOT THE SKIN OF A BALL.

           This was a round clamp: anything that drifted past a radius of
           1.02 got pulled straight back along its own direction. Every
           later step then inherited a ball. The per-axis fit below stretches
           it to the width of the slot, but stretching a ball gives an
           ellipsoid, and an ellipsoid in a rectangular pane is exactly the
           complaint -- the corners of the glass are empty at every angle,
           there is a soft round edge to the words wherever you turn, and the
           thing reads as an object floating in a box rather than as a piece
           of something bigger that the box is a window onto.

           Clamped per axis instead, the words pile against six flat walls
           and the corners fill. Turning it no longer brings a horizon round,
           because there is no horizon: the words run out of the frame on
           every side and keep going behind it. */
        a.x=cl(a.x,-1.02,1.02); a.y=cl(a.y,-1.02,1.02); a.z=cl(a.z,-1.02,1.02);
      }
    }
    /* And out to the walls. A head's projection has a dense middle and a few
       long tails, so fitting it on a high percentile seats almost everything
       in the inner half of the box and leaves the outer half empty: on a
       wide tray that reads as a small cloud in a big slot rather than as a
       volume you are inside. Pushing the radius through a power opens the
       middle out without moving the order of anything, since it is the same
       monotone function applied to every word. */
    {
      /* opened out along each axis in turn rather than along the radius.
         Pushing the RADIUS through a power keeps the distribution round
         while it opens it, which is the shape being got rid of above. */
      [0,1,2].forEach(ax=>{
        const k=["x","y","z"][ax];
        const a=P.map(v=>Math.abs(v[k])).sort((m,n2)=>m-n2);
        const q=a[Math.floor(a.length*.86)]||1;
        P.forEach(v=>{
          const u=cl(Math.abs(v[k])/q);
          /* .46 rather than .66: a lower power carries more of the words
             out toward the walls and leaves less of them piled near the
             middle, which is what still read as a ball even after the round
             clamp went. The clamp decided the SHAPE of the boundary; this
             decides whether anything is near it. */
          /* .46, and no lower. .34 was tried and it is too much: pushed
             that hard the words abandon the middle entirely and pile against
             the six walls, which with the depth fade cutting the nearest and
             furthest of them leaves a thin horizontal slab of type across
             the middle of an empty pane. Spread is not the same as hollow.
             The width of the field, below, is what makes it feel bigger. */
          v[k]=Math.sign(v[k])*Math.pow(u,.46);
        });
      });
      /* then the walls again, one axis at a time. Opening the radius out
         moves every word along its own direction, which fills the middle but
         does not put anything back against the sides: the relaxation's round
         clamp had already pulled the corners in, and a cloud that reaches
         .97 of the way out ALONG ITS RADIUS still only reaches about half
         that far along x. Fitting each axis is what makes the volume as wide
         as the slot it is in. */
      [0,1,2].forEach(ax=>{
        const k=["x","y","z"][ax];
        const a=P.map(v=>Math.abs(v[k])).sort((m,n2)=>m-n2);
        const q=a[Math.floor(a.length*.9)]||1;
        P.forEach(v=>{ v[k]=cl(v[k]*(.94/q),-1,1); });
      });
    }
    lay.forEach((L,i)=>L[0].set(P[i].x*RX,P[i].y*RY,P[i].z*RZ));
  }
  /* step-2 home: each word in its seat, its neighbourhood around it in depth */
  recs.forEach(r=>{
    if(r.role===0){ const t=seat(r.parent); r.p2=V3(t.x,t.y,0); return; }
    if(r.role===2){ r.p2=null; return; }
    if(r.ring===2) return;            /* seated below, around its own word */
    const a=seat(r.parent);
    /* CLOSER IN, now that there is no stroke tying them to their word.

       The spacing was set when a line was doing the joining, which lets a
       neighbour sit a long way off and still obviously belong. Take the line
       away at that distance and a neighbourhood stops reading as one: it is
       a word, and then some other words, somewhere near. So they come in by
       about a third, and the ones that are nearest in the embedding come in
       furthest, which puts the strongest neighbours tightest around the word
       and makes the cluster itself say what the line used to say. */
    const R=KIDR*(.38+(1-r.rel)*.34), th=ang(r);
    /* and barely any depth. This was 200 units of z driven by relatedness,
       which put a strongly related word a long way toward the camera -- so a
       word sitting right beside its question word on screen could be far in
       the measure that decides how bright and how big it is drawn, and came
       out small and faded while visibly close. That is the one thing this
       pool must never do: here, near means related.

       Depth earns its keep at 55, which is enough for the pool to have a
       front and a back and not enough to fight what the radius is saying. */
    r.p2=V3(a.x+Math.cos(th)*R, a.y+Math.sin(th)*R*KIDUP, (r.rel-.45)*55);
  });
  /* and then the second ring, around the first, now that the first has
     somewhere to be. Out along the line from its word to its own word, so
     the pair reads as a thread leaving the middle rather than as a cluster,
     and a third of the way back in depth so the two rings do not lie in one
     plane. */
  {
    const byW=new Map();
    recs.forEach(r=>{ if(r.role===1&&r.ring===1&&r.p2) byW.set(r.w,r); });
    recs.forEach(r=>{
      if(r.role!==1||r.ring!==2) return;
      const par=byW.get(r.pw);
      if(!par||!par.p2){ r.p2=null; return; }
      const a=seat(r.parent);
      const dx=par.p2.x-a.x, dy=par.p2.y-a.y;
      const L=Math.hypot(dx,dy)||1, ux=dx/L, uy=dy/L;
      /* fanned either side of that line rather than strung along it */
      const sp=(r.k===1?-1:1)*(.55+r.h3[1]*.5);
      const out=KIDR*(.52+r.h3[0]*.22);
      r.p2=V3(par.p2.x+ux*out-uy*sp*out*.75,
              par.p2.y+(uy*out+ux*sp*out*.75)*KIDUP*.55,
              par.p2.z*.6+(r.h3[2]-.5)*120);
    });
  }
  nodes=recs.map((r,j)=>{
    const st=r.p2||lay[j][0];
    const n=mkNode(r.w,st.x,st.y,st.z,0);
    n.size=r.role===0?1.26:(r.role===1?(r.ring===2?.80:.98):.94);
    n.bold=r.role===0;
    n.base3=r.role===1&&r.ring===2?.44:[1,.68,.60][r.role];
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
  if(pendingSeek){ seekTo=pendingSeek; pendingSeek=0; stepped=true; }
  /* grey again. The wash is a step, so a replay or a seek back past it has
     to start from before it happened, and TK outlives any one run. */
  TK=0;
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
  } finally { live=false; seekTo=-1; haltAt=0; restarting=false;
              if(window.transportUI) window.transportUI(curStep,stepsN); }
}
async function sequence(){
  NQ=G.q.length;
  note();
  const me=++run;
  /* a run that is seeking starts unpaused whatever the button last said; it
     will stop itself the moment it reaches the step it was sent to */
  paused=false; atMark=false; if(window.pauseUI) window.pauseUI();
  /* and whether anybody has stepped is about THIS run: a fresh one plays
     through to the close, a rewound one is already being steered and keeps
     the last stop before the glass shuts */
  if(!restarting && seekTo<0 && !haltAt) stepped=false;
  /* a fresh run gets the camera back; a rewind keeps whatever view the
     person had turned it to, because they are still looking at it */
  if(!restarting) window.orbitHome();
  NODES.length=0; EDGES.length=0; HITS.length=0; LATE=null;
  lineMat.blending=THREE.AdditiveBlending; lineMat.needsUpdate=true;
  /* MEASURE THE STAGE FIRST.

     Everything below is decided from the stage's width and height: how many
     of the question's words fit on a line, how far back the camera stands,
     the proportions of the volume the haystack turns. None of it had been
     measured since page load, when the stage was still parked out of the
     thread at its fallback size, which is desktop-shaped. So a phone was
     being laid out as though its glass were nearly twice as wide as tall:
     seven words on one line that ran off both edges, type sized for a
     camera that was never going to be that close, and a volume with a
     desktop's proportions that stood the camera off four times too far.
     The tray is in the thread and has its height by the time this runs, so
     ask it. */
  resize();
  fitStage();
  /* Steps one and two seat the question's words with room around each for
     its neighbourhood. Six of those will not fit across a phone at a size
     anyone can read, so the line wraps, the way the question itself wraps in
     the bubble above. The camera is then backed off to hold whatever shape
     that came out as, which is what makes it fill the stage rather than
     float small in the middle of it. */
  /* At most two rows. The square-ish packing a phone was getting put a
     seven word question on three lines, which is two line breaks in a
     sentence somebody can read in one, and it made the sentence look like a
     block of text rather than a line of words. Half the question per row is
     the floor; more words per row also means a smaller camera scale, which
     is the other half of the same complaint. */
  resize();
  /* the width decides how far back the camera stands, and the rows then open
     out to use whatever height that leaves, rather than huddling in a band
     across the middle of a tall stage */
  /* the neighbourhoods carry ±110 of depth, which counts the same way */
  /* THE CAMERA COMES FROM THE TYPE SIZE, and the row is then fitted to the
     camera, which is the other way round from how this worked.

     Fitting the camera to the row meant the question's words were drawn at
     whatever size that distance happened to give: half as big again as any
     word anywhere else on a desktop, and barely nine pixels on a phone, out
     of the same line of code. Padding it was guessing at the symptom.

     A label's drawn size is its node size times a constant times REF over
     the camera distance times the pixel scale, and every term but the
     distance is known, so solve for the distance that draws the question at
     the size the rest of the sequence uses. The row then has to fit in
     whatever frame that leaves, which is what the gap is for: wide screens
     never reach the limit and keep the full gap, narrow ones close it up,
     and the words per line follow from the type rather than from a guess at
     how many will fit.

     The row is then laid out in the units it is read in, which are pixels.
     Choosing the columns by a rule of thumb and the gap by a world-space
     clamp put five words of a seven word question on one phone line with a
     gap narrower than the words, so they ran into each other: Whathappens-
     when. Measure the words at the size they will be drawn, give each a
     column as wide as the widest plus a gutter, and fit as many of those
     across the stage as there is stage. */
  const TYPE = 15.2;
  CAM2 = cl(1.26 * 12.5 * REF * PXS / TYPE, 430, 1500);
  /* pixels per world unit at that distance, which is how a world-space gap
     and a measured word width are talked about in the same sentence */
  const PPU = (VW/2) / (TANH() * CAM2 * (VW/VH));
  ctx.font = "600 " + TYPE.toFixed(1) + "px " + FONT;
  let widest = 0;
  for(let i=0;i<NQ;i++) widest = Math.max(widest, ctx.measureText(G.q[i].w).width);
  const pitch = widest + Math.max(22, TYPE * 1.5);
  /* a narrow pane takes fewer words to a row than it can strictly fit. The
     limit here is where the WORDS collide, and a row packed to that limit
     leaves each of them a share barely wider than itself -- so on a phone
     the question came out in a knot with every neighbourhood standing in
     the next one's place. Asking each word for about half as much room
     again breaks the line sooner, which costs nothing: a question over
     three rows reads as a question, a question in a knot does not. */
  const narrow = (VW/VH) < 1.2;
  COLS = cl(Math.floor(VW * .9 / (pitch * (narrow ? 1.55 : 1))), 1, NQ);
  /* and two lines rather than three where two will hold, because a sentence
     somebody reads in one go should not arrive as a block of text. Only
     where they fit: words running into each other is the worse fault, and
     the one this was. */
  const two = Math.ceil(NQ/2);
  if(!narrow && Math.ceil(NQ/COLS) > 2 && two * pitch <= VW * .95) COLS = two;
  const rows = Math.ceil(NQ/COLS);
  /* AND THEN IT FILLS THE GLASS.

     The gap was capped at a number, which is right for a question with
     enough words in it to reach the edges and wrong for every question
     without. Five words a hundred and eighteen apart sat in a huddle across
     a quarter of the pane with the other three quarters empty, and the step
     after it fills the pane completely: the same words, moments later, four
     times the size. That jump was reading as the cloud being a bigger thing
     rather than the same thing seen another way.

     So the row is given the width and the neighbourhoods are given the
     height. Each word gets a share of the row and its people reach about
     half a share either side, which is as wide as they can be before one
     word's company starts standing in another's. The type does not move,
     because the type is set by where the camera is and the camera has not
     moved: the same sentence at the same size, opened out to the edges of
     the thing it is sitting in. */
  const halfW = TANH() * CAM2 * (VW/VH);
  const halfH = TANH() * (CAM2 - KID_DEPTH);
  /* a narrow pane keeps a little more margin, because the neighbourhoods
     reach the same distance either side whatever the pane is and on a phone
     that is most of the way to the edge already */
  /* AND THE ROW IS MEASURED FROM ITS ENDS, NOT FROM A SHARE EACH.

     spread*halfW/COLS gives a row spanning (COLS-1) of those, which
     approaches the full width only when COLS is large: at three to a row it
     filled about half the pane and left a quarter empty either side, which
     is exactly where a narrow pane lands. Solved from what it is meant to
     be instead -- the outermost words sit FILL of the way to the edges --
     so a row of three and a row of seven both reach. */
  const FILL = (VW/VH) >= 1.2 ? .90 : .84;
  GAP = Math.max(pitch / PPU,
                 COLS > 1 ? FILL * 2 * halfW / (COLS - 1) : pitch / PPU);
  /* A neighbourhood is sized by the height its row has been given, and then
     held back by the gap so one word's people do not stand in the middle of
     the next word's. Held back, not fenced in: on a phone the row is barely
     eighty units wide a word and a neighbourhood that fits strictly between
     two of them is a dozen words in a knot. They are allowed to reach into
     each other, which is what depth is for, and what they did before any of
     this was parameterised. */
  const band = halfH * .92 / rows;
  /* .72 to .60 of the gap between two words of the question. At .72 two
     neighbouring pools reach almost exactly to each other, which is fine
     when they are one field and wrong when each is supposed to be standing
     in its own light: there was no dark anywhere between them for the
     falloff to fall off into. */
  /* .60 to .42 of the gap between two words of the question. A pool's
     furthest first-ring member sits at .72 of KIDR and a second-ring member
     further still, so at .60 the outer members of one neighbourhood were
     physically past the halfway line to the next and no amount of fading
     makes a word that is standing over there look like it belongs here.
     At .42 the whole pool, both rings, is inside its own half. */
  /* AND THE ROWS ARE SPACED BEFORE THE POOLS ARE SIZED, because the pool has
     to fit between them. Worked out the other way round, a pool took its
     height from the row's share of the glass while the rows themselves sat
     at type spacing, and on a phone -- three rows, tight leading, pools
     sized for a third of the pane each -- every neighbourhood was standing
     in the two next to it. That is the knot.

     A wide pane keeps type spacing: two lines of one sentence read as one
     sentence, and were four hundred pixels apart when this was a share of
     the pane. A narrow pane is tall, has the room and needs it, so there
     the type spacing is a floor rather than a ceiling and the rows open out
     to their share of the height. */
  const TT = TANH();
  const typePx = 1.15 * 12.5 * (REF / CAM2);   /* a question word, on screen */
  const perPx = (2 * CAM2 * TT) / VH;          /* and world units per screen px */
  /* and on a narrow pane the rows take their whole share rather than a
     floor of it. The pools hang off the rows, so where the rows sit is
     what decides whether the pane is used: three rows at 1.42 of their
     share left a third of the glass empty top and bottom while the words
     crowded the middle. The type spacing is still the thing being
     clamped, so a question that happens to be short still sets its lines
     close enough to read as lines. */
  ROWG = rows > 1
    ? (narrow ? cl(typePx * 2.6 * perPx, band * 1.9, band * 2)
              : Math.min(band * 2, typePx * 2.25 * perPx))
    : 168;
  /* .55 to .78 of the band: with the words further apart there is room for
     a pool as tall as it is wide, which is the shape a neighbourhood should
     be. Held under .42 of the gap so two in a row cannot touch, and under
     .46 of the row spacing so two in a column cannot either -- that second
     limit only where there IS a second row: at one row ROWG is a leftover
     placeholder of 168 and nothing to size a pool against. */
  /* THE RADIUS IS A HORIZONTAL MEASUREMENT. THE HEIGHT IS KIDUP'S JOB.

     It used to be held down by three things at once: how far apart the
     words are, how tall a row's share of the pane is, and the gap between
     rows. The last two are vertical limits being applied to a number that
     then gets STRETCHED vertically by KIDUP anyway, so the height was
     being paid for twice and the pools came out as a band across the
     middle of the glass with nearly half of it empty above and below --
     measured, 55% of the pane filled on a wide one.

     Horizontal crowding is the only thing that can decide the radius,
     because horizontally there is no second lever. The vertical room is
     handed to KIDUP below, which is the lever there IS for height. */
  KIDR = cl(GAP * .42, 40, 150);
  /* AND THEN THE ROW IS PULLED IN UNTIL THE OUTERMOST POOL FITS.

     The spread above places the WORDS, and a word at the far end of the row
     has a neighbourhood reaching a pool's radius past it -- so a row spread
     to the edges hangs half of its first and last neighbourhoods off the
     side of the glass. It cannot be solved in one pass, because the radius
     is itself held down by the spacing, so it is solved in two: place them,
     size the pools, and if the outside edge of the outside pool is past the
     pane, close the row up by exactly the overlap and re-size. */
  if(COLS > 1){
    const edge = GAP * (COLS - 1) / 2 + KIDR, lim = halfW * .97;
    if(edge > lim){
      GAP *= Math.max(.45, (lim - KIDR) / Math.max(1, edge - KIDR));
      GAP = Math.max(GAP, pitch / PPU);
      KIDR = cl(GAP * .42, 40, 150);
    }
  }
  /* and it is an oval, not a column. The height is there to be used, but a
     word whose people are stacked straight up and down reads as a list of
     them rather than as a place. */
  /* and it is sized by the room it has, not by a cap that stopped meaning
     anything. KIDR is held down by GAP, the horizontal spacing between two
     words of the sentence, which is right: neighbourhoods must not collide
     sideways. But the ceiling of 1.9 on the stretch then left the vertical
     room unused, and measured across five questions every word in the step
     sat between 18% and 82% of the glass with a fifth of the pane empty
     above the field and a fifth below. The furthest neighbour now reaches a
     stated fraction of the band instead. */
  /* capped at 1.5, not 3. The stretch was filling the pane's height with a
     pool that is meant to read as a neighbourhood around a word, and at 3
     a cluster is three times taller than it is wide: the words furthest
     from their own word are directly above and below it, which is the one
     direction where they are also nearest to nothing. Round pools separate
     from each other side to side, which is the direction the sentence runs
     in and the direction the separation has to be read. */
  /* AND HERE THE HEIGHT IS SPENT.

     The cap was 1.5, which on a wide pane was binding every time: the
     radius is set by how close the words are to each other, a wide pane
     puts them close, and a pool an inch across stretched half as much
     again is still an inch and a half of a pane four inches tall.

     What it is allowed to be now is whatever fills the room: the row's
     share of the height, or the gap to the next row where there is one,
     with a ceiling only to stop a neighbourhood reading as a column rather
     than a place. The .72 is where the outermost ring of a pool sits, so
     this is solving for the real edge of the thing rather than its
     nominal radius. */
  const vroom = rows > 1 ? ROWG * .46 : band * .88;
  KIDUP = cl(vroom / (KIDR * .72), 1, 2.6);
  /* AND TWO LINES OF ONE SENTENCE SIT LIKE TWO LINES OF ONE SENTENCE.

     This was band*2, and band is a share of the pane's height, so on a
     narrow window -- where the tray is taller than it is wide and the
     question is the only thing that wraps -- the two halves of one sentence
     ended up most of the pane apart. Four hundred pixels of black between
     "what happens when you" and "heat water", which is not a sentence on
     two lines, it is two sentences.

     Line spacing in type is set by the type, so it is set here by the type:
     by what a word of the question actually draws at, which is REF over the
     standoff, carried back into world units through the same lens. Two and
     a quarter times the cap height, the way a paragraph is set. GAP was the
     first thing tried and it is not a measure of type at all -- it is how
     far apart the words are spread across the width, which on a narrow pane
     is enormous, and 1.9 of it was still three hundred pixels of black
     between two halves of one sentence. The share of the pane stays as a
     ceiling for the wide case. Neighbourhoods may now overlap between rows,
     which they are expressly allowed to do: that is what the depth is for,
     and it is what they did before any of this was parameterised. */
  CAMR=CAM2; CAMA=0; CAMB=0; CAMY=0; LOOK=V3(0,0,0); BOXR=[RX,RY,RZ];
  AUTO=false; ORBA=0; ORBP=0; FITW=null; FITR=1;
  SPOT=0; REVEAL=1; ALLLAB=0; LABDN=false;
for(const e of EDGES) e.__g0=undefined;
for(const n of NODES){ n.rad=undefined; n.hueL=undefined; n.__ka=undefined;
  n.__o0=undefined; n.__s0=undefined; }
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
       from where the paragraph would live.

       And the column is the one the THREAD gives a reply, asked for rather
       than worked out again here. This had its own rule, min(760, viewport),
       which agrees with the page's on a desktop and disagrees with it by
       eighty pixels on a phone: the fold aimed the cursor at the edge of the
       glass while the first word landed a gutter inside it, so on a narrow
       screen the whole network zipped up to a point off the side of the
       column. Two rules for one measurement is one rule too many. */
    const colW=Math.min(VW,
      (window.replyColW&&window.replyColW())||Math.min(760,VW));
    /* and down: just far enough to clear the shadow under the upper door and
       leave the candidates a row above the line, and no further. The answer
       lands at the TOP of where the tray was once the tray is gone, so every
       pixel lower than this is a pixel the sentence has to travel when the
       glass hands it over. */
    /* High up the glass. The seam follows this line, and so does the gap the
       answer keeps when the tray goes, so every pixel further down is a
       pixel of empty space left above the answer in the finished thread. */
    /* HOW FAR DOWN THE GLASS THE ANSWER IS WRITTEN. It is also, exactly,
       how far the finished answer ends up below the question: the gap the
       close preserves is the gap the writing was given. At .86 that was
       forty-two pixels of empty glass above the first line, kept forever.
       Enough to keep the first line off the top edge, and no more. */
    const FY=.91;
    CARET=V3(-hW*(colW/VW), hH*FY, 0);
    /* and the same line, as a fraction of the way down the glass, for the
       page to split the doors on. They were meeting in the middle while the
       answer was written up here, so the tray shut below its own contents. */
    CARETF=(1-FY)/2;
  }
  const K=buildCloud();
  buildHues(lay, recs.map((r,j)=>r.role===0?j:-1).filter(j=>j>=0));

  /* the question, as it was typed. The page has already put it in the thread
     and faded it up, on the press; this rebuilds the per word elements so a
     replay starts from unmarked words, and leaves the bubble showing. */
  const qel=$("q"); qel.innerHTML="";
  const marks=G.prompt.split(/(?=\s)/).map(w=>{
    const b=document.createElement("b"); b.textContent=w; qel.appendChild(b); return b;});
  qel.style.opacity=1;
  await sleep(300); if(me!==run) throw ABORT;

  /* ---------- 1 · the words come across ---------- */
  mark(me,1,"1 / 7");
  stage(1,"Tokenize");
  hud("splitting the prompt into the pieces the model has words for");
  const sr=stageEl.getBoundingClientRect();
  words.forEach((n,i)=>{
    const mk=marks.find(b=>b.textContent.trim()===recs[i].w)||marks[i];
    const r=mk.getBoundingClientRect();
    const st=s2w(r.left+r.width/2-sr.left,r.top+r.height/2-sr.top);
    n.h.copy(st); n.from=st.clone(); n.to=recs[i].p2.clone();
    setTimeout(()=>mk.classList.add("sent"),i*110+60);
  });
  /* and the lid's seam goes on the line they are being sent to, now, while
     it is still shut and before they start falling. See aimSeam. */
  if(window.aimSeam){
    /* AND HOW TALL THE GAP HAS TO BE, WHICH IS NOT ALWAYS ONE LINE.

       The text layer is clipped to a band at the seam so that the rest of
       the words are not seen floating over a shut lid. That band was a
       fixed 26px either side, which is a line of type and was right for
       every question that fits on one. Narrow the window until the question
       wraps and it is wrong in the worst way: the first line sits above the
       band and the second below it, both clipped to nothing, so the lid
       looks shut and empty and the sentence simply never arrives. Only the
       seam itself is visible, sliding across a black pane.

       So the band is measured rather than assumed. The words are being sent
       to known places, the same projection that gives the seam its height
       gives their spread around it, and the half-band is whichever of them
       ends up furthest from the seam plus a glyph's worth of room. One
       line, and it comes out near enough the old number to be the old
       behaviour; two, and it opens to hold both. */
    let sy=0, nn=0; const ys=[];
    for(const w of words){
      if(!w.to) continue;
      const y=(-w.to.clone().project(cam).y*.5+.5);
      ys.push(y); sy+=y; nn++;
    }
    const mid=nn?sy/nn:.5;
    let far=0;
    for(const y of ys) far=Math.max(far,Math.abs(y-mid));
    window.aimSeam(mid, far);
  }
  await clock(NQ*110+620,(_,el)=>{
    words.forEach((n,i)=>{
      const k=out(cl((el-i*110)/560));
      n.h.lerpVectors(n.from,n.to,k); n.op=k;
    });
  });
  if(me!==run) throw ABORT;
  marks.forEach(b=>b.classList.add("sent"));

  /* THEN THE SENTENCE WARMS, THE LINE IS STRUCK UNDER IT, AND ONLY THEN
     DOES THE LID PART.

     Three things that used to happen at once, or in the wrong order. The
     question arrives in the plain ink everything else is set in, so for a
     moment it is just text; it takes the accent, which is what marks it as
     the thing this whole sequence is about; the line is drawn along the
     line it is sitting on, with the pulse running down it on the page's own
     clock; and that line then divides. Each step is caused by the one
     before it, which is the whole argument of the opening: this is your
     sentence, this is the surface it is resting on, and here is what is
     behind that surface. */
  /* AND EACH WORD TAKES THE COLOUR AS THE LINE REACHES IT.

     These were two moves: the sentence warmed, all seven words together,
     and then the line was struck under it. Two statements of the same fact,
     one after the other, and the first of them arriving from nowhere -- the
     words simply became orange, for no reason the screen had given yet, and
     the line then turned up to explain it after the fact.

     One move. The line is drawn from the left and each word lights as the
     leading edge arrives at it, so the stroke is visibly what is colouring
     them. Which means the two have to agree about where that edge is at
     every instant: the stroke is a CSS transform and this is a clock in
     here, so the easing on both is linear and the durations are the same
     number. Anything cleverer and they drift apart, and a word lighting
     slightly before the line gets there is the whole effect gone. */
  {
    const xs=words.map(n=>{
      const v=(n.to||n.h).clone().project(cam);
      return cl(v.x*.5+.5);
    });
    if(window.drawSeam) window.drawSeam();      /* fired, not awaited */
    await clock(1180,(_,el)=>{
      const t=cl(el/540);                        /* matches the stroke */
      words.forEach((n,i)=>{ n.warm=cl((t-xs[i])/.13); });
    });
    if(me!==run) throw ABORT;
  }

  /* ---------- 2 · each word inside its neighbourhood ---------- */
  mark(me,2,"2 / 7");
  stage(2,"Embedding");
  hud("each piece looked up on its own, in a table, with nothing yet "
     +"passing between them");
  /* The whole neighbourhood, not the ten closest. This was the second cap on
     the same thing: the recorded set was being thinned to fit a narrow screen
     and then thinned again here, so a phone was showing six of thirteen. A
     neighbourhood with its far side cut off is a direction, not a
     neighbourhood. */
  const shown=new Map();
  {
    const byW=new Map();
    kids.forEach(r=>{ if(r.ring!==2) byW.set(r.w,r); });
    G.q.forEach((d,i)=>{
      kids.filter(r=>r.parent===i).forEach(r=>{ shown.set(r,1);
        /* a second ring word is joined to the word that brought it, which is
           the whole claim of having one: these are not more neighbours of
           the question, they are neighbours of its neighbours */
        const from=r.ring===2?(byW.get(r.pw)||{}).n:words[i];
        if(!from) return;
        const e=mkEdge(from,r.n,GREY,0,r.rel); r.e2=e; });
    });
  }
  const STEP=230;
  /* THE NEIGHBOURS ARRIVE GREY AND THEN TAKE THEIR COLOUR.

     A word's neighbourhood is a lookup: these are the words that sit near it
     in the embedding, and arriving as plain grey type is what a lookup
     result looks like. But where each of them sits is also what decides its
     colour in the step after this, and that step was opening on a full
     spectrum from nothing, which is the one hard cut left in the sequence.

     So the colour arrives here, a moment behind the word, on the same wheel
     the haystack uses. The embedding step fills in: grey words appearing
     around the question, then colour washing into them where they stand. By
     the time the volume forms there is nothing to introduce, and the story
     the sequence tells in colour runs clean from end to end. Clay and white
     for the sentence, the spectrum for the space it is being read in, and
     clay again when the whole of it folds into a cursor. */
  /* TWO BEATS, NOT ONE BLURRED INTO ITSELF.

     The colour used to follow each word's own arrival, four hundred
     milliseconds behind it. So the colour was staggered because the words
     were staggered, and with six neighbourhoods coming in across a second
     and a half there was never a moment when one thing was happening: words
     landing on the left while colour washed through the middle while more
     words landed on the right. Everything was moving and nothing was
     legible.

     They are separated. First the networks arrive, left to right, in grey,
     which is the whole of the first idea: here is a word, here are the words
     that sit near it. Then a second of nothing, which is what lets the first
     idea finish. Then the colour, all of it at once, as a single move across
     the whole picture, which is the second idea on its own: and here is
     where all of them sit in the space. One beat each, in the order the two
     ideas go in. */
  /* shorter, and with half the camera travel over it, which makes the move
     itself slower. The step was holding a reader on one arrangement for two
     and a half seconds to say a thing that is plain within one. */
  const APPEAR=(NQ-1)*STEP+620, HOLD=760, SWEEP=780, TINT=520;
  /* WHERE EACH WORD SITS ACROSS THE FRAME, 0 at the left edge and 1 at the
     right, so the colour can cross the picture as a wipe rather than come up
     everywhere at once. All at once said the right thing and said it flatly;
     a wipe says the same thing and says it in the direction everything else
     in this step is already moving. */
  {
    let lo=Infinity, hi=-Infinity;
    kids.forEach(r=>{ if(!r.p2) return;
      if(r.p2.x<lo) lo=r.p2.x; if(r.p2.x>hi) hi=r.p2.x; });
    const sp=(hi-lo)||1;
    kids.forEach(r=>{ r.wx=r.p2?cl((r.p2.x-lo)/sp):.5; });
  }
  /* THE NEIGHBOURHOODS ARE ALREADY STANDING THERE WHEN THE LID OPENS.

     They used to arrive after it: the doors parted onto an empty space and
     then, over about two seconds, each neighbourhood faded up in turn. Two
     reveals, one after the other, and the second one undoing the point of
     the first -- if the doors uncover nothing, they are a transition, and
     everything the opening was rebuilt to say is said and then taken back.

     So they are put in place first, at full strength, behind a lid that is
     still shut. The doors then part and the words are simply there as each
     edge passes them, which is what uncovering something means. The
     question itself is at the seam, so it is visible from the first frame
     and never hidden; everything else is revealed in the order the edges
     reach it, outward from the sentence. */
  /* the embedding stage, lit as seven separate lookups, and already at the
     start of its reveal before the panels move. REVEAL is left at 1 by the
     reset, so the pools were laid out complete, shown complete through the
     opening, and then collapsed to their innermost ring the instant the
     clock below took over and set REVEAL to .14. Appear, vanish, come back:
     three events where there is one. */
  /* and fully out before the panels move. The doors already wipe the text
     layer open from the seam, which IS the reveal and is the reason the
     doors are there; a second reveal expanding inside the first just took
     the pools away again and handed them back. */
  SPOT=1; REVEAL=1;
  /* ONE SCALE FOR THE WHOLE SENTENCE, SET BY THE POOLS THEMSELVES.

     Each pool used to be scaled against its own furthest member, so every
     pool's nearest word came out at full strength and its outermost at the
     floor, whatever the pool's actual size. Brightness then said where a
     word sits within its own ring and nothing else -- and a reader does not
     read it that way. They look across the sentence and conclude that the
     bright clusters are the words with more close relatives, which is a
     claim the drawing was not making and could not support. Asked exactly
     that about "what" and "fridge".

     A single fixed reach was tried before and is in the note below: the
     rings are different sizes, so more than half of every pool went past it
     and disappeared. The median of the pools' own reaches is neither. It is
     a real number taken from this sentence, it sits in the middle of the
     distribution so no pool is pushed out of range, and it is the same for
     all of them -- so a pool whose words really are closer in than most now
     reads brighter than most, and the comparison the eye is already making
     becomes a true one. The 1.3 is headroom: without it every pool looser
     than the median saturates at the floor together. */
  const REACH=(()=>{
    const fs=[];
    G.q.forEach((d,i)=>{
      const sp0=seat(i);
      const mine=kids.filter(r=>r.parent===i&&shown.has(r)&&r.p2);
      let f=0;
      mine.forEach(r=>{
        const dz=r.p2.z*.15, dy=(r.p2.y-sp0.y)/Math.max(KIDUP,1), dx=r.p2.x-sp0.x;
        const d2=Math.sqrt(dx*dx+dy*dy+dz*dz);
        if(d2>f) f=d2;
      });
      if(f>0) fs.push(f);
    });
    if(!fs.length) return 1;
    fs.sort((m,n)=>m-n);
    return Math.max(1, fs[fs.length>>1]*1.3);
  })();
  G.q.forEach((d,i)=>{
    words[i].warm=1;
    /* the HORIZONTAL reach, because the ellipse below takes the upright
       stretch from KIDUP itself. kidReach() is already the vertical one, so
       using it here squared the stretch and spread the light over so much
       of the pane that none of it was visible anywhere. */
    words[i].rad=0;          /* the word itself is always out */
    /* HOW FAR OUT EACH ONE ACTUALLY IS, MEASURED, AND AGAINST ITS OWN POOL.

       This was read off relatedness, on the reasoning that relatedness is
       what decides the radius a neighbour is placed at. True of the first
       ring and false of the second: a neighbour-of-a-neighbour is put out
       along the line from its own word, so it can land close to the question
       word on screen while its relatedness says it is far, or the reverse.
       That is the "nearer but dimmer and smaller" -- the drawing was lighting
       them by a number that had stopped describing where they were.

       So the distance is taken from the position. The upright stretch is
       divided back out, so an ellipse of words measures as a circle and the
       falloff is round rather than squashed; depth counts for less than
       width, because perspective is already making near words big and far
       ones small and counting it fully here would charge them for it twice.

       Normalised against the furthest member of THAT pool rather than
       against a fixed reach. A fixed one was tried and more than half of
       every pool came out at or past the rim and went invisible -- the
       rings are different sizes, so there is no single number that is the
       edge of all of them. Per pool, the outermost word is always the one
       that fades out and the nearest is always full strength, which is both
       what separates one pool from the next and what the brightness is
       meant to be saying. */
    const sp0=seat(i);                 /* x and y only: a seat has no depth */
    const mine=kids.filter(r=>r.parent===i&&shown.has(r)&&r.p2);
    const dist=new Map();
    let far=1;
    mine.forEach(r=>{
      /* .42 to .15. Depth is in the layout to give the pool a front and a
         back, not to say how related anything is -- that is the radius's
         job and the radius is doing it. At .42 a word beside its question
         word but parked at the back measured as far, so it was drawn small
         and faint while visibly close, which is the one reading this pool
         must never give. Nineteen parts of the distance in twenty are now
         the two axes the relatedness can actually be seen in. */
      const dz=r.p2.z*.15, dy=(r.p2.y-sp0.y)/Math.max(KIDUP,1), dx=r.p2.x-sp0.x;
      const d=Math.sqrt(dx*dx+dy*dy+dz*dz);
      dist.set(r,d); if(d>far) far=d;
    });
    mine.forEach(r=>{
      r.n.rad=cl(dist.get(r)/REACH);
      /* and both brightness and size follow that one number, so each pool
         reads outward from its own word on both at once */
      r.n.op=.30+(1-r.n.rad)*.52; r.n.dr=.40; r.n.am=6.5;
      r.n.size=.84+(1-r.n.rad)*.40;
      if(r.e2) r.e2.op=0;
    });
  });
  if(window.partDoors){ await window.partDoors(); if(me!==run) throw ABORT; }

  /* and these are the words the camera is not allowed to lose. The camera
     no longer moves in this step, so there is nothing here for the servo to
     correct -- which is the point of leaving it in: it costs a handful of
     projections a frame and it is the only thing standing between a narrow
     window, or a long question, and a word off the side of the glass. */
  FITW=words.map(n=>n.h); FITM=.84;
  await clock(HOLD+SWEEP+TINT+180,(_,el)=>{
        /* THE REVEAL IS THE ANIMATION, AND THE CAMERA HOLDS STILL.

       There was a camera move here: a spiral, out and around and down. It
       was a good move and it was describing the wrong thing. A camera
       travelling around an arrangement says LOOK AT THE SHAPE OF THIS, and
       the shape is the one part of this stage that carries no claim --
       where a neighbourhood is parked on the screen is a layout decision,
       and the piece says so. The move was selling the invented half.

       What is actually happening here is a lookup, and a lookup has a
       natural shape of its own: nearest first, then further out. So the
       word arrives with the handful of things closest to it and the circle
       widens from there, in every pool at once. A reader watches each word
       acquire its company in order of how close it is, which is the order
       the table itself is in, and the thing that moves is the thing the
       measurement is about.

       It also sets up the next stage properly. Seven circles widening at
       once and never touching, then the walls coming down: that reads as
       the moment the words start reaching each other, which is exactly
       what attention is and exactly when it happens. */
    CAMA=0; CAMB=0; CAMY=0;
    G.q.forEach((d,i)=>{
      const t0=0, k=1;
      /* AND THE QUESTION STAYS ORANGE.

         This ramped each of them from nothing back up to the accent, which
         made sense when the accent first arrived here. It does not now: the
         line was struck through the sentence before the lid opened and the
         sentence took the accent then. Running the ramp again dropped all
         seven words back to plain ink and brought them up a second time, so
         the colour that was supposed to mark them as the subject of the
         whole sequence flickered off and on at the first step after it
         arrived. It is already 1. Leave it. */
      kids.filter(r=>r.parent===i&&shown.has(r)).forEach(r=>{
        const j=recs.indexOf(r);
        /* AND THE BRIGHTNESS IS NOT SET AGAIN HERE.

           Two formulas were writing to the same two numbers. The measured
           one -- distance from the word, per pool, which is what the
           translucency is FOR -- was worked out once before this clock
           started, and then every frame of the clock overwrote it with the
           older relatedness one, and when the clock ended the measured
           values came back. So the pools were revealed at one brightness,
           held it for the whole opening, and changed to another the
           instant the doors finished: the snap.

           There was never an animation in the overwritten version -- k is
           1 throughout, so it was a constant being written over a constant
           -- which is what makes this a deletion rather than a merge. The
           doors open on words that are already at the brightness and size
           they are going to keep. */
        r.n.dr=.40; r.n.am=6.5;
        /* its own place in the wipe, which only starts once every word of
           every neighbourhood is already standing there */
        const t0c=APPEAR+HOLD+r.wx*SWEEP;
        const c=io(seg(el,t0c,t0c+TINT));
        if(c>0&&HUEA[j]!==undefined){ r.n.hue=HUEA[j]; r.n.hueS=SATA[j]*c; }
        /* AND NO LINE DRAWN TO IT. A neighbourhood is not a network. These
           words are near this one in the embedding and that is the entire
           claim; a stroke joining them states a relation of some particular
           kind, which is more than the measurement says and more than the
           caption above it says. Nearness is the only thing being shown
           here, so nearness is the only thing drawn. The strokes arrive in
           the step that has earned them, where words really are acting on
           each other. */
        if(r.e2) r.e2.op=0;
      });
    });
  });
  FITW=null; FITR=1;
  if(me!==run) throw ABORT;
  await sleep(900); if(me!==run) throw ABORT;

  /* ---------- into the box ---------- */
  /* The near-neighbour web, built now and brought up by the haystack. */
  {
    const live=recs.map((r,j)=>j), made=new Set();
    const join=(i,j,w)=>{
      const key=Math.min(i,j)+":"+Math.max(i,j);
      if(made.has(key)) return; made.add(key);
      const e=mkEdge(nodes[i],nodes[j],GREY,0,w); e.layer=0;
      /* how far through the step this one gets made: shortest first. See
         the note where layer-0 edges are brought up. */
      e.len=lay[i][0].distanceTo(lay[j][0]);
    };
    live.forEach(i=>{
      live.map(j=>j===i?null:{j,d:lay[i][0].distanceTo(lay[j][0])}).filter(Boolean)
        .sort((p,q)=>p.d-q.d).slice(0,4).forEach((o,k)=>join(i,o.j,.62-k*.11));
    });
    const L0=EDGES.filter(e=>e.layer===0).sort((a,b)=>a.len-b.len);
    L0.forEach((e,k)=>{ e.seq=L0.length>1?k/(L0.length-1):0; });
  }
  /* There is no box any more, and no step for one.

     Between the embedding and the haystack there used to be a beat of its
     own: a wireframe cube drawn around the cloud, forty-six stubs reaching
     out to land on its faces, and the camera pulling back to take it all in,
     under the caption "960 dimensions, projected down to 3". It was the
     best-looking thing in the sequence and it said nothing. The box is not
     in the model. The faces are not boundaries of anything. The stubs touch
     a wall that does not exist. It was a frame drawn around a picture to
     announce that the picture was a picture.

     Worse, it cost the handover. The words left their neighbourhoods, flew
     into a box, sat in it for a beat, and only then began the step that the
     neighbourhoods were the whole point of. Now the embedding runs straight
     into the haystack: the same words the sentence just looked up fold into
     the volume and the first needle comes round, in one move, with the
     neighbourhood lines from step two still attached. */
  recs.forEach(r=>{ if(r.e2) r.e2.op=0; });

  /* ---------- 3 · needles in the haystack ----------

     This used to be two steps. One turned the cloud along the directions
     three different attention heads read with, which was handsome and read as
     decoration. The next showed the company each word keeps changing with
     depth, which is the actual claim of the piece and read as a list. They
     are halves of one move, and cutting them apart is what made the first
     meaningless and the second dull.

     So: one volume, and the camera inside it. The arrangement is a real
     attention head's reading of the space, which is where the first step's
     content went. The question's six words are scattered through it a little
     larger and a little warmer than everything else, already wearing the
     neighbourhoods step two drew, because they are in a space where that head
     holds neighbours together. Needles in a haystack.

     A beat is one needle. The whole volume turns, the short way round, until
     that word is facing you, and then it lights. The neighbours the embedding
     gave it brighten where they stand, in grey, because they were already
     there before this sentence existed. The words this SENTENCE puts in its
     company arrive from elsewhere in the volume along orange lines, each
     dragging a grey trail back to where it was found. That contrast, grey
     already-there against orange newly-arrived, is the whole of what the old
     company step was saying, in one frame instead of four.

     And where capture-ctx's ablation says another word in the question is
     what put them there, the line is drawn between the two words and the
     caption names the bridge. Those numbers come from replacing a word with
     neutral tokens of the same length rather than deleting it, so what is
     measured is the word's meaning and not the hole it leaves. Without
     "heat" in the sentence, "water" keeps company with rivers and moisture.
     With it, water keeps company with oil. */
  mark(me,3,"3 / 7");
  if(window.glint) window.glint();   /* a change of room */
  stage(3,"Attention");
  {
    const C=(G.ctx&&G.ctx.words&&G.ctx.words.length)?G.ctx:null;
    const QW=G.q.map(d=>d.w);
    const qIdx=recs.map((r,j)=>r.role===0?j:-1).filter(j=>j>=0);
    /* A BEAT IS A WORD THAT CARRIES MEANING.

       Every word of the question used to get one, and the closed-class ones
       were the worst thing in the step. "the" in "Why is the sky blue?" came
       round, lit, and pulled in water, writing, green and honey, with a line
       from "Why" claiming responsibility for the green. None of that is
       wrong as a measurement: it is what the top of the stack holds over a
       determiner, which is nothing lexical, so the ranking against a pool of
       nouns is noise and reads as noise. Meanwhile "sky" focusing "blue" on
       "orange", which is the sunset and is the best thing the step has to
       say, went past at the same weight as the honey.

       So determiners, the copula and its auxiliaries, and bare pronouns do
       not get a beat. They are still in the haystack, still carry the rule
       under them that marks them as the sentence's own, and still act on
       other words where the ablation says they do: "the" moves "sky" toward
       "clouds", which is real. They simply do not get a turn in the middle
       asking to be read for meaning they do not have. */
    const DULL=/^(the|a|an|is|are|was|were|be|been|am|do|does|did|has|have|had|will|would|can|could|of|to|it|its|they|them|we|us|you|your|he|she|his|her)$/i;
    const beats=qIdx.map((j,i)=>i).filter(i=>!DULL.test(QW[i]||""));
    const BEATS=beats.length>=2?beats:qIdx.map((j,i)=>i);
    const byW=new Map();
    recs.forEach((r,j)=>{ if(r.role===3||!r.w) return;
      const k=r.w.toLowerCase(); if(!byW.has(k)) byW.set(k,j); });

    /* The volume the haystack turns is its OWN, not the box the cloud was
       drawn in. Normalised against its own extent rather than against RX, RY
       and RZ, because those can be left over from a stage measured before
       the tray had its height: on a phone they were still the proportions of
       a wide desktop slot, which stood the camera off at four times the
       distance it needed and squashed a hundred and thirty words into a
       band. Measured from the words themselves, there is nothing to be stale
       about.

       Then given the shape of the slot it is being shown in. The rotation
       happens in normalised coordinates and the scaling after it, so the
       silhouette is these half-extents at every angle: no slab swinging
       around, and the volume fills the tray on a phone and on a desktop by
       the same arithmetic. */
    const HSN=nodes.map((n,j)=>lay[j][0].clone());
    {
      /* on the ninety-second percentile, not the furthest word: one outlier
         three times further out than the rest sets the scale and pulls the
         whole cloud into the middle of the frame behind it */
      const m=k=>{ const a=HSN.map(v=>Math.abs(v[k])).sort((p2,q)=>p2-q);
        return Math.max(1e-3,a[Math.floor(a.length*.92)]); };
      const mx=m("x"), my=m("y"), mz=m("z");
      HSN.forEach(v=>v.set(cl(v.x/mx,-1,1), cl(v.y/my,-1,1), cl(v.z/mz,-1,1)));
      /* AND WHERE EACH WORD STANDS IN THE COLOUR WASH: ROUND THE WHEEL,
         NOT ACROSS THE PICTURE.

         The front used to run left to right, which gives the wash an edge
         -- better than a dimmer -- but puts no meaning in the direction it
         travels. A word's hue is its direction round the axis the camera
         orbits, so ordering the front by hue makes sweeping the spectrum
         and sweeping the volume the same sweep: colour turns through the
         space, starting at clay, where the first needle's own region is
         seated and so where the sentence already is, and running once
         round the wheel. The thing a reader watches cross the volume is
         then a true statement about the volume -- these words are over
         here and those are over there, in the one direction the space is
         organised in -- rather than a decorative front moving across it. */
      HSN.forEach((v,j)=>{ if(!nodes[j]) return;
        const h=HUEA[j];
        nodes[j].tx = h===undefined ? .5 : ((h-CLAY_H)%360+360)%360/360; });
      /* THE SENTENCE SITS IN THE MIDDLE AND ITS COMPANY MOVES WITH IT.

         The relaxation puts a question word wherever its pulls put it,
         which is often near the rim, and a step that then turns the volume
         to look at each of them in turn spends most of its time with the
         sentence spread across the far edges of the glass and the middle
         occupied by whatever happened to land there. The words the step is
         about should be the words you can see.

         Each question word is drawn two thirds of the way in towards the
         centre, and everything the relaxation put around it is carried the
         same distance in the same direction. That is a rigid move per
         neighbourhood, so no word changes its position relative to its own
         word, the clusters keep their shape and their spacing, and nothing
         that the layout is claiming is altered: only where each cluster as
         a whole is parked. What stays out at the rim is the pool that
         belongs to no word in the sentence, which is what the rim is for.
         Those are the ones meant to pass in and out of view. */
      {
        const own=new Map();            /* node -> the question word it is of */
        recs.forEach((r,j)=>{ if(r.role===1&&r.parent>=0) own.set(j,r.parent); });
        /* .36 to .60. The volume was reading as a ring with a hole in it:
           the sentence's words had been pulled off the rim but not far
           enough to meet in the middle, so the eye found a band of
           clusters round the outside and nothing at the centre of the one
           thing the whole step is about.

           This is still a rigid move per neighbourhood -- the cluster
           travels as a body, nothing inside it changes -- so what is being
           altered is where a cluster is parked and not one measured
           relation within it. The words belonging to no question word stay
           exactly where they were measured, which is what keeps the rim
           out at the rim: the far company is as far as it ever was, and the
           sentence it belongs to is now gathered in the middle of it. */
        const IN=.60;                   /* how far in each cluster is drawn */
        const sh=qIdx.map(j=>HSN[j].clone().multiplyScalar(-IN));
        qIdx.forEach((j,i)=>HSN[j].add(sh[i]));
        own.forEach((par,j)=>{ if(sh[par]) HSN[j].add(sh[par]); });
        HSN.forEach(v=>v.set(cl(v.x,-1,1), cl(v.y,-1,1), cl(v.z,-1,1)));
      }
    }

    /* ---------- THE SPACE HAS COLOUR IN IT ----------

       Two colours were doing all the work: clay for what the sentence is
       acting on, grey for everything else. That is enough to say which word
       is in focus and nothing at all about where in the space it sits, and
       where in the space it sits is the only thing this step is about.

       So the volume is a colour wheel. A word's hue is the DIRECTION it
       lies in from the centre of the head's own reading of the space, taken
       around the axis the camera orbits, and its saturation is how far out
       it is: a word near the middle is barely tinted because it is barely
       characterised, and one at the edge is firmly somewhere. Turn the
       volume and you turn through the spectrum, which is a true statement
       about it, because turning the volume is turning through the
       directions this head reads with.

       The wheel is seated so the first needle's own region lands on clay.
       The sentence arrives out of step two in clay, and if the space it
       arrived into were coloured arbitrarily, the first thing it did would
       be to lurch. It opens in the house colour and the spectrum spreads
       away from there. */
    /* worked out before step two ran, so the embedding could colour its
       words in with it; the same arrays, read again here */
    const HUE=HUEA, SAT=SATA, off=HOFF;
    {
      /* AND THE SAME WHEEL IS HANDED TO THE WRITING.

         Every word the model offered as a next word is in the recording's
         axes table, because capture wrote one there for all of them, so a
         candidate has a real position in this head's space exactly as the
         words standing in the volume do. That means the last step can be
         coloured by the same rule as this one, out of the same numbers,
         rather than by a second scheme that happens to look similar.

         What it gives is worth having: the field of words the model is
         choosing between is spread across the spectrum, so you can see at a
         glance that it is choosing between different regions of the space
         and not between six shades of the same thought, and the word it
         takes carries the colour of where it came from into the sentence. */
      /* and the web is told, once: an edge reads its endpoints' colours
         straight off the nodes rather than being recoloured every frame */
      for(let j=0;j<nodes.length;j++){
        const v=hsl(HUE[j],cl(SAT[j]*.9,.10,.56),.56);
        nodes[j].hc={r:v[0]/255,g:v[1]/255,b:v[2]/255};
      }
      const SX=HNX?RX/HNX:1, SZ=HNZ?RZ/HNZ:1, AXH=HUEAX, HI3=HUEHVI*3;
      /* and a word is looked up by its letters, not by its capitals. The
         cloud's table holds the word as the recording spelled it, and the
         same word opens a sentence in a branch: "Steam" and "steam" are one
         position in the space and must be one colour. */
      const LOW={};
      const relow=()=>{ for(const k in AXH){ const l=k.toLowerCase();
        if(!(l in LOW)) LOW[l]=AXH[k]; } };
      relow();
      window.hueOf=(w,li)=>{
        const t=(w||"").trim();
        const a=AXH&&(AXH[w]||AXH[t]||LOW[t.toLowerCase()]);
        if(!a||a.length<HI3+3) return null;
        const x=cl(a[HI3]*SX,-1,1), z=cl(a[HI3+2]*SZ,-1,1);
        const h=Math.atan2(x,z)*DEG+off;
        const sa=cl(Math.hypot(x,z)*.80,.12,.64);
        return "rgb("+hsl(h,sa,li===undefined?.62:li).join(",")+")";
      };
      /* and the branch vocabulary joins the same table when it arrives, so
         there is one colour rule in the piece rather than two that agree. A
         word already measured here is left alone: the cloud's own numbers
         are the ones the layout is built from. */
      window.addHues=ax=>{ if(!AXH||!ax) return;
        for(const w in ax) if(!AXH[w]) AXH[w]=ax[w];
        relow(); };
      if(window.PENDHUE) window.addHues(window.PENDHUE);
    }
    /* wider than the pane, so the sides are a crop and not an edge. Safe to
       do now in a way it was not before: with 2.5x the words in the room,
       spreading them wider no longer thins it out to a void. */
    /* and the box is bigger than the pane it is seen through, so there is
       always more of it outside the glass than inside. Grown in width and
       height rather than in depth: depth is where the fade lives, and a box
       much deeper than it is wide puts most of its words in the haze at one
       end or the other instead of out past the edges of the frame. */
    /* THE ROOM IS BUILT FROM THE FRAME, NOT FRAMED AFTER IT IS BUILT.

       These were three numbers chosen by eye and then a camera placed to
       take them in, and the arithmetic of that placement is why a third of
       the glass was empty. The width had been pushed out 1.62x, so the
       width decided the standoff, and at that standoff the height filled
       only 59% of the pane. Measured across five questions, every word sat
       between 18% and 82% of the glass: no crop at the top or the bottom at
       all, which is the whole difference between looking into a space and
       looking at an object in a box.

       So work out what half the glass is worth in world units at the
       standoff, and make the room a fixed amount bigger than that on both
       axes. OVER is that overrun and it is the only number here with an
       opinion in it. The standoff itself is unchanged, written as what the
       old expression came to, because apparent size is REF over distance
       and moving the camera would resize every word in the step. */
    const TA=TANH(), AR=VW/VH;
    const CAM3=268*1.20+268*1.134/TA;
    const vH=CAM3*TA;              /* half the pane, in world units, out there */
    /* 1.38 to 1.16. Going from a room framed inside the glass to one that
       overruns it was right; 1.38 overshot. At that size half the volume
       was outside the pane at any moment, which reads as vast for about a
       second and then as thin: the words left on screen are too far apart
       to be a field, some of the question's own words were never in frame
       at all, and a beat that cannot show you its word has nothing to say.
       1.16 still crops on every edge, which is the thing that was missing,
       and keeps the sentence in the room. */
    const OVER=1.16;
    const HY=vH*OVER, HX=vH*AR*OVER, HZ=vH*1.05;
    const SH=V3(0,0,0), SHt=V3(0,0,0), SH0=V3(0,0,0), SP={k:1};
    let OUT=null;
    /* where every word is standing as this step begins, which is its seat in
       the sentence with its neighbourhood around it. The fold into the volume
       is run from here rather than from a box the words were parked in. */
    const seat0=nodes.map(n=>n.h.clone());
    const place=(A,B,mix)=>{
      const ca=Math.cos(A), sa=Math.sin(A), cb=Math.cos(B), sb=Math.sin(B);
      for(let j=0;j<nodes.length;j++){
        const p=HSN[j];
        const g=SP.k*(1+(OUT?OUT[j]*.3:0));
        const x=(p.x-SH.x)*g, y0=(p.y-SH.y)*g, zz=(p.z-SH.z)*g;
        const xr=x*ca-zz*sa, z0=x*sa+zz*ca;
        const tx=xr*HX, ty=(y0*cb-z0*sb)*HY, tz=(y0*sb+z0*cb)*HZ;
        const f=seat0[j];
        if(mix===undefined||mix>=1||!f){ nodes[j].h.set(tx,ty,tz); continue; }
        nodes[j].h.set(lerp(f.x,tx,mix),lerp(f.y,ty,mix),lerp(f.z,tz,mix));
      }
    };

    /* where the camera has to stand for each needle to be facing you, and
       then unwrapped so every handover takes the SHORT way round. An angle
       and that angle plus a turn are the same view, so the smaller rotation
       is the only honest one; a fixed direction sent the volume most of the
       way round for a word that was already nearly in front. */
    const AIM=BEATS.map(i=>{ const p=HSN[qIdx[i]];
      return [Math.atan2(p.x,p.z), Math.atan2(p.y,Math.hypot(p.x,p.z))]; });
    /* AND WHERE IT HAS TO STAND, not only which way it has to face.

       Turning to face a word and travelling to it are different moves, and
       only the first was happening. Every beat spun the whole volume about
       its own middle to bring the next word round to the front, which is
       what you do to an object on a turntable: the middle of the cloud
       never moved, the same words stayed near the centre of the screen for
       the whole step, and the thing you were apparently inside behaved like
       something you were holding.

       So each beat also SHIFTS, toward the word it is about. Not all the
       way -- all the way would put every focus word at the dead centre and
       make the beats indistinguishable from each other -- but far enough
       that the volume slides past as well as turning, different
       neighbourhoods come up under the glass each time, and what was at the
       middle a moment ago is off to one side with other words where it was. */
    /* .85. The room got bigger, so the distance between one word and the
       next got bigger with it, and a pan that covered 62% of it was leaving
       the camera nearer the middle than it should be: the same stretch of
       the field kept drifting back into frame. Further now, which is the
       point of a bigger room -- more of it is somewhere you have to travel
       to. Still not all the way, because landing every focus word dead
       centre would make the beats identical to each other. */
    const PAN=.85;
    /* FORWARD IN FULL, SIDEWAYS ONLY A LITTLE.

       The beat's word was slid to the middle of the volume on all three
       axes, which was invisible while the room was about the size of the
       pane: moving the word to the centre moved the room by less than the
       room had to spare. Now that the room overruns the frame, the same
       slide drags the whole cloud off to one side and opens a bare wedge
       where it used to be, which is what the step is least able to afford.

       The depth part of it is the part that was doing the work anyway. It
       brings the word out of the haze and into the band the camera is
       focused on, and that is what "to the front" means here. The sideways
       part was only centring something the colour and the label already
       identify, so it keeps a fifth of its travel: enough that the word
       drifts towards the middle as its beat arrives, not enough to empty
       half the glass. */
    const SHA=BEATS.map(i=>{
      const v=HSN[qIdx[i]].clone().multiplyScalar(PAN);
      /* .22 to .62. The sideways part was cut right back when the room was
         1.38x the frame, because at that size centring a word on the rim
         dragged the whole cloud off and opened a bare wedge. At 1.16 there
         is no wedge to open and the beat needs it: the word a beat is about
         has to be somewhere a reader can look at it, and most of the way to
         the middle is where that is. */
      v.x*=.62; v.y*=.62;
      return v;
    });
    for(let i=1;i<AIM.length;i++){
      let d=AIM[i][0]-AIM[i-1][0];
      while(d>Math.PI) d-=6.2831853;
      while(d<-Math.PI) d+=6.2831853;
      AIM[i][0]=AIM[i-1][0]+d;
    }

    /* what each beat has to say, all of it measured */
    const claimed=new Set();
    const plan=BEATS.map(i=>{
      const qj=qIdx[i];
      const e=C?C.words.filter(z=>z.w===QW[i])[0]:null;
      const P={qj:qj, n:nodes[qj], w:QW[i],
               /* the first ring only: the second is in the volume and is
                  lit with it, but a beat's "own people" are the neighbours
                  the embedding gave this word, not their neighbours */
               near:kids.filter(r=>r.parent===i&&r.ring!==2),
               adds:[], pull:null};
      if(!e) return P;
      const last=e.at[e.at.length-1];
      /* the words the sentence adds: in the pool, NOT in the neighbourhood
         the embedding already gave this word, ranked by where they stand at
         the top of the stack */
      P.adds=e.pool.map((w,j)=>j).filter(j=>!e.from[j])
        .sort((a,b)=>last[b]-last[a]).slice(0,7)
        .map(j=>({w:e.pool[j], j:byW.has(e.pool[j].toLowerCase())
                                 ?byW.get(e.pool[j].toLowerCase()):-1}))
        /* and never another of the QUESTION's own words. "water" is in the
           company "you" picks up, and pulling it into a dock beside "you"
           moved a needle out of the seat the whole turn is aimed at: the
           volume then rotated to put "water" in the middle and "water" was
           not there any more. Needles do not travel. */
        .filter(o=>o.j>=0&&o.j!==qj&&recs[o.j].role!==0&&!claimed.has(o.j));
      /* Which other word in the question is doing this, measured by replacing
         that word with neutral tokens of the same length and watching which
         of this word's company falls furthest.

         Ranked on the fall itself, not on the strength printed beside it:
         both are normalised per word, so every word carries a 1.00 whether or
         not anything real is happening to it. What tells the two apart is
         that a word with no influence on it has a flat row of zeros all
         pointing at the same bridge, which is exactly what the FIRST word of
         every question looks like. That is correct rather than a gap:
         attention is causal, so there is nothing before it to be influenced
         by, and for the same reason every word LATER in the sentence reads
         zero against every word before it. */
      /* every other word of the question that measurably moves this one, not
         just the strongest. "cold" in the fridge question is pushed by five
         of the six words before it, and showing one of them made the step
         look like a chain when it is a pile-up. */
      /* WHICH PAIRS MAY CARRY A LABEL IS SETTLED IN THE RECORDING NOW.

         It used to be settled here, by a regular expression of closed-class
         words that this file kept, and it could only ever be half a fix.
         The page can refuse to PRINT a determiner's label; it cannot undo
         what that determiner did to the numbers. Each word's scores were
         scaled against the strongest of its own, and for "fridge" the
         strongest was "a" -- swapping the determiner changes the frame the
         word sits in, which moves its company about without any meaning
         having been transferred -- so "keep", "things" and "cold", the three
         words in the sentence that say what a fridge is actually doing, all
         came out 0.00 underneath it and were thrown away by the floor.

         The recording now scales each question against its own strongest
         meaning-to-meaning pull and marks every row with whether it is one,
         which is the flag read here. A grammar word's line is still drawn,
         because it is still attended to; it just does not get a sentence
         printed on it. And the words it was burying come back: the fridge
         question went from three labels to six. */
      P.infl=(e.pull||[]).filter(q=>q[4]&&q[1]>=LBL)
        .map(q=>({i:QW.indexOf(q[0]), via:q[2], d:q[3], s:q[1], c:trust(e,q[2])}))
        .filter(o=>o.i>=0&&o.i!==i)
        .sort((a,b)=>b.s-a.s).slice(0,6);
      const pl=(e.pull||[]).filter(q=>q[4]&&q[1]>=LBL)
                           .sort((a,b)=>b[1]-a[1])[0];
      if(pl){
        const si=QW.indexOf(pl[0]);
        const bj=byW.has(pl[2].toLowerCase())?byW.get(pl[2].toLowerCase()):-1;
        if(si>=0&&si!==i&&bj>=0&&bj!==qj){
          P.pull={i:si, via:pl[2], s:pl[1]};
          /* the bridge word goes to the FRONT of the arrivals and sets out
             from beside the word that is responsible for it, because that is
             the sentence being made visible rather than described. Unless it
             is one of the question's own words, in which case the line and
             the caption still stand and nothing moves. */
          if(recs[bj].role!==0){
            P.adds=P.adds.filter(o=>o.j!==bj);
            P.adds.unshift({w:pl[2], j:bj, bridge:1});
          }
        }
      }
      P.adds.forEach(o=>claimed.add(o.j));
      return P;
    });

    /* docks: a shell around the needle, and a ghost left behind at the place
       each word was found so the grey trail has something to hang from */
    const ghosts=[];
    plan.forEach((P,i)=>{
      const c=HSN[P.qj];
      P.adds.forEach((o,m)=>{
        const th=m/Math.max(1,P.adds.length)*6.283+i*1.1;
        o.from=(o.bridge&&P.pull)
          ? HSN[qIdx[P.pull.i]].clone().multiplyScalar(.92)
          : HSN[o.j].clone();
        /* further out than they were. The focus word grows when it lights
           and the four arrivals were docking at a radius set for it at rest,
           so the biggest word in the frame spent each beat sitting on top of
           one of them. */
        o.to=V3(cl(c.x+Math.cos(th)*.3,-1,1), cl(c.y+Math.sin(th)*.225,-1,1),
                cl(c.z+((m%2)?.11:-.11),-1,1));
        const gp=mkNode("",0,0,0,0); gp.base3=0; gp.dr=0; gp.ghost=1;
        nodes.push(gp); recs.push({role:4,w:"",n:gp,vis:[true]});
        HSN.push(o.from.clone()); ghosts.push(gp);
        o.trail=mkEdge(gp,nodes[o.j],GREY,0,.34);
        /* and the line that carries a word in is the colour of the word it
           is carrying, so what the focus is reaching for is legible before
           you have read what arrived */
        const hv=hsl(HUE[o.j],cl(SAT[o.j]*1.1,.2,.7),.56);
        o.reach=mkEdge(nodes[P.qj],nodes[o.j],
          (hv[0]<<16)|(hv[1]<<8)|hv[2],0,.74);
      });
      if(P.pull) P.bridge=mkEdge(nodes[qIdx[P.pull.i]],nodes[P.qj],ACC,0,.95);
    });

    /* ---------- AND A WORD TAKES THE COLOUR OF WHAT IT PULLS IN ----------

       Each word of the question starts clay, like everything did a moment
       ago, and then the sentence hands it its company: five words from
       somewhere in the volume, which is to say five words from somewhere on
       the wheel. The word becomes where they came from, weighted by how
       strongly each one arrived, and it KEEPS it. By the last beat the
       sentence is a row of different colours standing in a coloured space,
       and each one says which part of the space that word ended up drawing
       on. That is the claim of the whole step, said in the one channel that
       was sitting unused.

       It is measured, not decorative: the company is the recorded pool, the
       weighting is its recorded ranking at the top of the stack, and the
       position is the head's own. Nothing here is chosen except the wheel's
       starting angle. */
    const beatHue=plan.map(()=>null), beatSat=plan.map(()=>null);
    plan.forEach((P,i)=>{
      let sx=0, sy=0, ss=0, w=0;
      P.adds.forEach((o,m)=>{
        const k=1/(1+m*.55), h=HUE[o.j]/DEG;
        sx+=Math.cos(h)*k; sy+=Math.sin(h)*k; ss+=SAT[o.j]*k; w+=k;
      });
      if(!w) return;
      beatHue[i]=nearClay(Math.atan2(sy,sx)*DEG);
      /* a touch more saturated than its company's average: this is the word
         the step is about, and it has to hold its own against five of them */
      beatSat[i]=cl(ss/w*1.18,.20,.62);
    });

    const base3=nodes.map(n=>n.base3);
    const sizes=nodes.map(n=>n.size);
    const TURN=1100, WORK=1600;
    const done=new Set();
    let curA=0, curB=0;

    /* light the haystack the same way every frame: the needle hot, its own
       people warm, everything else present but out of the way */
    /* WHO IS IN THE VOLUME CHANGES EVERY BEAT.

       The first version kept all hundred and thirty words up for the whole
       step and turned them, which made it look like one fixed network being
       inspected from six angles. It is not one network. The company a word
       keeps is that word's own pool, measured against that word; the pool
       for "water" and the pool for "when" share almost nothing. So each beat
       the volume is rebuilt: the needles stay, the word in focus brings its
       whole neighbourhood and everything this sentence adds to it, and the
       rest of the haystack is a different sample each time. Words that are
       not in the new one push outward and fade; words that are push inward
       from outside and arrive. A network forms and breaks, six times.

       The sample is honest about what it is. These are real recorded
       neighbours of the question's other words, and a neighbourhood has far
       more of them than a screen can hold, so which ones are shown is a
       choice either way. Choosing differently each beat says so. */
    OUT=nodes.map(()=>0);
    const OUTt=nodes.map(()=>0), OUT0=nodes.map(()=>0);
    function census(i){
      const P=plan[i], live=new Set([P.qj]);
      qIdx.forEach(j=>live.add(j));
      P.near.forEach(r=>live.add(recs.indexOf(r)));
      P.adds.forEach(o=>live.add(o.j));
      for(let j=0;j<nodes.length;j++){
        const r=recs[j];
        OUT0[j]=OUT[j];
        if(r.role===4){ OUTt[j]=0; continue; }
        /* THREE in five of the rest stay as haystack, a different three in
           five each beat, and the others leave. Two in five was emptying the
           volume faster than the pool was filling it, so raising the number
           of words in the space barely changed the number of words you could
           see: the cap that mattered was this one. Showing the leavers at a
           fraction of the way out instead left them at a tenth of an
           opacity, which is not a haystack, it is a smudge. In or gone. */
        OUTt[j]=live.has(j)?0:(((j*7+i*131)%5)<3?0:1);
      }
    }
    /* which beat each question word is, so a word that has had its turn can
       be given back the colour it earned on it */
    const beatOf=new Map(); plan.forEach((P,i)=>beatOf.set(P.qj,i));
    function light(i,lit,arrive,prog){
      const P=plan[i], pg=prog===undefined?1:prog;
      for(let j=0;j<nodes.length;j++){
        const r=recs[j], n=nodes[j];
        OUT[j]=lerp(OUT0[j],OUTt[j],pg);
        if(r.role===4){ n.op=0; continue; }
        const mine=(r.role===0&&j===P.qj);
        const here=1-cl(OUT[j]/.34);
        let o=base3[j]*(done.has(j)?.36:.27)*here;
        if(r.role===0) o=mine?1:.72;
        n.op=o; n.dr=r.role===0?0:.2; n.am=5;
        if(r.role===0){
          /* the sentence's own words are the ones that EARN a colour, so
             they are not coloured by where they stand. Before its beat a
             word is clay, during it the colour arrives with the company
             arriving, and after it the word keeps it. */
          const bi=beatOf.has(j)?beatOf.get(j):-1;
          const bh=bi>=0?beatHue[bi]:null;
          if(bh===null){ n.hue=undefined; n.hueS=undefined; }
          else if(bi===i){
            n.hue=lerp(CLAY_H,bh,arrive); n.hueS=lerp(.62,beatSat[bi],arrive);
          }
          else if(done.has(j)){ n.hue=bh; n.hueS=beatSat[bi]; }
          else { n.hue=undefined; n.hueS=undefined; }
        } else { n.hue=HUE[j]; n.hueS=SAT[j]; }
        if(r.e2) r.e2.op=0;
        if(r.role===0) n.warm=mine?1:.35;
        else if(n.warm!==undefined) n.warm=0;
        n.size=sizes[j]*(mine?1+.22*lit:1);
      }
      /* the six closest, not all thirteen. A word with a full neighbourhood
         threw a line to every one of them and the focus sat at the middle of
         a starburst: the lines stopped being relations and became a texture,
         and the thing in the middle got harder to read the more it had to
         say. The rest of the neighbourhood is still there and still lit,
         just not wired. */
      P.near.forEach((r,ni)=>{ const n=r.n;
        n.op=Math.max(n.op,(.22+r.rel*.52)*(.3+lit*.7)); n.warm=0;
        if(r.e2) r.e2.op=ni<9?(.05+lit*.34):0; });
      /* every other beat's reach lines go quiet. They were set once, when
         that word was in focus, and never set again, so by the last beat six
         words were all still throwing bright orange lines at company nobody
         was looking at any more. A past beat keeps a trace; a future one
         shows nothing yet. */
      plan.forEach((Q,qi)=>{ if(qi===i) return;
        Q.adds.forEach(o=>{ o.trail.op=0; o.reach.op=qi<i?.06:0; }); });
      P.adds.forEach(o=>{ const n=nodes[o.j];
        n.op=Math.max(n.op,.25+arrive*.72);
        /* they come up in their own colour, saturating as they land. Warming
           them toward clay was the old way of saying these ones matter, and
           it threw away the one thing they are here to say, which is where
           in the space they came from. */
        n.hueS=lerp(SAT[o.j],cl(SAT[o.j]*1.5,.26,.66),arrive);
        n.size=sizes[o.j]*(1+.12*arrive);
        /* ONE LINE PER WORD, NOT TWO.

           There were two: a reach, which is the connection and stays, and a
           trail, which faded up and back down across the flight. Both run
           between the same pair, and the reach is drawn to where the word
           has got to while the trail is drawn from where it set off, so for
           the half second of every arrival there were two lines in slightly
           different places with the word sliding along between them. That
           is the doubling -- a line appearing to move toward the camera with
           another one left behind it.

           The trail was there to make the travel legible. The word travelling
           is what makes the travel legible. */
        o.trail.op=0;
        o.reach.op=lit*(.25+arrive*.6);
        nodes[o.j].dr=0; });
      if(P.bridge) P.bridge.op=0;      /* drawn on the overlay instead */
      /* THE WORD DOING THE PUSHING SHOWS IT. It sat at the same weight as
         the four other words of the question that were doing nothing, so the
         only thing saying which one was acting was a thin line, and the
         claim the whole step is making was the quietest thing in the frame.
         It goes white and comes up, which is the colour the line and its
         pulse are already using for the sentence acting on itself. */
      (P.infl||[]).forEach((o,oi)=>{
        const n=nodes[qIdx[o.i]]; if(!n) return;
        n.op=Math.max(n.op,.55+lit*(oi?.18:.4));
        n.hue=undefined; n.warm=oi?.2:0;
        n.size=sizes[qIdx[o.i]]*(1+lit*(oi?.05:.12));
      });
      done.add(P.qj); P.adds.forEach(o=>done.add(o.j));
    }

    /* THE SENTENCE TALKING TO ITSELF, drawn over the top.

       GL lines are one pixel and cannot be dashed, which is why the
       influence used to be another clay line among the clay lines and read
       as more company. It is drawn on the label canvas instead: dashed,
       thicker, in the one cool colour on the page, and labelled with the
       word it is responsible for. The question's own words carry a short
       rule in the same colour the whole way through, so at any moment it
       takes no working out which of the words in the volume came from the
       sentence and which the model fetched. */
    let CUR=-1, CLIT=0, FIN=false;
    const to2=v=>{ const q=v.clone().project(cam);
      return [(q.x*.5+.5)*VW, (-q.y*.5+.5)*VH]; };
    LATE=()=>{
      if(CUR<0) return;
      const P=plan[CUR], FS0=10.5*Math.min(1.25,Math.max(.92,VW/1000));
      let FS=FS0;
      ctx.save();
      ctx.lineCap="butt";
      /* NO RULE UNDER THE QUESTION'S WORDS. It was there so that which
         words came from the sentence and which the model fetched never
         needed working out, and it did say that. But it put a short white
         horizontal line under six words in a volume whose whole content is
         lines between words, so the one mark that was not a relation looked
         exactly like one. The words are told apart by weight instead: they
         are the only bold type in the space, they are the only type drawn at
         full brightness, and that is enough in a frame where everything else
         is sitting back. */
      ctx.font="500 "+FS.toFixed(1)+"px "+MONO;
      ctx.textAlign="center"; ctx.textBaseline="middle";
      const said=new Set(), plates=[], u=(GT%PULSE)/PULSE;
      /* ALL OF THEM, ONCE, BEFORE IT FOLDS.

         A beat shows what is pushing on the one word it is about, which is
         two or three lines, and that is right for a beat: it is a claim you
         can follow. But a reader who has watched four of those in a row has
         seen the sentence resolved one word at a time and never seen it
         resolved. The whole of what the step measured has never been on
         screen together, and the whole of it is the thing worth seeing --
         not four separate findings, one pile-up, every word of the question
         acting on every other at the same moment, which is what the model
         actually did in one pass.

         So the last thing before the volume folds is every label the
         question produced, at once. For the fridge question that is ten
         plates where a beat shows two. Each still carries its own strength
         in its ink and its size, so the pile has a shape rather than being
         a wall of equal text, and the three that are beyond argument are
         still the three you read first. */
      /* AND ONCE THE PILE HAS BEEN SHOWN, THERE IS NO GOING BACK TO ONE WORD.

         The fade was right and the fallback underneath it was not. As soon
         as the pile's opacity reached zero this dropped back to
         plan[CUR].infl -- the last beat's two or three labels -- so the
         sequence went: every suggestion at once, fade, and then a single
         focused word with its own handful of labels sitting there for the
         second it takes to re-centre, and THAT is what got zipped up. The
         finale was being undone by its own ending.

         After the finale the per-beat list is simply gone. The pile fades
         to nothing and nothing is what follows it. */
      /* ADDITIVE. The beat's own labels keep their seats and the rest
         arrive around them.

         This used to swap one list for the other the instant ALLLAB went
         above zero, and the new list comes up from an alpha of nothing --
         so the two or three claims the last beat had been making vanished
         in a frame and the whole pile faded in behind them. Read as a
         clear-down and a redraw, which is the opposite of what the moment
         is for: the finale is supposed to say "and all of this, as well".
         The beat's rows go in first so they hold their positions while
         everything else finds a seat around them. */
      /* and FIN alone does not empty them, which is what made this
         subtractive in the first place: FIN goes up at the top of the
         finale, so the beat's own rows were dropped in the same frame the
         pile began fading in. They are dropped once the pile is going down
         again -- ALLLAB back at zero through the fold -- and not before, so
         the last thing the step says is added to rather than replaced. */
      const mineRows=((FIN && ALLLAB<=0) ? [] : (P.infl||[]))
        .map(o=>({...o, keep:1}));
      /* ONE ROW PER PAIR, ACROSS THE WHOLE LIST.

         The added rows were checked against the focus word's own rows and
         against nothing else, so the same pair arriving from two different
         steps of the plan came through twice, or three times. Measured on
         "you suggests tap" in the final state: drawn three times a frame at
         three seats, cycling 361, 329, 431 and round again every third
         frame. Each copy seats itself, so each is correctly placed
         somewhere different, and what you see is one label in three places
         taking turns.

         Which is also why three rounds of hysteresis did nothing. Every
         copy shares a key, so they overwrote each other's seat, their
         counters, and the eased strength added last round, and the record
         ended up describing whichever copy drew last. The position
         measurements found nothing either: a plate is drawn at the origin
         under a transform, so reading the coordinates handed to fillText
         was reading zero every time.

         THE STRONGEST OF THEM, NOT ALL OF THEM, is kept: every one at once
         was the right instinct and the wrong number. At a dozen and more
         the pile stops reading as "all of this happened" and starts reading
         as a wall of type, and the weak ones are what the eye has to wade
         through to find the three that are worth it. Sorted by how hard the
         push was and cut to nine. */
      const rows = (() => {
        if(ALLLAB <= 0) return mineRows;
        const seen = new Set(mineRows.map(o => o.i + "\u0000" + o.via));
        const extra = [];
        plan.forEach(P2 => (P2.infl || []).forEach(o => {
          const key = o.i + "\u0000" + o.via;
          if(seen.has(key)) return;
          seen.add(key);
          extra.push({...o, qj: P2.qj});
        }));
        extra.sort((x, y) => (y.c === undefined ? 1 : y.c)
                           - (x.c === undefined ? 1 : x.c));
        return mineRows.concat(extra.slice(0, 9));
      })();
      rows.forEach((o,m)=>{
        const S=nodes[qIdx[o.i]], T=nodes[o.qj===undefined?P.qj:o.qj];
        const [sx,sy]=to2(S.p), [tx,ty]=to2(T.p);
        /* a label already on screen does not dim because the pile is
           arriving; it is the pile that arrives */
        /* ON THE WAY UP the beat's own labels hold their brightness while
           the pile arrives around them, which is what makes the finale
           additive. ON THE WAY DOWN they have to come with it: holding at
           CLIT while ALLLAB fell meant they stayed at full strength for
           the whole fade and then vanished in the single frame ALLLAB
           reached zero and the row was dropped. Same number, two
           directions, and only one of them was being read. */
        const a=(o.keep?(LABDN?CLIT*ALLLAB:Math.max(CLIT,ALLLAB))
                       :ALLLAB>0?ALLLAB:CLIT)*(.34+o.d*.46);
        if(a<=.02) return;
        const L=Math.hypot(tx-sx,ty-sy)||1, ux=(tx-sx)/L, uy=(ty-sy)/L;
        /* short of both words, so the line never runs through the label of
           the thing it is about */
        const c0=Math.min(26,L*.2), c1=Math.min(30,L*.24);
        const ax=sx+ux*c0, ay=sy+uy*c0, bx=tx-ux*c1, by=ty-uy*c1;
        /* A plain faint line. Dashes, a travelling pulse and a plate was
           three textures saying one thing, and the dashes were the one
           carrying no information: the pulse already gives the line its
           direction, which is the only thing the dashes were there to
           suggest. */
        ctx.globalAlpha=a*.5;
        ctx.strokeStyle="#ffffff"; ctx.lineWidth=1;
        ctx.beginPath(); ctx.moveTo(ax,ay); ctx.lineTo(bx,by); ctx.stroke();
        /* and the pulse, source to target. Built as a short bright piece of
           the line with its own gradient rather than as a moving stop on a
           gradient along the whole of it, because the stops have to stay in
           order and at the ends of the travel they will not. */
        /* AND THE PILE DOES NOT PULSE.

           A beat puts up two or three lines, all of them pointing at the
           one word the beat is about, and a light running along each tells
           you which way the push goes. The finale puts up fifteen, pointing
           every way there is, because that is what it is for. Fifteen
           lights travelling in fifteen directions at once does not read as
           fifteen directions. It reads as the whole field pulsing one way,
           then the other, then stopping -- which is exactly the report, and
           it is an artifact of several unrelated lights happening to agree
           for a moment.

           The pile is a still image of everything at once. It gets still
           lines. The direction is still there to be read in the labels,
           which say which word suggests which. */
        const w=.16, p0=Math.max(0,u-w), p1=Math.min(1,u+w);
        if(ALLLAB<=0 && p1>p0){
          const x0=ax+(bx-ax)*p0, y0=ay+(by-ay)*p0;
          const x1=ax+(bx-ax)*p1, y1=ay+(by-ay)*p1;
          const g=ctx.createLinearGradient(x0,y0,x1,y1);
          g.addColorStop(0,"rgba(255,255,255,0)");
          g.addColorStop(cl((u-p0)/(p1-p0),.02,.98),"rgba(255,255,255,1)");
          g.addColorStop(1,"rgba(255,255,255,0)");
          ctx.globalAlpha=Math.min(1,a*1.5); ctx.strokeStyle=g;
          ctx.lineWidth=1.6+o.d*1.9; ctx.lineCap="round";
          ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x1,y1); ctx.stroke();
          ctx.lineCap="butt";
        }
        /* One plate per bridge word. Two of the question's words often push
           the same word in, and two identical plates stacked on each other
           read as a rendering fault rather than as agreement. */
        /* The plate fades up with its line rather than waiting for the word
           to be fully lit. Gated on the lighting it was there for a little
           over half of each beat, and absent for the half a reader spends
           working out what they are looking at. */
        /* NAME ALL OF THEM THAT FIT. Only the strongest was named, on the
           grounds that a second plate is a reader deciding which to read
           rather than reading one. But a beat usually has two or three words
           of the sentence pushing on the word in focus, and showing one of
           them says the focus has a single cause, which is the wrong claim
           and the less interesting one. The real reason to show one was that
           two plates landed on top of each other.

           So: draw them until they collide, and stop. Each is placed a
           little further along its own line than the last, which separates
           them before the test has to; anything still overlapping something
           already drawn is dropped rather than stacked. */
        /* THE FLOOR IS ON HOW HARD THE SOURCE PUSHED.

           It sat at .55 because below that the measurement was mostly noise:
           "What" was named as the thing making "bread" mean "coffee" at .30,
           which is a real number and not a real claim. But the noise was not
           coming from weak measurements. It was coming from the scale. Every
           word's scores were divided by the strongest of its own, so a word
           that nothing in the sentence decides still carried a 1.00, and a
           word whose grammar neighbours moved it further than its meaning
           neighbours did had the real ones crushed to nothing underneath.
           A high floor was the only defence against a scale that lied, and
           it threw away true labels along with false ones.

           The recording now scales each question once, against its own
           strongest meaning-to-meaning pull, so a weak influence reads weak
           instead of being promoted to full strength for being the best of
           a bad lot. With the numbers meaning one thing across the sentence
           the floor can come down to .40 and what arrives is signal:
           seventeen labels across the five questions where there were
           nineteen, of which half were things like "prime" suggests
           "percentage".

           And down again to .22, because the floor is no longer the only
           thing standing between a reader and a bad label. What a label is
           worth is in how strongly it is drawn now, so a weak one can be
           shown weakly instead of being shown or not shown: seventeen
           labels become twenty-four, the three or four that are beyond
           argument are the ones you see first, and the ones that are only
           activity look like activity. Six to a frame rather than four. */
        /* and far more of them to a frame. Six was set when every plate was
           the same weight and six of those was already a crowd; most of
           these are now faint and small, and the ones that are not still
           carry. The collision test below is what actually limits this, as
           it should be: a label that lands on another is unreadable, which
           is a different complaint from busy. */
        /* AND A LABEL ON ITS WAY OUT IS NOT ALSO ASKED TO BE BIG ENOUGH.

           The size test keeps a label off a word too small to carry it,
           which is right while the volume is being read. The fold pulls
           the camera back, every word crosses that threshold within a few
           frames of the next, and the labels stopped being DRAWN rather
           than finishing their fade: the slow alpha ramp was there the
           whole time and nothing was using it. Through the fold the alpha
           is the only thing deciding, so they go the way they were always
           meant to. */
        if((o.s<LBL&&!LABDN)||plates.length>=18) return;
        /* HOW FAR IT IS TO BE BELIEVED, WORKED OUT FIRST.

           Both of the things strength decides -- how solidly the plate is
           painted and how big it is set -- have to be settled before the
           first measureText, because the size is what every box in the
           collision test is measured at. Worked out after, as it was for one
           build, every plate reserved a full-size rectangle and then drew
           something smaller inside it, so the small faint ones pushed each
           other apart as if they were all shouting. */
        const TR=cl(.13+.87*Math.pow(cl(o.c===undefined?1:o.c),1.5),.13,1);
        /* Ink alone was carrying this, and ink alone cannot once there are
           eighteen of them: a faint plate at full size still takes a
           full-size bite out of the picture and still asks to be read. Size
           says it before the eye has read a word, which is what lets the
           weak ones be present without being in the way. */
        FS=FS0*(.76+.24*TR);
        ctx.font="500 "+FS.toFixed(2)+"px "+MONO;
        /* spread further along the line for each one after the first, so two
           plates on two short nearly parallel lines have somewhere to be
           other than on top of each other */
        const f=.32+m*.23;
        /* THE REAL LABEL, MEASURED, AND KEPT INSIDE THE GLASS.

           The collision test used to reserve room for the words "means
           <bridge>", which is not what gets drawn -- the plate says
           <source> suggests <bridge> -- so every box was tested at the
           wrong width and plates that had been cleared could still touch.
           It is measured here at the string that is actually painted.

           And it is pulled back inside the glass. A plate sits a third of
           the way along its line, and when one end of that line is off the
           side, the plate goes with it: with two or three on screen that
           was rare enough to miss, and at seven or eight there was
           reliably one hanging half off the edge with its first word gone.
           Clamped, it slides along until it fits, which is the same plate
           somewhere legible rather than a different claim. */
        const lab='“'+QW[o.i]+'” suggests “'+o.via+'”';
        const lw=ctx.measureText(lab).width+12, lh=FS+6;
        const hw=lw/2+7, hh=lh/2+7;
        let mx=cl(sx+(tx-sx)*f, hw+2, Math.max(hw+2, VW-hw-2));
        let my=cl(sy+(ty-sy)*f, hh+2, Math.max(hh+2, VH-hh-2));
        /* IT MOVES OUT OF THE WAY RATHER THAN GIVING UP.

           A plate that collided with one already placed was dropped. The
           boxes move as the camera turns, so a claim could be readable,
           then gone, then back, and the commonest moment for it to go was
           the turn into the word it is about -- the one moment it is most
           wanted. Nothing about the measurement changed; two rectangles
           touched.

           So it tries further along its own line first, then nearer the
           source, then a little off to the side, and takes the first seat
           that is clear. The plate still says the same thing about the same
           pair, it is just standing somewhere else on the same line. Only
           if every seat is taken does it stand down, which with eighteen
           already placed is a fair reason. */
        {
          /* A LABEL MOVES. IT DOES NOT TELEPORT.

             The seat was chosen fresh every frame by walking a list of
             offsets and taking the first one nothing else had claimed, and
             the volume is turning the whole time: a plate two pixels from
             another plate's corner would lose its seat on one frame, take
             the next one down the list, and get its old one back a frame
             later. From the outside that is a word flicking between two
             places several times a second while the cloud rotates
             peacefully behind it. The algorithm was right and what it did
             was unreadable.

             Two changes, and the second matters more than the first.

             IT REMEMBERS. The seat the search picks is a TARGET; where the
             plate is drawn is its own position easing toward that target a
             fraction of the distance each frame. A seat change becomes a
             short slide. The memory hangs off the pull itself, so it
             survives for as long as the label has anything to say, and a
             label appearing for the first time starts at its target rather
             than sliding in from wherever it was last time.

             IT IS LESS FUSSY. Touching used to be enough to give up a
             seat, which in a field of twenty plates means nearly every
             plate is contesting with somebody on nearly every frame. They
             are small, white on dark, and set across the line they belong
             to: two of them sharing a corner is legible, and the eye
             sorts it out faster than it sorts out a word that will not
             stay still. A seat is only refused now when more than half of
             it is buried, which leaves the search doing what it is for --
             keeping a plate off the middle of another one -- and not much
             else. */
          /* A LABEL MOVES. IT DOES NOT TELEPORT.

             The seat was chosen fresh every frame by walking a list of
             offsets and taking the first one nothing else had claimed, and
             the volume is turning the whole time: a plate two pixels from
             another plate's corner lost its seat on one frame, took the
             next one down the list, and got its old one back a frame
             later. From the outside that is a word flicking between two
             places several times a second while the cloud rotates
             peacefully behind it.

             WHAT IS EASED IS THE SEAT, NOT THE POSITION. A plate has two
             reasons to move and only one of them is a fault. It slides
             along its line all the time because the line's ends are moving
             as the camera turns, and that has to be followed exactly or
             the label comes loose from the thing it names. The jump is the
             other reason: the search handing back a different offset. So
             the offset is what carries over between frames -- the fraction
             along the line and the step to one side of it, both eased
             toward whatever the search just asked for -- and the position
             is worked out from the eased offset against this frame's
             geometry. Camera motion is exact, a change of mind is a short
             glide, and the two no longer have to be told apart after the
             fact.

             AND IT KEEPS ITS SEAT WHERE IT CAN. The seat it already has is
             tried first and kept unless it has become genuinely bad, so
             two plates drifting past each other do not trade places and
             trade back.

             IT IS ALSO LESS FUSSY. Touching used to be enough to give a
             seat up, which in a field of twenty plates means nearly every
             plate is contesting with somebody on nearly every frame. They
             are small, white on dark, and set across the line they belong
             to: two sharing a corner is legible, and the eye sorts that
             out faster than it sorts out a word that will not stay still.
             A seat is refused now only when more than half of it is
             buried. */
          /* MORE PLACES TO SIT, AND FURTHER OFF THE LINE.

             Six seats, four of them on the line itself and two a single
             plate's height off it, is not much room for twenty plates in a
             volume that is turning: they were competing for the same few
             places, so a plate that lost one had nowhere good to go and
             the search went on changing its mind.

             The last three are a long way off the line, which is a thing
             worth giving up on purpose. Keeping a label against its own
             line is only worth anything while you can SEE the line, and at
             the angles where this goes wrong -- the line nearly end-on to
             the camera, a few pixels long, buried under the words it runs
             between -- there is no line there to be near. A label standing
             clear of that mess and still joined to it by its own leader is
             more use than a label sitting on top of it. */
          const SEATS=[0,.13,-.10,.26,-.20,.40,.06,-.06,.33];
          const PERP=[0,0,0,-1,1,0,-1.9,1.9,-2.7];
          const px=-(ty-sy), py=(tx-sx);
          const pl=Math.max(1,Math.hypot(px,py));
          const area=Math.max(1,(hw*2)*(hh*2));
          const seatAt=(sf,sp)=>{
            const ff=cl(f+sf,.10,.86), off=sp*(hh+5);
            const cx2=cl(sx+(tx-sx)*ff+px/pl*off, hw+2, Math.max(hw+2,VW-hw-2));
            const cy2=cl(sy+(ty-sy)*ff+py/pl*off, hh+2, Math.max(hh+2,VH-hh-2));
            return [cx2,cy2,[cx2-hw,cy2-hh,cx2+hw,cy2+hh]];
          };
          const buried=box=>{
            let ov=0;
            for(const q of plates){
              const w=Math.min(box[2],q[2])-Math.max(box[0],q[0]);
              const h=Math.min(box[3],q[3])-Math.max(box[1],q[1]);
              if(w>0&&h>0) ov+=w*h;
            }
            return ov/area;
          };
          const pk=(o.qj===undefined?P.qj:o.qj)+"\u0000"+o.via;
          /* LIVE MEANS RECENT, NOT EXACTLY ONE FRAME AGO.

             place() is called from a clock's callback and FRAME advances on
             its own, so was.f === FRAME-1 is true only when the two happen
             to line up. Most of the time the record read as stale, every
             label was seated from scratch every draw, and the whole
             hysteresis above -- three rounds of it -- was dead code. A few
             frames of slack is all it takes for the memory to be found. */
          const was=PLATEAT.get(pk), live=was&&(FRAME-was.f)<=3;
          let want=-1;
          /* AND IT HOLDS THE SEAT IT HAS MUCH HARDER THAN IT TAKES A NEW
             ONE. Half buried was the bar both ways, so a plate drifting
             across that line gave its seat up, and the plate it had been
             contesting with promptly freed it again. Two thirds to leave,
             half to arrive: the gap between the two is what stops a pair
             of them trading places back and forth for as long as they
             happen to be near each other. */
          /* AND IT HAS TO BE BAD FOR A WHILE, NOT BAD ON ONE FRAME.

             The hysteresis above stops a PAIR of labels trading seats. It
             does not stop ONE label whose seat sits right on the threshold:
             the cloud is turning, the overlap crosses .66 and back every
             few frames, and the label leaves and returns for as long as it
             is near that value. Seen on "you suggests tap", which never
             settles anywhere.

             Being over the line once is noise. Being over it for a third
             of a second is a seat that has genuinely gone. So the frames
             it has been bad are counted, and nothing moves until there are
             enough of them; a seat that comes back resets the count. After
             a move there is a short lock, because the frame right after a
             change is the one most likely to look bad while the label is
             still travelling. A label that has nowhere good to go now
             stays where it is and overlaps, which is worth more than one
             that cannot make up its mind. */
          const over = live ? buried(seatAt(SEATS[was.si],PERP[was.si])[2]) : 1;
          let bad = live ? (was.bad || 0) : 0;
          const lock = live ? (was.lock || 0) : 0;
          bad = over > .66 ? bad + 1 : 0;
          if(live && (lock > 0 || bad < 20)) want = was.si;
          if(want<0){
            let bestOv=1e9, bestSi=0;
            for(let si=0;si<SEATS.length;si++){
              const ov=buried(seatAt(SEATS[si],PERP[si])[2]);
              if(ov<bestOv){ bestOv=ov; bestSi=si; }
              if(ov<=.5){ bestSi=si; break; }
            }
            want=bestSi;
          }
          /* .13 to .06. At .13 a seat change crossed most of its distance
             in the first few frames, which at sixty of them a second is
             still a jump with a tail on it rather than a move. At .06 it
             takes about a third of a second to arrive, which is slow
             enough to read as the label going somewhere. */
          const sf = live ? was.sf+(SEATS[want]-was.sf)*.06 : SEATS[want];
          const sp = live ? was.sp+(PERP[want]-was.sp)*.06 : PERP[want];
          PLATEAT.set(pk,{si:want,sf,sp,f:FRAME,
            /* the eased strength is carried across the frame with the seat,
               or the record written here would wipe it every frame and the
               easing below would have nothing to ease from */
            al: was ? was.al : undefined,
            bad: want===(was&&was.si) ? bad : 0,
            lock: want===(was&&was.si) ? Math.max(0, lock-1) : 45});
          const put=seatAt(sf,sp);
          plates.push(put[2]);
          mx=put[0]; my=put[1];
        }
        said.add((o.qj===undefined?P.qj:o.qj)+"\u0000"+o.via);
        /* HORIZONTAL. Always. Set along the line, the plate flipped end over
           end as the volume turned and on a steep one had to be read with
           your head on one side. A label is read at a glance or it is worse
           than no label. It lies across the line and hides the piece of it
           running underneath, which is what the plate is for. */
        ctx.save(); ctx.translate(mx,my);
        /* BOTH WORDS, AND WHICH WAY ROUND. The plate named the bridge
           word alone, so it said what the focus had come to be related
           to and not what had done it, which is half a sentence and the
           less useful half: the line it sits on is the only thing saying
           where the push came from, and a line is not a name. White, on
           the white line, because this is the sentence acting on itself;
           the words in the volume keep the colour of where they sit. */
        /* AND HOW STRONGLY IT IS DRAWN IS HOW FAR IT IS TO BE BELIEVED.
           The plate, its edge and its type all come down together, so a
           label that the measurement does not really support reads as
           something happening rather than as something being claimed. The
           floor is not zero: the line under it IS a real measurement and
           the activity is real. It just does not get to speak up. */

        /* AND THE STRENGTH IS EASED, NOT TAKEN RAW.

           The flicker was never the seat. Measured over the last forty
           frames of the cloud, "you suggests tap" is drawn on every one of
           them, at a stable position, with its alpha swinging between .06
           and .88 and crossing a tenth four times. Both terms behind that
           number -- how far round the volume the pair has turned, and how
           much is in front of it -- move with the camera, and near a
           crossing they move fast. The label was being redrawn correctly
           and the correct value was strobing.

           So the drawn strength chases the measured one instead of taking
           it whole: about an eighth of the gap a frame, which settles in a
           fifth of a second and cannot strobe. It is the same value, led
           rather than jumped to. Kept beside the seat, under the same key,
           so a label that has just appeared starts where it belongs rather
           than fading up from nothing. */
        const aRaw=Math.min(1,a*2)*TR;
        /* the same key the seat is filed under; pk itself is scoped to the
           seating block above, so it is spelled out again rather than
           widened, which would put a mutable name across the whole loop */
        const akey=(o.qj===undefined?P.qj:o.qj)+"\u0000"+o.via;
        const seatRec=PLATEAT.get(akey);
        const aPrev=(seatRec&&seatRec.al!==undefined)?seatRec.al:aRaw;
        const aNow=aPrev+(aRaw-aPrev)*.13;
        if(seatRec) seatRec.al=aNow;
        ctx.globalAlpha=aNow;
        ctx.beginPath();
        if(ctx.roundRect) ctx.roundRect(-lw/2,-lh/2,lw,lh,lh/2);
        else ctx.rect(-lw/2,-lh/2,lw,lh);
        ctx.fillStyle="rgba(13,13,15,"+(.93*(.55+.45*TR)).toFixed(2)+")"; ctx.fill();
        ctx.strokeStyle="rgba(255,255,255,"+(.34*TR).toFixed(2)+")";
        ctx.lineWidth=1; ctx.stroke();
        ctx.fillStyle="#f2efed"; ctx.fillText(lab,0,0);
        ctx.restore();
      });
      ctx.restore();
      ctx.globalAlpha=1;
    };

    /* the lead in: the box goes, the volume turns to the first needle */
    const HVv=G.heads&&G.heads.views?G.heads.views[G.heads.shown||0]:null;
    hud(HVv
      ? "laid out along layer "+HVv.l+", head "+HVv.h+" \u00b7 three of "
        +"the sixty-four directions that head reads with"
      : "the space the words are held in, with the question in it");
    const op00=nodes.map(n=>n.op), sz00=nodes.map(n=>n.size);
    /* The camera stops moving, because from here the VOLUME moves. It was
       still carrying the orbit and the bob the cloud step set up, and the aim
       below solves for a camera sitting square on the z axis looking at the
       origin: with the camera swinging, the word that had just been brought
       to the front was landing at the edge of the glass.
       And it comes in. The box is an ellipsoid of these half-extents however
       far it has turned, so there is no orbit to leave room for and no bob to
       clear, and the old distance was holding a third of the tray empty on
       either side. */
    /* the standoff the room above was built around */
    const camH=CAM3, cam0=[CAMR,CAMA,CAMB,CAMY], orb0=[ORBA,ORBP];
    await clock(1600,(_,el)=>{
      /* the fold and the first turn are one move: the words leave their
         seats, the volume forms around them and it is already turning to
         bring the first needle to the front by the time they land */
      const t=io(seg(el,0,1450));
      /* SQUARE ON, AND NOTHING IN FOCUS YET.

          This used to turn to the first word's aim and pan to it while the
          volume was still assembling, so by the time the cloud existed the
          camera was already pointed at word one -- and the colour wipe that
          follows then played out over a view that was visibly ABOUT
          something. Three things were being said at once and the first beat
          had nothing left to do but light up.

          The cloud is built facing front and centred. The wipe happens
          there, to the whole space, about no word in particular. Then the
          first beat turns to its word exactly as every other beat does,
          which is also what makes beat one stop being a special case in the
          loop below. */
      curA=0; curB=0;
      CAMR=lerp(cam0[0],camH,t); CAMA=cam0[1]*(1-t);
      CAMB=cam0[2]*(1-t); CAMY=cam0[3]*(1-t); LOOK.set(0,0,0);
      /* step two leaves the camera round the side and up; bring it square
         on before this step starts turning the volume itself, since
         everything below solves for a camera on the z axis */
      ORBA=orb0[0]*(1-t); ORBP=orb0[1]*(1-t);
      if(t>=1) AUTO=false;
      /* AND THE SEVEN LIGHTS BECOME ONE FIELD.

         This is the claim the step is about to make, so it is the move, not
         a dissolve before the move. The lights go out a little ahead of the
         words leaving their seats -- a fifth of the way in and finished at
         three-quarters -- so what a reader sees is the dark between the
         pools disappearing first and then everything reaching everything
         else. The other order says the words moved and the lighting changed
         to suit, which is backwards: nothing moves until the separation
         that was keeping them apart has gone. */
      SPOT=1-io(seg(el,260,1100));
      place(curA,curB,io(seg(el,0,1250)));
      /* THE WEB STAYS UP from here to the end of the step. It is what makes
         the volume a volume: without it the words are a scatter of type at
         assorted depths and the thing being turned has no structure to turn.
         It was being dropped to nothing on every beat to quieten the frame,
         which quietened the one element doing the work of saying this is a
         space with things joined up inside it. */
      /* THE WEB IS ASSEMBLED, NOT SWITCHED ON.

         Every stroke used to come up on the same ramp, so a volume with no
         connections became a volume with all of them, evenly, as though a
         layer had been made visible. What the step is about is a thing
         working out what relates to what, and work takes time and has an
         order to it. So each stroke has its own moment inside the ramp,
         shortest first, and flares as it lands before settling to its
         resting weight: close associations resolve immediately, the long
         reaches last, and the volume visibly wires itself together from the
         inside out. */
      EDGES.forEach(e=>{
        if(e.layer!==0) return;
        if(e.w<.3){ e.op=0; return; }
        const u=cl((t-(e.seq===undefined?0:e.seq)*.74)/.2);
        e.op=.30*u + .40*u*(1-u)*4;
      });
      nodes.forEach((n,j)=>{ const r=recs[j];
        if(r.role===4){ n.op=0; return; }
        n.op=lerp(op00[j],base3[j]*(r.role===0?.55:.26),t);
        /* the colour is already on the neighbours, put there as they
           arrived in the step before; this brings the rest of the volume up
           to meet them over the same move that puts everything in place.
           Whether any of it is PAINTED is the wash's business, a step
           later: every word has a hue long before the wash reaches it. */
        if(r.role!==0){ n.hue=HUE[j]; n.hueS=lerp(n.hueS||0,SAT[j],t); }
        n.size=sz00[j]; n.dr=r.role===0?0:.2*t; });
      recs.forEach(r=>{ if(r.e2) r.e2.op=lerp(r.e2.op,.07,t); });
      HITS.length=0;
    });
    if(me!==run) throw ABORT;

    /* ---------- 4 · the space has regions ---------- */
    mark(me,4,"4 / 7");
    hud("every direction in this space is a kind of meaning");
    if(window.glint) window.glint();   /* the colour arriving */
    await clock(2700,(_,el)=>{
      /* 1900ms to 1000. The wash is one event and it was taking long enough
         to read as a state the picture was slowly entering. */
      TK=io(cl(el/1000));
      /* AND EACH WORD POPS AS THE FRONT REACHES IT.

         The wash alone is a gradient crossing the volume, and a gradient
         has no edge you can point at: a word three-quarters tinted and a
         word fully tinted differ by very little, so what you see is the
         picture getting more colourful rather than colour arriving at
         particular words at particular moments. A word is brightest in the
         frame its colour lands and settles back over the third of a second
         after, which gives the front something travelling along it.

         Longer falling than rising, like a struck note: the arrival is the
         event and the rest of it is the event finishing. The moment of
         arrival is read off the wash itself rather than worked out again
         here, so the two can never drift apart -- tintOf is the one place
         that decides when a word is painted, and this asks it. */
      /* WHAT THE FLARE IS MADE OF.

         It was lightness alone, .61 up to .91, and that is the wrong
         channel to make a wave of COLOUR out of: pushing lightness toward
         white is pushing a colour toward no colour, so the brighter the
         word got the less of its hue was left. Each word was flashing pale
         for a moment on its way to being coloured, and the front of the
         wave was the palest part of it.

         Three channels now, and the one doing most of the work is the one
         that was missing.

         SATURATION OVERSHOOTS. A word goes past its settled colour on the
         way in -- half again as saturated at the peak, clamped -- and
         comes back down to the measured value. That is what makes it a
         wave of colour rather than a wave of brightness.

         OPACITY CARRIES THE POP. These words sit at a quarter of full
         strength in this step, which is right for a volume you are meant
         to see through, and it is also why nothing here could ever look
         dramatic: there was no headroom. A word is lifted most of the way
         to solid as the front passes and sinks back to its quarter.

         LIGHTNESS LIFTS, BUT LESS. Enough to read as light arriving,
         little enough to leave the hue in the word.

         Longer falling than rising, like a struck note. 430ms rather than
         330: the rise is what the front is and the fall is what is left
         behind it, so the fall is the part that has to be long enough to
         still be visible across the rest of the volume. */
      for(const n of NODES){
        const k=tintOf(n);
        const o0=n.__o0===undefined?(n.__o0=n.op):n.__o0;
        let f=0;
        if(k<=0){ n.__ka=undefined; }
        else if(k<1){ f=k; n.__ka=undefined; }
        else { if(n.__ka===undefined) n.__ka=el;
               f=Math.exp(-(el-n.__ka)/430); }
        if(f>.004){
          n.hueL=.61+.17*f;
          if(n.hueS!==undefined) n.hueS=Math.min(1,n.__s0===undefined
            ? (n.__s0=n.hueS)*(1+.55*f) : n.__s0*(1+.55*f));
          n.op=Math.min(1,o0*(1+2.1*f));
        }else{
          n.hueL=undefined; n.op=o0;
          if(n.__s0!==undefined){ n.hueS=n.__s0; }
        }
      }
      place(curA,curB);
    });
    for(const n of NODES){
      n.hueL=undefined; n.__ka=undefined;
      if(n.__o0!==undefined){ n.op=n.__o0; n.__o0=undefined; }
      if(n.__s0!==undefined){ n.hueS=n.__s0; n.__s0=undefined; }
    }
    if(me!==run) throw ABORT;

    /* ---------- 5 · one word at a time ---------- */
    mark(me,5,"5 / 7");
    /* where the beat below starts its single movement from, handed over by
       the frame that used to run the turn */
    let FRA=null, FRB=null, FRS=null;
    for(let i=0;i<plan.length;i++){
      const P=plan[i];
      census(i);
      if(i){
        const fA=curA, fB=curB, fS=SH.clone();
        /* where this beat's single movement sets off from, and at what
           speed: wherever the last one had drifted to, which is what makes
           the string of them continuous. The movement itself, and the
           overshoot that keeps it from stopping on the word, are worked out
           below where the whole leg is timed. */
        FRA=fA; FRB=fB; FRS=fS;   /* the beat below is one movement, see there */
      }
      /* SAY WHAT THE LINES ARE, NOT JUST WHAT ONE OF THEM MEANS.

         A beat drew four to eight lines into the word and captioned at most
         one of them, which made the drawn ones look decorative and the
         captioned one look arbitrary. They are two different measurements
         and the step never said so.

         The lines are a ranking: of the whole candidate pool, these are the
         words standing highest above this one at the top of the stack that
         its own embedding neighbourhood did not already contain. That is
         the sentence's doing, and it is a correlation, true of this run.

         The caption is an ablation, which is a stronger and much more
         expensive claim: that word was replaced with neutral tokens of the
         same length, the sentence was run again, and this is the company
         that fell furthest. Only a pair that survives that gets a sentence
         printed on it, and only when the word doing the pushing carries
         meaning rather than grammar. So most lines have no caption, and the
         reason is worth a clause rather than a silence. */
      const N=P.adds.length;
      /* THE ABLATION CLAUSE IS OFF THE CAPTION.

         "Take X out of the question and Y goes with it" is the one
         measurement here a reader cannot see for themselves, and that is
         exactly why it does not belong in a line that has about three
         seconds to be read next to a volume that is moving. It doubled the
         length of every beat's caption, pushed it to four lines on a
         phone, and asked somebody watching a rotation to hold two words
         and a counterfactual in their head at once. The labels in the
         volume already say which word suggests which, which is the same
         measurement, placed on the thing it is about. */
      const LINE=(N
        ? "“"+P.w+"” pulls in "+N+" word"+(N>1?"s":"")
          +" the sentence put in reach"
        : "“"+P.w+"”, and the neighbourhood it arrived with");
      /* ONE MOVEMENT PER BEAT, WITH THE WORD IN THE MIDDLE OF IT.

         This was two clocks and that is what the stopping was. The first
         eased OUT, so by its last frame the camera was barely moving; the
         second eased IN from nothing, so it set off again from a standstill.
         Between them the velocity went to zero and back, once per word,
         seven times, and no amount of tuning either curve separately fixes
         a seam that is made by there being two of them.

         One clock, one curve, decelerating the whole way. It is aimed past
         the word rather than at it -- 43% past, which is the fraction that
         puts the word exactly under the camera at the moment the labels
         appear, worked out from where this ease is at that instant. So the
         camera is still travelling when the beat's claim arrives, it is
         travelling slowly, and it keeps going. Nothing stops. The next beat
         picks it up wherever it has drifted to and sets off again, which is
         an acceleration away from a word rather than a start from a dead
         stop, and that is what makes the string of them read as one pass
         through a space instead of seven visits. */
      const LEG=TURN+WORK, HIT=1-Math.pow(1-TURN/LEG,2.3);
      const tA=FRA===null?curA:FRA, tB=FRB===null?curB:FRB;
      const gA=AIM[i][0]+(AIM[i][0]-tA)*(1/HIT-1);
      const gB=AIM[i][1]+(AIM[i][1]-tB)*(1/HIT-1);
      const sS=FRS||SH.clone();
      let said=false;
      await clock(LEG,(_,el)=>{
        const e=1-Math.pow(1-cl(el/LEG),2.3);
        curA=lerp(tA,gA,e); curB=lerp(tB,gB,e);
        if(el<TURN){
          /* still arriving: the web rebuilds during the turn, so the
             rotation is what makes the new volume rather than something
             that happens to it */
          const t=cl(el/TURN);
          SH.lerpVectors(sS,SHA[i],1-Math.pow(1-t,2.3));
          CUR=i; CLIT=io(t)*.5;
          light(i,0,0,io(cl(el/(TURN*.86))));
        }else{
          if(!said){ said=true; hud(LINE); }
          const w=el-TURN;
          const lit=io(cl(w/420)), arrive=io(cl((w-280)/1050));
          P.adds.forEach(o=>HSN[o.j].lerpVectors(o.from,o.to,arrive));
          SH.copy(SHA[i]);
          CUR=i; CLIT=.42+lit*.58;
          light(i,lit,arrive,1);
        }
        place(curA,curB);
      });
      if(me!==run) throw ABORT;
      FRA=null; FRB=null; FRS=null;
    }
    if(window.glint) window.glint();   /* and now all of it at once */

    /* ---------- 6 · all of it, then into the cursor ---------- */
    mark(me,6,"6 / 7");
    /* EVERY SUGGESTION IN THE QUESTION, AT ONCE. See the note in LATE. The
       beats resolved the sentence a word at a time; this is the sentence
       resolved. It holds long enough to read two or three of them and not
       long enough to start auditing the faint ones, and it is its own stop
       in presenter mode, because it is the last thing to say about the
       volume before the volume stops existing. */
    hud("every word of the question, acting on every other");
    FIN=true;
    await clock(2500,(_,el)=>{
      ALLLAB=io(cl(el/760));
      curA+=0; place(curA,curB);
    });
    if(me!==run) throw ABORT;

    /* AND STRAIGHT INTO THE FOLD, WITH THE PILE STILL UP.

       There used to be a beat here that took the labels down over a third
       of a second and then re-centred the volume before folding it. Taking
       them down does not return the screen to nothing, though: it returns
       it to whatever the LAST beat was showing, which is one word in focus
       with its own two or three labels. So after the one moment where the
       whole sentence is resolved at once, the piece dropped back to a
       single word for a second and a half, and then zipped that up -- an
       interstitial that undoes the finale and makes the fold look like it
       belongs to the last beat rather than to all of them.

       The pile stays up. The re-centring still happens underneath it, and
       the labels go when the volume goes, carried off by the fold itself. */
    const keep=new Set(), brought=new Set();
    qIdx.forEach(j=>keep.add(j));
    plan.forEach(P=>{ keep.add(P.qj);
      P.adds.forEach(o=>{ keep.add(o.j); brought.add(o.j); });
      P.near.slice(0,5).forEach(r=>keep.add(recs.indexOf(r))); });
    /* What is left has to be centred and opened out before it is handed on.
       The chaff was carrying the frame: take it away and the survivors are a
       clump off to whichever side the last turn happened to leave them, and
       the fold then starts from a huddle rather than from a sentence. So the
       volume shifts until their centre is the middle of the glass and grows
       until they use it. */
    const kept=[...keep].filter(j=>HSN[j]);
    if(kept.length){
      kept.forEach(j=>SHt.add(HSN[j]));
      SHt.multiplyScalar(1/kept.length);
      SH0.copy(SH);
    }
    const op0b=nodes.map(n=>n.op), lastA=curA;
    const warm0=nodes.map(n=>n.warm===undefined?undefined:n.warm);
    /* AND THE PILE IS STILL UP WHILE IT GATHERS.

       Fading the labels at the start of this and then taking a second and a
       half to re-centre was the interstitial, the third attempt at removing
       it, and the most obvious one: for a full second after the finale the
       volume turned with no labels on it and no word in focus, going
       nowhere the viewer could name, and the fold started from THAT. It was
       not an extra state that had been left in by mistake. It was this
       state, running empty.

       So the labels hold for the whole gather and leave on the last third
       of a second of it, which puts them on screen right up to the moment
       the volume starts collapsing. The gather is shorter too: at 1600ms it
       was long enough to feel like a step of its own, and it is not one, it
       is the wind-up of the fold. */
    await clock(1420,(_,el)=>{
      const t=io(cl(el/1000));
      /* AND THE CAMERA DOES NOT MOVE AT ALL.

         This is the rotation that keeps being described as an interstitial,
         and it is not a state, it is two lines: a quarter radian of yaw and
         a glide back to the mean of the surviving words. Both were there to
         hand the fold a tidy, centred volume to collapse. The cost is that
         the last thing the labels are pinned to is one view of the space,
         and then the space turns away from it and recentres before anything
         collapses, so the zip visibly begins somewhere other than where the
         finale ended. Which is exactly the report: the start of the zip not
         matching the end of the last attention position.

         It holds still. The fold now starts from the same angle and the
         same standpoint the pile was read at, so the labels, the view they
         were drawn over, and the first frame of the collapse are all one
         continuous thing. The zip reads whatever positions it finds, so it
         needed the centring no more than it needed the yaw. */
      /* AND NOTHING SCALES EITHER.

         The yaw went, the re-centring went, and this was still here: every
         word's position multiplied by up to 1.16 across the gather, which
         is a sixteen percent push outward from the middle of the volume and
         reads exactly as the camera moving in. So the pile of labels was
         read over one view, and then, with the labels gone, the whole field
         crept toward the viewer for a second before anything collapsed.
         That is the shift. It is not a projection change and not a handover
         from three dimensions to two: it is this multiply.

         The gather now changes nothing about where anything is. Its whole
         job is to take the labels down, and the fold begins from the exact
         frame the finale ended on. */
      /* THE LABELS GO DOWN HERE, WHERE THE CODE THAT DRAWS THEM IS STILL
         RUNNING.

         Three times now the fade has been written into the fold, and three
         times it did nothing, because the thing it was fading is drawn by
         place() -- and place() is declared inside this step. When the
         step's clock ends the closure stops being called, so at the fold
         the plates were not fading to nothing, they were simply no longer
         being drawn. Measured: ten plates at alpha .88 on one frame and
         none on the next, with the alpha never having moved. The ramp was
         real, it just had no reader.

         Which is also what made the volume look like it brightened at that
         instant. A plate is a dark rounded panel with a word on it; ten of
         them leaving at once takes a good deal of dark out of the picture
         in a single frame.

         So it happens in the gather, which is the beat between the last
         thing said and the fold, and is inside this step. They dissolve
         over it and the zip begins on a clean volume. */
      LABDN=true;
      ALLLAB=1-io(cl(el/980));
      place(curA,curB);
      nodes.forEach((n,j)=>{
        const r=recs[j];
        /* THE WHOLE VOLUME GOES IN, not the shortlist. The chaff used to
           be faded out here on the reasoning that the sentence and the
           company it kept are a better thing to fold into a cursor than a
           hundred and thirty words it had stopped looking at. But the step
           before this one has just spent half a minute saying that the
           hundred and thirty words ARE the space, and that the sentence
           found its meaning by moving around in them. Emptying the room
           before the fold says the opposite: that the rest of it was
           scenery. It all goes in. The survivors come up and the rest sit
           back, so the eye still knows which is which. */
        /* AND IT DOES NOT TOUCH OPACITY EITHER.

           Same fault as the colour, one line down. The survivors were lifted
           and the rest pushed back over the gather, so between the last beat
           and the fold a hundred and thirty words that nobody had done
           anything to brightened or dimmed on their own. There is no event
           behind it. The last beat leaves the volume in a state, and that
           state is what gets folded -- the fold is where everything resolves
           together, because the fold is the thing with a reason. */
        /* and the two kinds stay apart to the end: the question's words and
           the company this sentence brought them are clay, the neighbours
           the embedding had already given them stay grey */

        /* AND NOTHING CHANGES COLOUR HERE AT ALL.

           This used to walk every word of the sentence, and the company it
           brought, from the hue it had earned over to clay -- which is a
           second statement of something the fold is about to make properly.
           The fold eases hue, saturation and every edge colour to clay
           together, over the same curve, as the whole volume collapses into
           the caret: one move, with a reason on screen for it.

           Doing it here as well meant the end of the step was three things
           on three clocks -- the labels going down, the words changing
           colour, the web thinning -- and the colour change was the one with
           no cause a reader could see. The words keep what they earned right
           up to the moment they are gathered. The gather's whole job is to
           take the labels off. */
      });
      /* AND THE WEB THINS. IT DOES NOT COLLAPSE.

         *= ran every frame. At sixty frames a second a factor that reaches
         .45 by the end of the clock is applied sixty times over, so what
         was meant to be a thinning to a bit under half took every line to
         nothing within a few frames of starting -- and the lines and the
         labels standing on them went out together, as one blink, right
         before the fold. That is the thing that was distracting: not a
         fade, a disappearance, and one with no event behind it.

         It is written against each line's own starting value now, captured
         once, so the curve is what it says it is. And it only thins -- to
         four fifths -- because these lines are going to be gathered into
         the cursor with everything they join. The fold takes them the rest
         of the way, with the rest of the volume, on the fold's clock. */
      EDGES.forEach(e=>{
        if(e.__g0===undefined) e.__g0=e.op;
        if(e.layer===0) e.op=(e.w>=.3?.30:0)*(1-t*.2);
        else if(e.__g0>0&&!e.frame) e.op=e.__g0*(1-t*.2);
      });
      recs.forEach(r=>{ if(r.e2){ if(r.__g2===undefined) r.__g2=r.e2.op;
        r.e2.op=r.__g2*(1-t*.55); } });
    });
    if(me!==run) throw ABORT;
    LATE=null;
  }

  /* ---------- 4 · compressed into the cursor ---------- */
  
  /* NO LIGHT HERE, AND THE STAGE DOES NOT TURN OVER YET.

     The light: there is already one a beat earlier, when the labels all
     arrive, and two sweeps that close together read as one thing
     stuttering rather than as two things happening.

     The stage: the fold is the last act of Attention, not the first act
     of Prediction. The volume is still the volume right up until it is a
     cursor, and calling it Prediction while a reader is watching the
     attention cloud collapse names the wrong thing on screen. It turns
     over below, where the cursor starts putting words down, which is
     where prediction actually begins. */
  hud("32 layers done, and the last position alone is read for what "
     +"comes next");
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
  await clock(2880,(_,t)=>{
    /* THE SQUEEZE WAITS FOR THE STRAGGLERS. It used to begin at 1600 while
       the last words were still travelling in, so for the better part of a
       second the band was tightening around a cursor that some of the cloud
       had not reached yet, and those words sat above it. Everything is home
       by 2050; the squeeze runs from there, which is the only way the whole
       of it ends up inside the shape the cursor is about to be. */
    const close=io(seg(t,2060,2620));
    const packed=io(seg(t,760,2050));
    const gone=seg(t,2660,2860), bye=seg(t,120,620);
    /* The fold starts from wherever the camera happens to be, orbiting and
       off centre, and the camera finds its way head-on while the fold runs.
       Nothing waits for the shot. The cloud scales with the dolly so its
       apparent size holds until the fold itself takes it. */
    /* The colour holds most of the way in and only comes home to clay at
       the end. The whole volume is being gathered now rather than a dozen
       survivors, and that volume's one distinguishing feature is that it is
       a coloured space: bleaching it on the way in threw that away a second
       after the step that spent half a minute establishing it. It resolves
       as it becomes a cursor, which is the moment there is one thing left
       to be the colour of. */
    /* and the labels go WITH it. They were taken down in the gather, in a
       third of a second, before anything had started to move -- so the one
       part of the screen carrying the step's actual claims left first and
       the collapse happened over a space that had already gone quiet. They
       hold through the gather now and ride the fold: drawn at the projected
       positions of nodes that are converging on the caret, so they draw
       themselves inward, and faded out across the first two thirds of the
       collapse rather than cut. */
    /* already down, taken off in the gather where place() still runs */
    ALLLAB=0;
    const warm=io(seg(t,1700,2660));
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
      /* IT GETS SOLID ON THE WAY IN, rather than thinner.

         Four hundred words were being faded as they packed, so the last half
         second was four hundred translucent things lying on top of each
         other in a two pixel band, each one showing through the ones in
         front: the overlaps beat against each other frame by frame and the
         whole thing shimmered just before it was supposed to become a
         steady cursor. A cursor is one opaque mark. So they go the other
         way and come up to full as they close, and since the colour is
         draining to clay over the same stretch, what the band becomes is a
         single solid clay bar, which is already the thing it is about to
         hand over to. Nothing is left to dissolve into anything. */
      n.op=(n.op0>.02?lerp(n.op0,1,close):0)*(1-gone);
    });
    EDGES.forEach((e,ei)=>{
      e.col.copy(col0[ei]).lerp(CC,warm);
      /* and the lines get out of the way instead of piling up with them: a
         line between two words a pixel apart is not a line, it is noise */
      e.op=e.op0*(1-gone)*(1-packed)*(e.stub?1-bye:1);
    });
    /* The moment the cursor exists, the page stops saying it is thinking:
       the thinking mark hands over to the cursor, because from here it is
       answering rather than working out what to answer. */
    if(t>2180 && !said){ said=1; if(window.onCursor) window.onCursor(); }
    LATE=()=>{ if(t>2180) caret(CARET,seg(t,2180,2420),t,false); };
  });
  if(me!==run) throw ABORT;
  NODES.length=0; EDGES.length=0; HITS.length=0;
  lineMat.blending=THREE.AdditiveBlending; lineMat.needsUpdate=true;
  /* HELD, THEN TWO DELIBERATE BLINKS, THEN THE WRITING.

     The handover used to run on one seven hundred millisecond clock with the
     blink built into the drawing, so what you saw depended on where in the
     blink's own cycle the fold happened to end: sometimes a solid bar,
     sometimes a half-lit one, sometimes a cursor already flashing over the
     last of the words. The timing was never stated, so it was never the
     same twice.

     Stated now, and then shortened twice. It was half a second of the solid
     bar and then off, on, off, on: a full second of blinking on top of the
     half second of holding, and on top of the half second at the tail of
     the fold where everything has already arrived and is simply sitting
     there. A second and a half of a rectangle not doing anything, which is
     a long time to look at a rectangle.

     The fold's own tail comes off first -- it ran a hundred milliseconds
     past the last word disappearing -- then the hold comes down to a beat
     rather than a pause, and the blinking to a single dark frame before the
     writing. Solid, dark, writing. The punctuation is still there; it is
     a comma now instead of a full stop. */
  await clock(120,(_,el)=>{ LATE=()=>caret(CARET,1,el,false); });
  if(me!==run) throw ABORT;
  await clock(315,(_,el)=>{ LATE=()=>caret(CARET,.10,el,false); });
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
  mark(me,7,"writing");
  /* NO FIFTH STAGE. Prediction carries through to the end.

     Reading the last position and drawing from what it says are not two
     stages, they are one sentence: the distribution IS the prediction, and
     sampling is how you get a word out of it. Splitting them put a stage
     change in the middle of the one continuous thing the piece does -- the
     answer arriving -- and the heading changed under a reader watching a
     word appear. The caption carries the sampling; the stage stays put. */
  stage(4,"Prediction");
  hud("one word drawn from 49,152 candidates, then the whole thing "
     +"run again");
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
window.setPaused=v=>{paused=v; if(!v){ atMark=false; haltAt=0; }};
/* the volume may be turned by hand while the run is held, and only then: a
   drag during the sequence would be fighting the thing it is trying to show */
/* Steps three and four, which is for as long as there is a volume to turn:
   the stop anybody explores from is the END of step three, and by then the
   step counter has moved on to four. Tied to three alone it was available
   only at the moment before the cloud had been drawn. */
window.canOrbit=()=>paused&&live&&(curStep>=3&&curStep<=6);

/* ---- WHAT A WORD IS, asked of the recording rather than of the picture ----

   Everything the panel can say about a word is already in G.ctx, keyed by
   the word itself, so none of this needs the cloud to carry it: a word is
   looked up, not tagged. For one of the question's own words that means who
   moves it and how far. For anything else it means where it stood in each
   pool it belongs to before the sentence was read and where it stands after,
   which is the step's claim stated as two numbers about one word. */
const rankIn=(row,j)=>{ let r=1; for(let k=0;k<row.length;k++) if(row[k]>row[j]) r++; return r; };
window.wordInfo=w=>{
  if(!G||!G.ctx||!G.ctx.words||!w) return null;
  const lw=w.toLowerCase(), C=G.ctx.words;
  const me=C.filter(e=>e.w.toLowerCase()===lw)[0];
  const out={w:w, focus:null, pools:[]};
  if(me){
    /* the same floor the labels use. Below it the measurement is real and
       the sentence it would make is not: a row reading "keep puts computer
       here" at a strength of nought is a claim with nothing behind it, and
       four of those under a word is worse than saying nothing. */
    out.focus=(me.pull||[]).filter(q=>q[4]&&q[1]>=LBL).sort((a,b)=>b[1]-a[1])
      .map(q=>({from:q[0], str:q[1], via:q[2], c:trust(me,q[2])}));
  }
  for(const e of C){
    let j=-1;
    for(let k=0;k<e.pool.length;k++) if(e.pool[k].toLowerCase()===lw){ j=k; break; }
    if(j<0) continue;
    const a=e.at[0], z=e.at[e.at.length-1];
    out.pools.push({focus:e.w, n:e.pool.length, own:!!e.from[j],
                    before:rankIn(a,j), after:rankIn(z,j)});
  }
  out.pools.sort((a,b)=>(a.after-a.before)-(b.after-b.before));
  return (out.focus||out.pools.length)?out:null;
};
/* the word under a point on the stage, nearest first: the list is drawn far
   to near, so the last match is the one on top */
window.pickWord=(px,py)=>{
  for(let i=HOT.length-1;i>=0;i--){
    const h=HOT[i];
    if(Math.abs(px-h.x)<=h.hw&&Math.abs(py-h.y)<=h.hh)
      return {w:h.w, q:!!(h.n.rec&&h.n.rec.role===0)};
  }
  return null;
};
window.qWords=()=>(G&&G.ctx&&G.ctx.words)?G.ctx.words.map(e=>e.w):[];

/* ---- A WORD TAKEN OUT OF THE SENTENCE ----

   The capture measured this for every pair: replace a word with a neutral
   token, run the sentence again, and rank every other word's pool against
   what it was. All of it is in the recording, so switching a word off here
   is not a simulation of the experiment, it is the experiment's own numbers
   put back on the screen the moment somebody asks for them. */
let OFF=null;
window.ablate=w=>{
  OFF=w||null;
  for(const n of NODES) n.abl=0;
  if(!OFF||!G||!G.ctx||!G.ctx.words) return OFF;
  const lo=OFF.toLowerCase();
  const delta=new Map();
  for(const e of G.ctx.words){
    const row=(e.pull||[]).filter(q=>q[0].toLowerCase()===lo&&q.length>5&&q[5])[0];
    if(!row) continue;
    const z=e.at[e.at.length-1], alt=row[5];
    for(let j=0;j<e.pool.length&&j<alt.length;j++){
      const k=e.pool[j].toLowerCase(), d=alt[j]-z[j];
      if(!delta.has(k)||Math.abs(d)>Math.abs(delta.get(k))) delta.set(k,d);
    }
  }
  for(const n of NODES){
    if(!n.w) continue;
    const d=delta.get(n.w.toLowerCase());
    n.abl=(d===undefined)?0:d;
  }
  return OFF;
};
window.ablatedBy=()=>OFF;
window.orbit=(dx,dy)=>{
  ORBED=true; AUTO=false;
  ORBA-=dx*ORBYAW;
  ORBP=cl2(ORBP+dy*ORBPIT,-ORBPMAX,ORBPMAX);
};
window.orbitHome=()=>{ ORBA=0; ORBP=0; ORBED=false; AUTO=false; };
const cl2=(v,a,b)=>v<a?a:(v>b?b:v);
/* whether forward and back have been used, which is how the page knows to
   stop once more before the doors close: by then the engine's sequence is
   over and there are no marks left to stop at */
window.stepped=()=>stepped;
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
/* FORWARD: to the end of this step, and stop there.
   At a boundary that means playing the step that has not run yet. Inside one
   it means finishing what is in flight, which is the skip. */
window.advance=()=>{
  if(!G) return false;
  stepped=true;
  if(!live){
    /* the sequence is over and the page is holding before the close: there is
       nothing to run, only something to let go of */
    if(paused){ paused=false; atMark=false; if(window.pauseUI) window.pauseUI(); return true; }
    return false;
  }
  if(atMark && paused && curStep<stepsN){
    haltAt=curStep+1; paused=false; atMark=false;
    if(window.pauseUI) window.pauseUI();
    return true;
  }
  if(atMark && paused && curStep>=stepsN){
    /* the last step: let it play, and the page stops once more of its own
       accord before the glass shuts */
    paused=false; atMark=false; if(window.pauseUI) window.pauseUI();
    return true;
  }
  return window.seekStep(1);
};
window.seekStep=d=>{
  if(!G || !live) return false;
  stepped=true;
  /* Counting from the step being travelled TO, not the one last marked, so
     that two quick presses move two steps instead of twice to the same one.
     This is the whole of the rapid-clicking fix: a press during a seek
     retargets it rather than racing a second one against it. */
  const from=seekTo>=0?seekTo:curStep;
  const want=Math.max(1,Math.min(stepsN,from+d));
  if(want===from) return false;
  seekTo=want; haltAt=0; atMark=false;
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
      +"candidates and their shares in the last step are the model's actual "
      +"next-token distributions.";
  /* Step three is one real attention head. Every word shown is run through
     the model on its own, its key vector at that layer is read out of the KV
     cache, and the volume is laid out along three of the sixty-four
     directions that head reads with: the second, third and fourth. The first
     is dropped, and that is worth saying out loud, because in some of these
     heads it holds 99.8% of the spread. Every word has a large component
     along it, so nothing is told apart by it; it is the channel a head
     pushes its softmax down when it has nothing to say, which is the
     attention sink. Draw it and you get a line. */
  /* How big the dropped direction is varies by head, from a sixth of the
     spread to very nearly all of it, so the note states this question's own
     number and only calls it the sink where it is actually behaving like
     one. A fixed sentence would have been false on four questions in five. */
  /* the same choice buildCloud makes, made the same way, because the note is
     often written before the cloud has been built for this question */
  const HVN=G.heads&&G.heads.views;
  const HVS=HVN?HVN[Math.min(1,HVN.length-1)]:null;
  const sh=HVS?HVS.shared:0;
  const sink=HVS
    ? " The volume in step three is one real attention head, layer "+HVS.l
      +" head "+HVS.h+". Each word is placed by its key vector at that layer, "
      +"along three of the sixty-four directions the head reads with: the "
      +"second, third and fourth. The first is dropped, because every word "
      +"has a large component along it and it therefore separates nothing. It "
      +"holds "+(sh*100).toFixed(sh>=.985?1:0)+"% of the spread in this head"
      +(sh>=.5
        ? ", which is the attention sink: the channel a head pushes its softmax "
          +"down when it has nothing to say. Drawn, it is a line."
        : ", and as much as 99.8% in some of the other heads here, where it is "
          +"the attention sink and drawn it is a line.")
    : "";
  /* and the claim the step is actually making, which is a second measurement
     on top of the first and the one a reader is most likely to doubt */
  const pull=(G.ctx&&G.ctx.words&&G.ctx.words.length)
    ? " The company each word picks up is its ranking at layer 31 against the "
      +"same pool. Which other word in the question is responsible for it is "
      +"measured by replacing that word with neutral tokens of the same "
      +"length, running the sentence again and reading which of the company "
      +"falls furthest. Replacing rather than deleting is the whole of it: "
      +"deleting a token shifts every position after it, and the answer then "
      +"always came back as whichever word came before."
    : "";
  $("note").innerHTML="<b>What is real here.</b> "+real+sink+pull
   +" The turning, the fold into the cursor and the tray are staging.";
}
window.setNote=note;
resize(); requestAnimationFrame(frame);
