// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Clint Beharry
/* ---------------------------------------------------------------------------
   The thread.

   One question at a time gets the visualisation: the stage and the question
   bubble are single elements that move into whichever exchange is current,
   because the WebGL context cannot be cloned per turn. Older exchanges keep
   their text, which is what a chat thread shows anyway once the model has
   stopped thinking.
--------------------------------------------------------------------------- */

const SUGGEST = [
  "Why is the sky blue?",
  "What is a prime number?",
  "How does a fridge keep things cold?",
  "What makes bread rise?",
];

const MB = 270;   /* q4f16: 4-bit weights, fp16 embedding table */
/* HOW LONG IS THE QUESTION ALLOWED TO BE.

   Not a guess. Every word of it that carries meaning costs twenty forward
   passes to find what could stand in its place, every word that carries
   grammar costs eight, and each of those passes runs the whole sentence, so
   the bill grows with the question twice over. The five recorded questions
   are four to seven words. At sixteen it is something like a hundred and
   sixty passes and a fifteen second wait, which is as long as a progress
   count can hold anybody. An essay pasted in would not break it; it would
   sit there for several minutes looking broken, which is worse.

   A hundred characters, enforced on the field itself, so the limit is felt
   as the field declining to take more rather than as a refusal after the
   fact. */
const MAXQ = 100;

/* WHERE THE WEIGHTS GO, AND WHETHER THEY ARE ALREADY THERE.

   transformers.js keeps them in the Cache Storage of this origin, which is
   not the downloads folder and not anywhere the visitor can see without
   opening devtools. Two consequences worth handling rather than explaining.

   The page did not look. It asked permission once per page load and kept the
   answer in a variable, so a refresh asked again -- identical wording,
   identical two hundred and seventy megabytes, no hint that the file it was
   about to ask for is already sitting on the disk. Anybody would conclude it
   downloads every time. It does not; it never did. Now the cache is read
   before the question is asked, and if the weights are there the question
   does not need asking.

   And since it is a quarter of a gigabyte in a place nobody thinks to look,
   the page says where it is and offers to remove it. */
const WCACHE = /SmolLM2-360M-Instruct/i;
let cached = null;      /* null: not looked yet */

async function weights(){
  const out = [];
  try{
    if(!self.caches) return out;
    for(const name of await caches.keys()){
      const c = await caches.open(name);
      for(const req of await c.keys())
        if(WCACHE.test(req.url)) out.push({ name, req });
    }
  }catch{ /* storage walled off: treated as not there, which is safe */ }
  return out;
}

async function weighIn(){
  const hits = await weights();
  /* the big one is the only one that matters: the tokenizer and the configs
     are kilobytes and prove nothing about whether the model is ready */
  const big = hits.filter(h => /\.onnx(_data)?(\?|$)/i.test(h.req.url));
  cached = big.length > 0;
  let bytes = 0;
  if(cached) for(const h of hits){
    try{
      const r = await (await caches.open(h.name)).match(h.req);
      const n = +(r && r.headers.get("content-length"));
      if(n > 0) bytes += n;
    }catch{}
  }
  return { cached, bytes };
}

async function dropWeights(){
  for(const h of await weights()){
    try{ await (await caches.open(h.name)).delete(h.req); }catch{}
  }
  cached = false;
}

const norm = s => s.toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
const RECORDED = (window.SEEDS || []).filter(g => g && g.q && g.reply);
const findSeed = t => RECORDED.find(g => norm(g.prompt) === norm(t));
const esc = s => String(s).replace(/[&<>]/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;" }[c]));

let token = 0, last = null, LIVE = null, loading = null, okToLoad = false;
const log = $("log"), thread = $("thread");
const scroll = () => { thread.scrollTop = thread.scrollHeight; };
/* Scrolling to the bottom is right while text is arriving, and wrong when a
   400px stage has just appeared: that puts its top above the fold and the
   whole sequence plays out of sight. This brings a turn's top into view. */
function showTurn(t){
  if(!t) return;
  const r = t.getBoundingClientRect(), v = thread.getBoundingClientRect();
  thread.scrollTop += (r.top - v.top) - 14;
}

/* ---- turns ---- */
function turn(role){
  const t = document.createElement("div");
  t.className = "turn " + role;
  if(role === "bot"){
    const w = document.createElement("p");
    w.className = "who";
    t.appendChild(w);
    /* The transport is one element handed from turn to turn, the way the
       caption is: there is only ever one sequence running, so there is only
       ever one thing to steer. Steering, mark and caption share one line:
       stacked, the row was fifty-four pixels of machinery standing between
       the question and the answer. */
    const row = document.createElement("span");
    row.className = "wrow";
    w.appendChild(row);
    const tr = $("tr");
    if(tr) claim(tr, row);
    const mark = document.createElement("span");
    mark.className = "think";
    mark.innerHTML = "<b></b><b></b><b></b>";
    row.appendChild(mark);
    const h = $("hud");
    if(h){ claim(h, row); h.textContent = ""; }
    /* the pill opens on the first stage rather than on nothing: the run
       begins at Tokenize whatever else is still loading, so there is no
       moment where the stepper is showing a blank where a number goes */
    if(window.setStage) window.setStage(1, "Tokenize");
    else { const hs = $("hs"); if(hs) hs.textContent = ""; }
  }
  log.appendChild(t);
  const pad = $("pad");
  if(pad){ pad.style.height = "0px"; log.appendChild(pad); }
  scroll();
  return t;
}
/* The caption, not the whole line. Setting textContent on .who wiped out the
   thinking mark and the caption element sitting inside it, which is how the
   mark vanished and every later turn found no #hud to write to.

   The stage name used to live in here too, which made clearing it by text
   a trap. It has moved into the steering, where it belongs, so this is one
   line of text again and the trap is gone with it. */
const who = (t, s) => { const h = t.querySelector("#hud"); if(h) h.textContent = s; };

/* The two single elements, handed from turn to turn. What they leave behind
   is a copy, so scrolling back still shows what was asked. */
function claim(el, host){
  if(el.parentNode === host && el.parentNode.id !== "park") return;
  if(el.parentNode && el.parentNode.id !== "park"){
    const still = el.cloneNode(true);
    /* every id, not just the one on top. The transport is a span with three
       buttons inside it, and a copy left behind kept #prev, #pause and #next
       on its own dead children: from then on getElementById returned whichever
       came first in the document, which was the copy, and the controls stopped
       responding while looking perfectly normal. Handing a turn back its own
       transport made a second copy every time. */
    still.removeAttribute("id");
    still.querySelectorAll("[id]").forEach(n => n.removeAttribute("id"));
    if(el.id === "stage") still.remove(); else el.parentNode.insertBefore(still, el);
  }
  host.appendChild(el);
}

function say(t, text, cls){
  const p = document.createElement("p");
  p.className = cls || "answer";
  p.textContent = text;
  t.appendChild(p); scroll();
  return p;
}

/* ---------------------------------------------------------------------------
   The roads not taken.

   For every word of every recorded answer, the next few likeliest words the
   model did NOT use were forced in that word's place offline and the model
   let run from there. One fork deep, which is as far as a file can go: the
   whole tree is the model itself, and that is what the download is for.

   Fetched the first time an answer finishes, not with the page: it is a few
   tens of kilobytes over the wire, and most readers never fork at all.
--------------------------------------------------------------------------- */
const BRANCH = {}, WAITING = {};
window.onBranches = (i, data) => {
  BRANCH[i] = data;
  (WAITING[i] || []).forEach(r => r(data)); delete WAITING[i];
};
/* AND WHERE EACH OF THOSE WORDS STANDS.

   A branch offers words the recorded answer never reached, and the colour in
   this piece means one thing: where a word sits in the attention head the
   cloud is drawn in. A word with no measured position therefore has no
   colour it is entitled to, and the alternative would have been a second
   scheme that merely looks like the first.

   So they were measured. capture-branch-hue.py reads the three heads back
   out of the recording, re-runs the cloud's own words to rebuild each head's
   frame -- its centre, its directions and its scale, reproducing the
   recording's numbers to the last decimal -- and projects the branch
   vocabulary through that same frame. 1,874 words across the five questions,
   about 30KB each, fetched beside the branches and merged into the table the
   colour rule already reads. Nothing in the cloud moves: the frame was fixed
   before these words were put in it. */
/* Kept in a bag of their own as well as handed over, because the table the
   colour rule reads is rebuilt for each question and a hue that arrived
   during the last one would otherwise be gone by the next. */
window.PENDHUE = window.PENDHUE || {};
window.onBranchHue = (i, ax) => {
  for(const w in ax) window.PENDHUE[w] = ax[w];
  if(window.addHues) window.addHues(ax);
};
function loadBranches(i){
  if(BRANCH[i]) return Promise.resolve(BRANCH[i]);
  return new Promise(resolve => {
    (WAITING[i] = WAITING[i] || []).push(resolve);
    if(WAITING[i].length > 1) return;          /* already on its way */
    const h = document.createElement("script");
    h.src = "branches/h" + i + ".js";
    h.onerror = () => {};          /* the branches still work without colour */
    document.head.appendChild(h);
    const s = document.createElement("script");
    s.src = "branches/b" + i + ".js";
    s.onerror = () => window.onBranches(i, null);
    document.head.appendChild(s);
  });
}

/* ---- the one question the page asks ---- */
function gate(t, text, quiet){
  return new Promise(resolve => {
    const g = document.createElement("div");
    g.className = "gate";
    g.innerHTML = cached
      ? "<p>The model is already in this browser's storage for this site, from "
        + "a previous visit. Nothing to download and nothing to send: it runs "
        + "in this tab.</p><div class='row'></div>"
      : "<p>The five questions here are recorded. Anything else runs the model "
        + "itself, in this tab: <b>" + MB + " MB</b>, kept in this browser's "
        + "storage for this site afterwards, so it is fetched once. Nothing you "
        + "type leaves the page.</p><div class='row'></div>";
    const row = g.querySelector(".row");
    const go = document.createElement("button");
    go.className = "go"; go.textContent = cached ? "Use it" : "Get the model";
    const no = document.createElement("button");
    no.textContent = "Not now";
    row.append(go, no);
    t.appendChild(g); scroll();
    go.onclick = () => { g.remove(); okToLoad = true; setGate(); resolve(true); };
    no.onclick = () => {
      g.remove();
      /* in the sheet the list comes straight back, which says it better than
         a sentence would */
      if(!quiet) say(t, "Left it. The suggested questions below are already "
        + "answered and need no download.");
      resolve(false);
    };
  });
}

/* ---- the model, on first need ---- */
async function provider(onPct){
  if(LIVE) return LIVE;
  window.onLiveStatus = (msg, bad) => { if(!bad && onPct) onPct(msg); };
  if(!loading) loading = (async () => {
    const m = await import("./live.js");
    const ok = await m.load();
    if(!ok) throw new Error((window.LIVE && window.LIVE.error) || "the model would not load");
    LIVE = m; setGate(); return m;
  })();
  return loading;
}

/* The question in the thread, split the way the engine wants to launch it:
   one element per word, so step one can measure where each word is sitting
   and fly it from exactly there. The engine rebuilds these when it runs, to
   clear the marks a previous pass left on them, but it no longer owns when
   they appear. */
function showQuestion(text){
  const q = $("q");
  q.innerHTML = "";
  text.split(/(?=\s)/).forEach(w => {
    const b = document.createElement("b"); b.textContent = w; q.appendChild(b); });
  q.style.opacity = 0;
  requestAnimationFrame(() => { q.style.opacity = 1; });
}

/* Keep the thread at a given scroll position, making room for it if the
   thread is not tall enough to hold it. Everything that lands after an
   answer does, the controls under it and anything the inspector adds, is
   laid out below the answer and therefore cannot move it; the only thing
   that can is the scroll being clamped, so this is the one thing to guard. */
function hold(th, want){
  const pad = $("pad") || (() => {
    const d = document.createElement("div");
    d.id = "pad"; d.setAttribute("aria-hidden", "true");
    /* the log is a flex column, and a flex child with a height is still a
       flex child: left to itself it shrank to whatever space was going,
       which for a pad whose entire job is to BE space meant it gave back
       about two fifths of what it was asked for */
    d.style.flex = "0 0 auto";
    log.appendChild(d); return d;
  })();
  if(want <= 0){ pad.style.height = "0px"; th.scrollTop = Math.max(0, want); return; }
  /* Asked for, then checked, rather than worked out. The arithmetic version
     read the scroll room as scrollHeight minus clientHeight, which reports
     nought both when the content exactly fills the thread and when it falls
     a hundred pixels short of filling it, so the pad came out short by
     however much slack there already was. Setting it, reading back what the
     thread actually did, and making up the difference converges in two
     passes and does not care what the layout is doing. */
  let h = 0;
  pad.style.height = "0px";
  th.scrollTop = want;
  for(let i = 0; i < 3 && th.scrollTop < want - .5; i++){
    h += want - th.scrollTop;
    pad.style.height = h + "px";
    th.scrollTop = want;
  }
}

/* Keep an element exactly where it is on the screen, whatever has just been
   added below it or taken away. hold() pins a scroll position at the moment
   it is called, which is enough when nothing changes afterwards, and things
   do change afterwards: the controls arrive, the inspector marks the
   paragraph up, a field of candidate words is torn down. Any of those can
   alter the thread's height, and a thread whose height changes while it is
   scrolled to its limit gets its scroll clamped, which moves everything.
   Checked again a moment later, and once more after that, the position
   survives all of it. */
function pin(th, el, y){
  if(!th || !el) return;
  const go = () => {
    if(!el.isConnected) return stop();
    const now = el.getBoundingClientRect().top;
    if(Math.abs(now - y) > .5) hold(th, Math.round(th.scrollTop + now - y));
  };
  /* Watched, not polled. Three checks over a second and a quarter caught
     the controls arriving and the inspector marking the paragraph up, and
     missed whatever settles at six seconds: a phone still slid four pixels
     after the checking had stopped. What moves the answer is the thread's
     height changing, so that is the thing to watch, and then the answer is
     put back the moment it happens rather than at times guessed in advance.
     It stops when the turn stops being the last one, because from then on
     the page belongs to the next question. */
  let ro = null;
  const stop = () => { if(ro){ ro.disconnect(); ro = null; } };
  go();
  if(typeof ResizeObserver === "function"){
    ro = new ResizeObserver(go);
    ro.observe(log);
    if(el.parentElement) ro.observe(el.parentElement);
  }
  pin.stop && pin.stop();
  pin.stop = stop;
  /* and a backstop, for a change that moves nothing's box: a late webfont,
     an image, anything that reflows without resizing what is being watched */
  [160, 500, 1200, 2600].forEach(ms => setTimeout(() => { if(ro) go(); }, ms));
}

/* ---- ask ---- */
/* ---------------------------------------------------------------------------
   THE ABOUT PANEL: opened on a press, dismissed three ways.

   Hover was wrong for it. The panel is most of the height of the window and
   it stands over the question box, so opening it on approach meant every
   pointer crossing the bottom of the page on its way somewhere else put it
   in the way of the one control the page is for. Something that large is
   not a tooltip. It is a place you go when you want it.

   So: press to open, and it stays. Out again by its own close, by a press
   anywhere outside it, or by Escape -- three ways because the three kinds
   of person reaching for it are different, and the one on a phone has only
   the first two. Escape returns the focus to the button it came from,
   since the panel is a dialog and leaving focus adrift inside a hidden
   thing is how a keyboard user gets stranded. */
/* THE LIGHT ACROSS THE PANE, ON DEMAND.

   It was built into the two moments the doors move, which is where it
   started and not the only place it belongs: it is the piece saying
   something has happened behind the glass, and several things happen
   behind the glass without the doors touching them. The engine asks for it
   at the ones that are a change of subject rather than a change of pace. */
window.glint = (rev) => {
  const st = $("stage");
  if(!st || !st.offsetParent) return;
  st.classList.remove("sweep", "rev");
  void st.offsetWidth;                /* so the animation restarts */
  st.classList.add("sweep");
  if(rev) st.classList.add("rev");
  setTimeout(() => st.classList.remove("sweep", "rev"), 1200);
};

function wireAbout(){
  const row = $("brand"), btn = $("info"), x = $("aboutx");
  if(!row || !btn) return;
  const shut = () => { row.classList.remove("on");
    btn.setAttribute("aria-expanded", "false"); };
  const open = () => { row.classList.add("on");
    btn.setAttribute("aria-expanded", "true"); };
  btn.addEventListener("click", e => {
    e.preventDefault(); e.stopPropagation();
    row.classList.contains("on") ? shut() : open();
  });
  if(x) x.addEventListener("click", e => {
    e.preventDefault(); e.stopPropagation(); shut(); btn.focus();
  });
  document.addEventListener("pointerdown", e => {
    if(row.classList.contains("on") && !row.contains(e.target)) shut();
  });
  addEventListener("keydown", e => {
    if(e.key === "Escape" && row.classList.contains("on")){ shut(); btn.focus(); }
  });
}
wireAbout();

async function ask(text){
  const my = ++token;
  if(window.stopRun) window.stopRun();
  /* AND ANY BRANCH VIEW STANDING OPEN ON AN OLDER ANSWER SHUTS.

     It belongs to that answer and it hides it while it is up, so a question
     asked with one open left the previous turn as a tree floating over a
     paragraph that had been taken out of the flow: the old answer gone, its
     glass still open above the new one, and nothing in the new turn with
     any reason to tidy up after it. The view is a way of looking at an
     answer, and asking something else is done looking. */
  if(window.closeBranchView) closeBranchView();
  /* and the pad the last close left holding its answer up goes now, while
     the thread is about to grow by a whole turn and the bottom of it is not
     where anyone is looking */
  document.querySelectorAll(".floorpad").forEach(n => n.remove());
  /* and the steering starts from nothing. The stage name is written by the
     run and only ever overwritten, never cleared, so a second question began
     with "5. Sample" over its first frame -- the last thing the PREVIOUS
     answer had been doing, sitting above a question that had not been
     tokenized yet. */
  if(window.setStage) window.setStage(1, "Tokenize");
  const hd0 = $("hud"); if(hd0) hd0.textContent = "";
  /* AND THE LAST ANSWER STOPS BEING HELD IN PLACE.

     The watcher that keeps a finished answer from drifting is looking at the
     thread's height, and the next question changes the thread's height by
     four hundred and fifty pixels when its glass opens. So it did exactly
     what it was built to do: it scrolled the thread back to keep the
     previous answer where it was, which is the opposite of what is wanted
     once there is a new question to watch. It is released the moment another
     one is asked. */
  if(pin.stop) pin.stop();

  const ut = turn("user");
  claim($("q"), ut);
  /* AND IT IS THERE BEFORE ANYTHING ELSE IS.

     The bubble used to be filled by the engine, which does not start until
     the tray has finished opening, so there was a second of blank glass
     with no question above it and the sentence turned up at about the same
     moment its words started flying out of it. The whole of step one is
     the question leaving the thread, and it cannot leave somewhere it has
     not arrived. Filling it here, on the press, means the bubble lands
     first and the tokenizing is read as coming OUT of it. */
  showQuestion(text);

  const bt = turn("bot");
  bt.classList.add("working");
  who(bt, "thinking");

  const seed = findSeed(text);
  let G = seed;
  const qi = seed ? RECORDED.indexOf(seed) : -1;

  if(!G){
    if(!LIVE && !okToLoad){
      who(bt, "one thing first");
      bt.classList.remove("working");
      const yes = await gate(bt, text);
      if(!yes || my !== token) return;
      bt.classList.add("working");
      who(bt, "thinking");
    }
    /* IN THE CAPTION, NOT IN THE ANSWER.

       Getting the model and reading the question were being written where the
       answer goes, at the size the answer is written, which made the
       preparation look like a different piece of software from the sequence
       it is preparing for. Every other thing this page has to say about what
       it is doing it says in one line of mono next to three pulsing dots.
       This is the same kind of remark and it belongs in the same place. The
       steering greys out while it runs, because there is nothing to steer
       yet. */
    const steer = [$("prev"), $("pause"), $("next")];
    steer.forEach(b => { if(b) b.disabled = true; });
    let note = null;
    try{
      const m = await provider(msg => { if(my === token) who(bt, "getting the model, " + msg); });
      if(my !== token) return;
      who(bt, "reading your question");
      /* This takes a few seconds for a question nobody has recorded: the
         company each word keeps is measured by putting twenty candidates in
         its place and running the sentence for each one, and there is no
         shortcut to that. So it says how far along it is. */
      const { q, ctx } = await m.associate(text, pct => {
        if(my === token) who(bt, "reading your question, " + pct + "%");
      });
      if(my !== token) return;
      const steps = await m.generate(text, undefined, (st, all) => {
        if(my === token) who(bt, "writing the answer, " + all.length + " words so far");
      });
      if(my !== token) return;
      if(!steps.length) throw new Error("the model stopped before saying anything");
      G = { prompt: text, q, ctx, emerge: m.concepts(steps, q.map(x => x.w)),
            reply: m.toReply(steps), said: m.sayWhat(steps), live: true };
    }catch(e){
      if(my !== token) return;
      bt.classList.remove("working");
      who(bt, "could not answer");
      /* a failure is not a progress note: it has to stay on the page and be
         read, so it goes where the answer would have gone */
      note = say(bt, "", "answer");
      const blocked = /dynamically imported|fetch|network/i.test(e.message);
      note.textContent = blocked
        ? "The model's weights could not be fetched from here. The suggested "
          + "questions below are already answered and need no download."
        : e.message + ".";
      return;
    }finally{
      steer.forEach(b => { if(b) b.disabled = false; });
    }
    if(note) note.remove();
  }

  if(my !== token) return;
  last = G;
  bt.dataset.qi = qi;
  await runInto(bt, G, qi, my);
}

/* ONE TURN, RUN AGAIN.

   Stepping back out of a finished answer used to ask the question over, and
   asking the question makes a turn: a second question bubble, a second
   caption, a second tray, with the first answer still sitting above them.
   Press it twice and there were three. The sequence is a thing that happens
   to ONE message, so running it again happens to that same message: the
   answer and its controls come off, the caption comes back, and the tray
   opens in the place it opened the first time.

   `at` is where the engine leaves its cursor, and everything after it is the
   page's half of the sequence, so it lives here rather than in ask(), where
   only the first run could reach it. */
async function runInto(bt, G, qi, my){
  /* A turn remembers the question it answered. Step back and Replay sit
     under every message in the thread, not just the last one, and they were
     both reaching for the newest run: scrolling up and pressing Replay on an
     earlier answer replayed a different question underneath it. */
  bt.__G = G; bt.dataset.qi = qi;
  /* ONE CLOCK FOR THE THREE PULSES.

     The caption, the lit edge of the plate and the three dots all run the
     same 2.7 second wave in the same direction, but a CSS animation starts
     when its element is attached, and these three are attached a frame or so
     apart every time a turn begins. Same speed, different phase, which is
     three waves rather than one. A negative delay starts an animation part
     way through, so handing all three the same offset into the same period,
     measured once here, puts them on the same beat. */
  document.documentElement.style.setProperty(
    "--phase", "-" + (performance.now() % 2700).toFixed(0) + "ms");
  const st = $("stage");
  st.style.height = ""; st.style.opacity = "";
  claim(st, bt);
  /* twice: once now, and once after layout has taken the stage's height */
  showTurn(bt);
  requestAnimationFrame(() => showTurn(bt));
  bt.classList.remove("working");
  who(bt, "");
  answering = bt;
  /* the thread opens before the first step runs, not around it: the engine
     measures the stage to fit its camera, and a stage halfway open measures
     halfway */
  await openTray(st, bt);
  if(my !== token) return;
  const at = await window.playRun(G);
  if(my !== token) return;
  /* The answer is written INSIDE the tray, starting on the caret the fold
     just made, and only then does the glass close over it and hand it to the
     thread. Writing it underneath a shut tray was the sequence ending twice:
     once when the machinery went away and again when the words arrived. */
  await writeReply(bt, G, my, at, qi);
  if(my !== token) return;
  /* The close is the last beat and it gets a stop of its own. The engine
     stops at step boundaries, and by here there are none left: the writing
     is the last step, so without this the doors would shut on the last
     syllable of whatever was being said over it. */
  if(window.stepped && window.stepped()){
    if(window.setPaused) window.setPaused(true);
    pauseUI();
    await pause(16);
  }
  if(my !== token) return;
  await collapse($("stage"), bt);
  if(my !== token) return;
  /* the controls belong under the finished message, the way a chat puts copy
     and retry there, not above an answer that has not been written yet */
  /* THE CONTROLS HAND OVER, THEY DO NOT CUT.

     .spoken sets display:none on everything in the row but the actions, and
     actions() inserts them in the same tick, so the stepper went out and the
     back and replay glyphs came in on one frame, in roughly the same spot
     and at roughly the same size. Reported three times as the pill
     disappearing, reappearing and disappearing: there is one cut in the
     measurement and the eye is reading it as several, which is what a hard
     swap between two similar things looks like.

     So the row is faded first, and the actions are let in after it, each
     over its own few hundred milliseconds. Nothing arrives on the frame
     something else leaves. */
  /* AND THE ROW DOES NOT CHANGE HEIGHT UNDER THE ANSWER.

     The stepper, the caption and the three dots make a row 47px tall; the
     back and replay glyphs that replace them make one 22px tall. So at the
     swap the row lost 25px and everything under it, the contracted sentence
     included, rose by that much. Measured: the answer's top went from 169
     to 140 on the frame the glyphs arrived.

     The row is pinned to the height it had while it was still the stepper's
     row, before anything is taken out of it. The glyphs then sit in a space
     the size of the one they replaced and nothing below moves. */
  {
    const row = bt.querySelector(".wrow");
    if(row) row.style.minHeight = Math.round(row.getBoundingClientRect().height) + "px";
  }
  bt.classList.add("handing");
  await pause(300);
  if(my !== token) return;
  bt.classList.remove("handing");
  bt.classList.add("spoken");       /* the caption has nothing left to report */
  actions(bt);
  inspector(bt.querySelector(".reply"));
  /* and it does NOT scroll to the bottom here. The controls and whatever the
     inspector adds all sit below the answer, so they are already visible
     without moving it, and jumping to the bottom to show them is the same
     distracting slide by another route. Where the answer is at this instant
     is where it stays, and that is checked again over the next second and a
     half rather than assumed. */
  const ans = bt.querySelector(".reply") || bt.querySelector(".answer");
  const y0 = ans ? (ans.__y !== undefined ? ans.__y
                                          : ans.getBoundingClientRect().top) : 0;
  if(qi >= 0) loadBranches(qi);
  if(ans) pin($("thread"), ans, y0);
}

/* Re-run the turn that last answered, optionally stopping on a step. Used by
   Step back under the message and by the transport once the engine has
   finished and handed its cursor to the page: by then there is no sequence
   left to rewind, so the page starts one. */
function rerun(stepTo, turnEl){
  const bt = turnEl || answering;
  const G = (bt && bt.__G) || last;
  if(!bt || !G) return false;
  const my = ++token;
  if(window.stopRun) window.stopRun();
  const qi = bt.dataset.qi === undefined ? -1 : +bt.dataset.qi;
  /* everything the finished state put there comes off again */
  /* .undo among them. It is a sibling of the answer rather than a child of
     it, put there so it can sit under the paragraph without being inside
     the run of words, and it was the one piece of the finished state this
     list did not name: pressing Replay left the way back to a branch
     standing over a sequence that had started again from the beginning and
     had no branch in it. */
  if(window.closeBranchView) closeBranchView();
  /* .bglass is the stage itself now, and the stage is the one thing in here
     that the next run needs. It is put back to being a stage, not removed. */
  unglass();
  bt.querySelectorAll(".reply, .acts, .branches, .undo").forEach(n => n.remove());
  document.querySelectorAll(".floorpad").forEach(n => n.remove());
  bt.classList.remove("spoken", "quiet", "working");
  const w = bt.querySelector(".who");
  if(w){
    const tr = $("tr"), h = $("hud");
    let row = w.querySelector(".wrow");
    if(!row){ row = document.createElement("span"); row.className = "wrow"; w.appendChild(row); }
    /* INTO THE ROW, which is where the turn put it.

       claim() leaves a copy behind with its ids stripped, so a turn that has
       handed the transport on still SHOWS one. Asked for it back into the
       column rather than into the row it was living in, it did the only thing
       it could: left a copy in the row and moved the original one level up.
       Both are inside the same caption and the caption is a column, so
       stepping back out of a finished answer stacked two sets of controls on
       top of each other. Same host, and claim() returns without touching
       anything. */
    if(tr) claim(tr, row);
    if(h){ claim(h, row); h.textContent = ""; }
    /* the pill opens on the first stage rather than on nothing: the run
       begins at Tokenize whatever else is still loading, so there is no
       moment where the stepper is showing a blank where a number goes */
    if(window.setStage) window.setStage(1, "Tokenize");
    else { const hs = $("hs"); if(hs) hs.textContent = ""; }
  }
  if(stepTo && window.setPendingSeek) window.setPendingSeek(stepTo);
  runInto(bt, G, qi, my);
  return true;
}

/* The engine says when the cursor exists. From that moment the page is
   answering, not working out what to answer. */
let answering = null;
window.onCursor = () => { if(answering) answering.classList.add("answering"); };

/* One set of listeners, on the one transport, set once. They drive the
   engine's flags and their own glyphs, and the engine reads the same flags
   back when a run starts, so a replay never begins paused or mid-seek. */
function pauseUI(){
  const b = $("pause");
  if(!b) return;
  const on = !!(window.isPaused && window.isPaused());
  b.dataset.p = on ? "1" : "0";
  b.setAttribute("aria-label", on ? "Play" : "Pause");
  /* and the page is told, because what is paused is not the button, it is
     everything the button was driving: the dots, the caption's wave, the lit
     edge and the shadow under it all rest together or the pause only half
     happened */
  document.documentElement.dataset.paused = on ? "1" : "0";
}
window.pauseUI = pauseUI;
/* Called by the engine every time it crosses a step boundary, including the
   ones it crosses at speed while seeking. A control is dimmed only where
   there is genuinely nowhere to go: the first step has no previous and the
   last has no next. Disabling them during a seek, which is what this did
   first, meant a press often landed on a dead button and did nothing, which
   is exactly the unreliability it was meant to prevent. */
window.transportUI = (at, n) => {
  const p = $("prev"), x = $("next");
  if(p) p.disabled = at <= 1;
  /* Forward is never dead. On the last step it still means something -- play
     it, and the page stops once more before the glass shuts -- and after the
     sequence has finished it means let go of that stop. Dimmed at the last
     step, it refused the one press somebody narrating the writing would
     make. */
  if(x) x.disabled = false;
  /* THE TRAY'S HEIGHT BELONGS TO THE PARAGRAPH, AND ONLY WHILE IT IS THERE.

     Every other step is drawn at the resting height. Only the writing takes
     a height of its own, because only the writing has something in the tray
     whose size nobody knew in advance. That height is an inline style, which
     beats the variable the resting height comes from and survives anything
     that does not explicitly clear it -- and stepping back does not go out
     through the door that clears it. Going forward to the writing and then
     back therefore left step four, and three, and two, each drawn into
     whatever the writing had happened to need.

     So it is let go here instead, at every boundary the engine crosses, the
     fast ones during a seek included: if there is no paragraph in the glass,
     there is nothing justifying a height, and the tray goes back to resting.
     A boundary crossed mid-writing finds the paragraph and leaves it alone. */
  const st = $("stage");
  if(st && st.style.height){
    const ip = document.querySelector(".reply.inglass");
    if(!ip || !ip.isConnected) st.style.height = "";
  }
};
(function(){
  const b = $("pause"), p = $("prev"), x = $("next");
  if(!b) return;
  b.onclick = () => {
    if(window.setPaused) window.setPaused(!(window.isPaused && window.isPaused()));
    pauseUI();
  };
  /* and the stage's name does the same thing. It sits inside the control
     rather than beside it, so a reader who takes it for part of the button
     is right, and a target eight times the width is worth having on a
     phone. The button keeps the label for assistive tech; this is the same
     action reached from the words. */
  const g = $("midg");
  if(g) g.addEventListener("click", e => { if(e.target !== b && !b.contains(e.target)) b.click(); });
  /* Stepping back out of the written answer is the one move the engine
     cannot make on its own: by then its sequence has finished and handed the
     caret to the page, and there is nothing in flight to rewind. So the page
     does it, by asking the question again with the step to stop on already
     set. The answer on screen is cleared, which is the honest thing: it has
     not been written yet at step five. */
  /* FORWARD plays the step that has not run yet and stops at its end, or
     finishes the one in flight if there is one. Both of those used to exist:
     the first only inside a mode armed with a hidden key, the second as the
     button. One meaning now, and the mode is gone. */
  if(x) x.onclick = () => {
    if(window.advance && window.advance()) return;
    if(window.setPaused){ window.setPaused(false); pauseUI(); }
  };
  /* BACK cannot run time in reverse, so it rewinds and replays at speed to
     the step before, and stops there ready to be played. Out of the written
     answer the engine has nothing in flight at all, so the page asks the
     question again with the step to stop on already set. The answer on
     screen is cleared, which is the honest thing: at step five it has not
     been written yet. */
  if(p) p.onclick = () => {
    if(window.seekStep && window.seekStep(-1)) return;
    rerun(Math.max(1, (window.stepAt ? window.stepAt() : 2) - 1));
  };
  pauseUI();
  if(window.transportUI) window.transportUI(0, window.stepCount ? window.stepCount() : 5, false);
})();
/* ---- WHAT A WORD IS DOING IN THERE ----

   The step says that the sentence decides what a word means. Held still, it
   can be asked to prove that about any one word on the glass, because the
   recording already knows: a pool word carries where it stood in a word's
   company before the sentence was read and where it stands after, and one of
   the question's own words carries which other words move it and how far.

   And the question's words can be switched off. The capture measured this
   for every pair -- replace a word with a neutral token, run the sentence
   again, rank every pool against what it was -- so a word switched off here
   is not an effect, it is that measurement put back on the glass. The words
   that were only in the cloud because of it fade out of it; the ones it was
   holding down come up in clay. Nothing moves, because position is the
   embedding's geometry and the ablation did not touch that. What it changed
   is which of these words belong.

   The panel is plain text and numbers. A thing claiming to show you a
   measurement should be legible as one. */
function peek(){
  const st = $("stage");
  if(!st) return;
  let box = null, hint = null, held = "";
  const kill = () => { if(box){ box.remove(); box = null; } };
  const can = () => !!(window.canOrbit && window.canOrbit());

  const line = (a, b2) => '<i>' + a + '</i><u>' + b2 + '</u>';
  const bar = v => '<b style="--v:' + Math.max(.04, v).toFixed(3) + '"></b>';

  function show(w, px, py){
    const info = window.wordInfo && window.wordInfo(w);
    kill();
    if(!info) return;
    box = document.createElement("div");
    box.className = "peek";
    const off = window.ablatedBy && window.ablatedBy();
    let h = '<h6>' + w + '</h6>';
    if(info.focus){
      h += info.focus.length
        /* the same confidence the plates are drawn with: a row the
           measurement does not really support is here and legible and not
           asking to be believed */
        ? '<p>' + info.focus.map(f =>
            '<span style="opacity:' + (0.34 + 0.66 * Math.pow(f.c === undefined ? 1 : f.c, 1.2)).toFixed(2) + '">'
            + line('\u201c' + f.from + '\u201d puts \u201c' + f.via + '\u201d here',
                   bar(f.str)) + '</span>').join('') + '</p>'
        : '<p class="none">Nothing else in the sentence moves this one much.</p>';
      const on = off && off.toLowerCase() === w.toLowerCase();
      h += '<button class="kill' + (on ? ' on" ' : '" ') + 'data-w="' + w + '">'
         + (on ? 'put it back' : 'take it out of the sentence') + '</button>';
    }else{
      h += '<p>' + info.pools.slice(0, 4).map(q =>
        line('in \u201c' + q.focus + '\u201d\u2019s company',
             '<u class="n">' + q.before + '</u>\u2009\u2192\u2009'
             + '<u class="n' + (q.after < q.before ? ' up' : '') + '">'
             + q.after + '</u> of ' + q.n)).join('') + '</p>'
        + '<p class="note">where it stood on the word alone, and where it '
        + 'stands once the sentence has been read</p>';
    }
    box.innerHTML = h;
    st.appendChild(box);
    const b2 = box.getBoundingClientRect(), sb = st.getBoundingClientRect();
    box.style.left = Math.round(Math.min(Math.max(8, px - b2.width / 2),
                                         sb.width - b2.width - 8)) + "px";
    box.style.top  = Math.round(py + 16 + b2.height > sb.height
                                ? py - b2.height - 14 : py + 16) + "px";
    const k = box.querySelector(".kill");
    if(k) k.onclick = ev => {
      ev.stopPropagation();
      const now = (window.ablatedBy && window.ablatedBy());
      const same = now && now.toLowerCase() === w.toLowerCase();
      if(window.ablate) window.ablate(same ? null : w);
      show(w, px, py);
    };
  }

  st.addEventListener("click", e => {
    if(!can()) return;
    const sb = st.getBoundingClientRect();
    const px = e.clientX - sb.left, py = e.clientY - sb.top;
    const hit = window.pickWord && window.pickWord(px, py);
    if(!hit){ held = ""; kill(); return; }
    held = hit.w;
    show(hit.w, px, py);
  });

  /* the hint, and the tidying up: nothing survives the run moving on */
  const tick = () => {
    const ok = can();
    if(!ok){
      if(held || box){ held = ""; kill(); }
      if(window.ablatedBy && window.ablatedBy() && window.ablate) window.ablate(null);
    }
    if(!hint){
      hint = document.createElement("div");
      hint.className = "turnhint";
      hint.textContent = "drag to turn \u00b7 tap a word";
      st.appendChild(hint);
    }
    hint.classList.toggle("on", ok && !box);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ---- THE VOLUME, TURNED BY HAND ----

   Held at the attention step, the stage takes a drag and gives the camera to
   whoever is dragging it. Only there, and only held: during the sequence the
   camera is making a point, and taking it away mid-sentence would be
   wrestling the thing for control of the thing. Held, it has finished making
   the point and the next question anybody has is the one a picture of a
   three dimensional object always raises, which is what it looks like from
   round the side. Two words that sat on top of each other turn out to have
   been nowhere near each other, which is the lesson of the step restated by
   the person rather than at them.

   A pointer event, so a finger does it too. */
(function(){
  const st = $("stage");
  if(!st) return;
  let drag = null;
  const can = () => !!(window.canOrbit && window.canOrbit());
  st.addEventListener("pointerdown", e => {
    if(!can()) return;
    /* not on the panel. Capturing the pointer to the stage sends the click
       that follows to the stage as well, whatever it went down on, so a
       press on the panel's own button was being delivered somewhere else
       entirely and the button did nothing. */
    if(e.target.closest && e.target.closest(".peek")) return;
    drag = { x:e.clientX, y:e.clientY, id:e.pointerId, moved:0 };
    st.setPointerCapture(e.pointerId);
    st.classList.add("turning");
  });
  st.addEventListener("pointermove", e => {
    if(!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    if(window.orbit) window.orbit(dx, dy);
  });
  const up = e => {
    if(!drag || (e.pointerId !== undefined && e.pointerId !== drag.id)) return;
    try{ st.releasePointerCapture(drag.id); }catch{}
    drag = null;
    st.classList.remove("turning");
  };
  st.addEventListener("pointerup", up);
  st.addEventListener("pointercancel", up);
  /* the stage says it can be turned, but only while it can be */
  const watch = () => { st.classList.toggle("grabbable", can()); requestAnimationFrame(watch); };
  requestAnimationFrame(watch);
  peek();
})();

/* SPACE IS THE PRESENTER KEY: one beat, then stop.

   It used to hold and let go, which is what a player does, and which is
   wrong for the one thing this gets used for. Narrating it means talking
   over a step, pressing once, and talking over the next: the press has to
   mean "go on" and it has to land you at a stop, every time, without
   anybody judging when to press again to catch the boundary. Hold-and-let-go
   cannot do that -- let go and it runs to the end -- so the stepping was on
   the arrow key and the key under everybody's thumb did the other thing.

   So space is forward. From a boundary it plays the next step and stops at
   its end. Mid-step it finishes what is in flight and stops there, which is
   the same stop a beat earlier. Pressed while it is running away with
   itself it therefore also stops it, on a boundary rather than wherever the
   thumb landed, so nothing is lost by it no longer meaning pause. The
   button still holds and lets go for anybody who wants to watch it run. */
addEventListener("keydown", e => {
  if(e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const b = $("pause");
  if(!b || !b.offsetParent) return;
  if(e.code === "Space"){ e.preventDefault(); $("next").onclick(); return; }
  if(e.code === "ArrowLeft" && !$("prev").disabled){ e.preventDefault(); $("prev").onclick(); }
  if(e.code === "ArrowRight"){ e.preventDefault(); $("next").onclick(); }
});

/* The sequence folded the whole network into a blinking cursor. The cursor
   is what writes, so the stage closes rather than sitting there as a spent
   frame, and the reply picks up in the thread. */
/* The tray runs the full width of the page while its height still comes from
   the reading column, so a wide window opens a wide slot rather than a square
   one. Both are measured rather than guessed: the thread's own client width
   excludes its scrollbar, which a 100vw rule does not. */
function bleed(){
  const t = $("thread"), inner = t && t.querySelector(".inner");
  if(!t || !inner) return;
  const tall = innerWidth < 700;
  const r = document.documentElement.style;
  r.setProperty("--bleed", t.clientWidth + "px");
  /* THE RESTING HEIGHT IS CAPPED BY THE WINDOW, not only set by the column.

     A phone has height, so the tray takes a tall slot on one; that rule
     read the width and nothing else, which is fine until the window is both
     narrow and short, where one and a third times the column is taller than
     the whole thread. Then the sequence opens already overflowing and the
     question is gone before a word is written. */
  const st = $("stage");
  r.setProperty("--trayh", Math.round(Math.min(
    /* .60 to .50: measured on five questions, the words of every step sat
       between 18% and 82% of the glass, so a fifth of the pane above the
       field and a fifth below were empty and the doors were travelling that
       far for nothing. The tray was sized when the volume was framed inside
       it rather than cropped by it. */
    inner.clientWidth * (tall ? 1.3 : .50), glassRoom(null))) + "px");
  /* and a height taken DURING a run is an inline style, which outlives the
     variable: resized mid-sequence, the old height would simply stay */
  if(st && st.style.height && parseFloat(st.style.height) > glassRoom(st))
    st.style.height = "";
  /* THE READING COLUMN, MEASURED ONCE AND SHARED.

     There were two rules for it and they did not agree. The engine aimed the
     cursor at a column of min(760, viewport); the page laid the paragraph out
     at min(760, trayWidth - 80); the thread actually gives a reply the inner
     column's own width. On a desktop all three come to 760 and nothing shows.
     On a phone they come to 400, 320 and 372, and both faults the narrow
     screen has follow from that: the fold aims the cursor eighty pixels left
     of where the first word lands, which is off the side of the column, and
     the paragraph is written fifty-two pixels narrower than it will be once
     the doors shut, so the finished answer re-wraps onto different lines at
     the exact moment the glass is meant to be showing it unchanged.

     The thread's own column is the only one of the three that is a fact. It
     is measured here and read by both. */
  COLW = inner.clientWidth;
}
let COLW = 0;
window.replyColW = () => COLW || Math.min(760, innerWidth);
addEventListener("resize", bleed);
bleed();

/* The tray opening. The stage is already at its full height with both doors
   shut, which from the outside is a piece of empty chat surface. All that
   happens here is that the two halves retract. */
/* THE DOORS DO NOT OPEN ON AN EMPTY ROOM.

   They used to go first. The tray appeared, the two halves slid apart on
   nothing, and a second later the question's words flew down into the gap
   and the volume drew itself in behind them. Which gets the whole idea
   backwards: the doors are supposed to be what is between you and the
   mechanism, so parting them has to UNCOVER something. Parting them over an
   empty pane makes them a transition rather than a lid, and by the time
   there is anything to see the gesture that was meant to introduce it is
   over.

   So the question lands first. The tray is there and shut, its doors are
   the black the words fall into, and the words come down the page and settle
   on it. Only then do the doors part -- from the line the words are sitting
   on, not from an estimate made before they existed -- and what is behind
   them is the space those same words turn out to live in.

   Keeping the words visible while the lid is still shut is the whole trick,
   and it is done by letting the canvas ride ABOVE the doors until they are
   out of the way. The canvas is clear except where there is ink, so with
   nothing drawn on it but the question, what you see is the question on
   black. The handover back is after the doors have finished travelling, so
   nothing is ever covered on its way past. */
function openTray(stage, turnEl){
  return new Promise(r => {
    stage.classList.remove("open", "seamed");
    stage.style.height = ""; stage.style.opacity = "1";
    stage.classList.add("lead");             /* words over the lid */
    void stage.offsetHeight;                 /* let the shut state stick */
    requestAnimationFrame(() => {
      showTurn(turnEl);
      stage.classList.remove("rev");
      r();                                   /* the engine starts; doors wait */
    });
  });
}

/* Called by the engine once the question has landed, with the fraction of
   the tray's height the words came to rest at. */
/* WHERE THE SEAM IS HAS TO BE SETTLED BEFORE ANYTHING MOVES.

   Setting it on the frame the doors are released was the whole of the "they
   just appear open" bug. The seam's position is the doors' HEIGHTS, and a
   height is not transitioned -- only the slide is. So the lid sat with its
   join thirty-three pixels down, which on a four-hundred-pixel pane is near
   enough the top edge to read as no join at all; then on one frame the join
   teleported to the middle AND the panels started travelling. There was
   never a moment of a visibly shut lid, and the jump and the slide happened
   together, so the eye got the end state and no movement.

   It is aimed first now, before the question has even started falling, at
   the line the words are going to land on -- which is known, because that
   is where they are being sent. So the tray is a shut lid with a seam
   across the middle of it for the whole of the fall, the words settle onto
   that seam, and then the panels part along a line that was already there. */
window.aimSeam = (frac, spread) => {
  document.documentElement.style.setProperty(
    "--split", (cl(frac, .06, .94) * 100).toFixed(2) + "%");
  /* and the half-height of the gap, in pixels of this pane, from however
     far the furthest word lands from the seam. A glyph's worth on top of
     it, and a floor so a one-line question keeps the band it had. */
  const st = $("stage");
  const h = st ? st.clientHeight : 0;
  const half = Math.max(26, (spread || 0) * h + 18);
  document.documentElement.style.setProperty("--leadh", half.toFixed(1) + "px");
};

/* struck once, from the left, once there is a sentence for it to sit under */
window.drawSeam = () => {
  const stage = $("stage");
  if(!stage) return Promise.resolve();
  return new Promise(r => {
    requestAnimationFrame(() => {
      stage.classList.add("seamed");
      /* .54s to draw, then long enough for the pulse to make one pass along
         it, so it is established as a thing with a light running down it
         before it is also a thing that opens */
      setTimeout(r, 1180);
    });
  });
};

window.partDoors = () => {
  const stage = $("stage");
  if(!stage || stage.classList.contains("open")) return Promise.resolve();
  return new Promise(r => {
    requestAnimationFrame(() => {
      /* the sheen is a one-shot that rides the doors, so it is armed for
         exactly as long as they are moving and then disarmed */
      stage.classList.add("open", "sweep");
      setTimeout(() => stage.classList.remove("sweep"), 1200);
      setTimeout(() => stage.classList.remove("lead"), 820);
      setTimeout(r, 700);
    });
  });
};
/* Closing. The doors slide shut over the finished answer, and only once
   they have met does anything else happen: the answer steps out of the tray
   into the thread and the tray gives its height back, both in one frame,
   with the thread's scroll corrected by however far the answer would
   otherwise have jumped.

   It used to animate the height down over half a second while the answer
   was already moving, which dragged the whole page up the screen and left
   the eye chasing the layout instead of reading the sentence. Nothing moves
   here now except the doors. */
function collapse(stage, bot){
  return new Promise(r => {
    /* THE SEAM GOES WHERE THE ANSWER ACTUALLY IS.

       It had been set from the line the engine aims its caret at, which is
       the same line give or take the half line a cursor sits above a
       paragraph's top edge, the nudge that lines the two cursors up, and the
       paragraph's own lift. Give or take sixty pixels, as it turned out,
       which is the difference between a panel closing over a sentence and a
       panel closing under it.

       Measured here instead, with the answer finished and sitting in the
       glass, there is nothing left to be out by: the doors are open, so
       moving where they meet costs nothing until they move. */
    {
      const q = stage.querySelector(".reply");
      if(q){
        const rb = q.getBoundingClientRect(), sb = stage.getBoundingClientRect();
        /* the line height it is SETTLING to, not the one it has. The band
           opens wide while the alternatives are hanging under each word and
           eases shut over half a second once the answer is done, which is
           exactly the half second the doors are closing in: measured live,
           the seam aimed at a line that had already moved. */
        /* THE MIDDLE OF THE WHOLE SENTENCE, WHERE IT IS GOING TO BE.

           Two errors, and they pushed the same way. Half a line height
           below the top of the paragraph is the middle of its FIRST LINE,
           which for a two-line answer is a line above the middle of the
           answer. And rb.top is where the paragraph is at this instant,
           which is mid-glide: fitGlass has just given it its final seat and
           it is on a half-second transition towards it, so the measurement
           is taken from a position it is in the act of leaving.

           Both are already known exactly. The seat it is travelling to is
           the inline top fitGlass wrote, the lift is the constant transform
           every answer in the glass carries, and the height is settled by
           now because the contraction finishes before this runs. So the
           seam is put at the middle of where the sentence will be standing
           when the panels arrive, rather than at the top of where it was
           standing when they set off. */
        /* MEASURED OFF THE WORDS.

           offsetHeight is the paragraph's box, and the box still holds the
           band the field was hanging in: 334px of it for a sentence whose
           words span a middle at 171. Half of that put the join at 202,
           thirty pixels under the answer, which is the "closing in the
           middle of the glass" -- it was closing in the middle of the BOX,
           and the box is mostly empty by then. The word spans are stable
           through the glide; the box is not. */
        /* WHERE THE SENTENCE IS GOING, MEASURED ON A COPY OF IT.

           The panels are released 150ms from here and the paragraph takes
           about 440 to fold, on purpose: they trail the text down rather
           than queue behind it. But a door's height is not transitioned, so
           the seam is fixed at release and has to be aimed at where the
           words END UP, and reading them now gives where they are.

           It cannot be computed either. Folding collapses the room under
           every line, the words refit, and the line count itself changes --
           measured, a three-line answer at 79px line-height comes back as
           two lines at 26.7. Any arithmetic over the current layout is
           arithmetic over a layout that is about to stop existing.

           So the folded state is measured instead of predicted: a hidden
           copy of the paragraph, with the field gone and the padding the
           tokens were spread by taken off, laid out at the same width. That
           is the sentence as it will stand. The copy is read in the same
           frame it is made and thrown away, so nothing of it is ever on
           screen. */
        const fs = parseFloat(getComputedStyle(q).fontSize) || 15;
        const seat = parseFloat(q.style.top) || (rb.top - sb.top);
        let mid = null;
        try{
          const g = q.cloneNode(true);
          g.classList.add("done", "sealed");
          g.style.position = "absolute";
          g.style.visibility = "hidden";
          g.style.pointerEvents = "none";
          g.style.left = "0px"; g.style.top = "0px";
          g.style.width = q.offsetWidth + "px";
          g.style.transition = "none";
          g.querySelectorAll(".tok").forEach(t => {
            t.style.setProperty("--pad", "0px");
            t.style.padding = "0";
          });
          g.querySelectorAll("canvas, .caret, .fan").forEach(n => n.remove());
          q.parentNode.appendChild(g);
          const gb = g.getBoundingClientRect();
          let gt = 1e9, gbo = -1e9;
          g.querySelectorAll(".tok .word").forEach(e => {
            const r = e.getBoundingClientRect();
            if(r.height < 1) return;
            gt = Math.min(gt, r.top); gbo = Math.max(gbo, r.bottom);
          });
          if(gt < 1e8) mid = seat + ((gt + gbo) / 2 - gb.top);
          g.remove();
        }catch(_){}
        const d = mid === null ? seat - fs * .74 + q.offsetHeight * .5 : mid;
        document.documentElement.style.setProperty(
          "--split", Math.round(Math.min(sb.height - 40, Math.max(14, d))) + "px");
      }
    }
    /* AND THE ANSWER COMES TO THE SURFACE BEFORE THEY MOVE.

       It is written behind the glass, which is right while it is being
       written: that is the machine working and the frost is what says so.
       But it was still behind the glass while the doors shut, so the panels
       closed OVER the sentence, the glass went dark, and the sentence
       reappeared a moment later in the thread. Three beats where there
       should be one, and the last of them a pop.

       Lifting it above the doors for the close is the whole of it. The
       panels then shut behind the text rather than across it, the text
       never leaves the screen, and because it does not move either, the
       close reads as what it is meant to be: a panel sliding shut over the
       place the answer already occupies. The stage stops clipping at the
       same moment, since an answer longer than the glass is taller than the
       glass and the part below the fold would have been cut off exactly
       when it stopped being allowed to hide. */
    stage.style.overflow = "visible";
    const surf = stage.querySelector(".reply");
    if(surf) surf.style.zIndex = "6";
    /* AND THE FIELD IS GONE, NOT GOING.

       .done fades the alternates over .72s and the doors take about the
       same, so the two overlap: the coloured percentages were still drifting
       up on their own transition while the panels were meeting over them,
       and they outlived the close. A fade that has to finish before the
       doors arrive is a fade that has to be timed against them forever.
       This one does not fade. By the time the panels move there is nothing
       under them but the sentence. */
    if(surf) surf.classList.add("sealed");
    /* THE LIGHT GOES ACROSS FIRST, AND THE DOORS FOLLOW IT SHUT.

       Both were starting on the same frame, and since the doors take six
       hundred milliseconds and the sheen takes a thousand, the panels met
       while the highlight was still two thirds of the way across. What you
       saw was the tray close and then a reflection arrive on a surface that
       was no longer there, which is backwards: the sheen is the light
       moving, and the light has to reach the pane before the pane answers
       to it.

       The sheen is armed first and the doors are released once it is most
       of the way over, so the highlight sweeps the glass, the panels come
       after it, and they land a little behind it. Cause, then effect, in
       that order and close enough together to read as one move. */
    stage.classList.add("sweep", "rev");
    /* THE PANELS TRAIL THE TEXT RATHER THAN QUEUE BEHIND IT.

       This waited six hundred and twenty milliseconds, which is long enough
       for the paragraph to have finished contracting and the glass to have
       finished resizing first. Three moves in a row each waiting on the
       last: words shrink, then pane shrinks, then panels shut. Blocky, and
       it makes the close read as tidying up rather than as one gesture.

       A hundred and fifty. The paragraph takes about four hundred and forty
       to reach its final size, so the panels set off while it is still
       moving, a fraction behind it, and are still travelling when it
       arrives. That is the order that reads as the doors following the text
       down and closing over where it has come to rest. */
    setTimeout(() => stage.classList.remove("open"), 150);
    setTimeout(() => stage.classList.remove("sweep", "rev"), 1150);
    setTimeout(() => {
      const p = stage.querySelector(".reply"), th = $("thread");
      const before = p ? p.getBoundingClientRect().top : 0;
      if(p && bot){
        /* THE ANSWER DOES NOT MOVE.

           It was written a little way down the glass and then dropped into
           the thread directly under the status line, which is higher up, so
           the moment the tray went the sentence jumped seventy pixels and
           ended up above the seam that had just shut over it. Scroll was
           supposed to absorb that, and does when the thread is long enough
           to have scroll to spend; on the first answer of a session there is
           none, so the whole of it was a jump.

           Keeping the gap it was written at, as a margin, holds it exactly
           where it was whether or not anything can scroll. The thread below
           closes up around it instead. */
        const gap = Math.max(0, Math.round(
          p.getBoundingClientRect().top - stage.getBoundingClientRect().top));
        p.classList.remove("inglass");
        p.style.left = p.style.top = p.style.width = p.style.zIndex = "";
        /* AND THE MARGIN IS SET, NOT ANIMATED.

           The finished paragraph carries a transition on line-height and
           margin-top, which is there so the band can open once when the
           writing stops. Handing the answer to the thread sets its margin
           too, and that inherited the transition: the margin that is
           supposed to hold the sentence exactly where the glass left it
           instead slid it there over half a second. Worse, the checks that
           put the answer back were running during the slide and pinning it
           against a value still in motion, so each correction was undone by
           the next frame of the animation. That is the jerk: not one move,
           but a tug of war between a transition and a correction.

           Turned off for the one assignment, forced to take, and handed
           back. The band keeps its transition for the next time it opens. */
        const tr0 = p.style.transition;
        p.style.transition = "none";
        p.style.marginTop = gap + "px";
        bot.appendChild(p);
        void p.offsetHeight;
        p.style.transition = tr0;
        p.__gap = gap; p.__tr0 = tr0;
        /* the one position that matters, kept on the element: where the
           sentence was standing at the instant the doors met over it.
           Everything after this is supposed to leave it there, and the
           watcher that checks needs something to check against that was not
           itself measured after something had already moved it. */
        p.__y = before;
      }
      stage.style.transition = "none"; stage.style.overflow = "";
      stage.style.height = "0px"; stage.style.opacity = "0";
      void stage.offsetHeight;
      stage.remove(); $("park").appendChild(stage);
      stage.style.transition = ""; stage.style.height = ""; stage.style.opacity = "";
      /* NOTHING MOVES. NOT A LITTLE, NOT SMOOTHLY, NOT AT ALL.

         Four hundred and fifty pixels of glass has just stopped existing,
         and almost all of it was below the answer, so the thread is that
         much shorter than it was. The answer's own place in the document is
         barely changed. What changes is how far the thread CAN scroll, and
         the browser clamps the scroll position to the new limit the instant
         the height goes.

         That clamp is the bump. On the first answer of a session there is no
         scroll to lose and nothing happens, which is why this looked solved.
         On the second there was two hundred and seventy pixels of it, the
         clamp handed all of it back at once, and the correction below could
         not give it away again because scrollTop was already nought. What
         was left over got glided, and a quarter of a second of the finished
         answer sliding a third of the way down the screen is precisely the
         thing a panel closing over it was supposed to rule out.

         So the thread is given somewhere to keep the scroll instead. A pad
         at the end of the log, exactly as tall as the scroll that would
         otherwise be clamped away, means the position we want is still a
         position the thread can hold, and the answer stays on the pixel it
         was written on. The pad is the empty space under the last message
         that every chat thread has anyway, and it is recomputed, not
         accumulated, so it never grows. */
      /* AND THEN CHECKED, BECAUSE THE GAP IS NOT THE GAP.

         The margin is measured from the glass's top edge and applied from
         the status line's bottom edge, and those are not the same place: the
         status line carries four pixels of bottom margin, and adjacent
         sibling margins collapse to the larger of the two rather than adding
         up. So the answer landed four pixels high, every time, and four
         pixels at the moment the doors meet is exactly enough to read as a
         twitch.

         Rather than subtract the four, which would be right until some other
         margin changes, the answer is put where it was asked to go and then
         asked where it ended up. It has to be asked AFTER the glass has
         given its height back, or the reply is still sitting below four
         hundred pixels of stage and the answer comes back nonsense. One
         reflow, before this frame is painted, so the correction is never
         seen. */
      if(p && th){
        /* The scroll first, because the glass giving its height back has just
           had the thread's scroll clamped and everything on screen is that
           much lower than it belongs; measuring the answer before this is
           measuring it somewhere it is not about to be. */
        hold(th, Math.round(th.scrollTop + p.getBoundingClientRect().top - before));
        /* then the margin, and only then, for the four pixels the scroll
           cannot account for */
        if(p.__gap !== undefined){
          const land = p.getBoundingClientRect().top;
          if(Math.abs(land - before) > .5){
            p.style.transition = "none";
            p.style.marginTop = Math.max(0, p.__gap + (before - land)) + "px";
            void p.offsetHeight;
            p.style.transition = p.__tr0 || "";
            /* which moved everything under it, so the scroll is set again */
            hold(th, Math.round(th.scrollTop + p.getBoundingClientRect().top - before));
          }
        }
      }
      r();
      /* the doors now leave six hundred milliseconds after the sheen does,
         so the answer steps out of the tray that much later: it waits for
         the panels to actually meet over it, not for the clock they used to
         keep */
    }, 1300);
  });
}

const FAN_N = 6;        /* candidates shown per word */
/* The field opens to the RIGHT of the word, where a line of text has room,
   and settles underneath only once the word has been taken. Opening
   downwards meant the band had to be as deep as the field was tall, and the
   collapse into finished prose was a long way to fall. */
/* A fan, not a list. Stepping each candidate the same distance right and the
   same distance down drew six parallel lines at one angle, which is an angled
   list wearing a fan's clothes. They now sit on an arc that opens above and
   below the word, at reaches that differ per candidate, so the lines leave at
   real angles and real lengths. */
/* Direction and distance are two channels, and both were carrying rank, so
   the fan came out a ladder: shortest at the top, longest at the bottom,
   every word the same shape. They now carry different things.

   DISTANCE still carries probability, as surprisal, so a word the model was
   almost certain of sits right against the line and a long shot is flung out.
   Rank is mixed in at 45% only to keep neighbours from landing on top of each
   other when five candidates share nearly the same tiny probability.

   DIRECTION carries what KIND of word it is, which is real and has nothing to
   do with how likely it was. Punctuation leaves upward, word-pieces next,
   then ordinary words, then capitals downward. So the alternatives sort
   themselves by what they would have DONE to the sentence, and the same kind
   of word always leaves the same way, across the whole reply.

   SPREAD carries certainty: the arc is narrow where the model knew what came
   next and swings wide open where it did not. That is the reading available at
   a glance, before any single word is looked at. */
/* HOW FAR THE OPEN FIELD HANGS IS WHAT A LINE COSTS.
   The band between one line of the answer and the next has to clear the
   field while it is open, so these four numbers set the line height of the
   whole paragraph being written: at a hundred and twenty-two pixels of reach
   across a hundred and sixteen degrees, the lowest candidate landed a
   hundred pixels under its word and the band had to be eighty-eight. Pulled
   in, the same six candidates are still legible and still fan, and the band
   comes down to sixty-two. On a phone that is four hundred pixels off a
   seventeen-line answer. */
const FAN_SPAN0 = 62, FAN_SPAN1 = 94;   /* degrees of arc: certain, uncertain */
const FAN_MINY = 11;                    /* px, two rows may never sit closer */
const FAN_TILT  = -6;                   /* the arc's centre line, just below level */
const FAN_R0 = 42, FAN_R1 = 104;        /* and how far out each reaches */
/* cl() is the engine's clamp, declared above in the built page */
/* 0 up through 3 down. A candidate that is punctuation would have closed the
   clause; one or two characters is the model starting to spell a different
   word; a capital would have begun something new. */
const stem = (a, b) => {
  let n = 0;
  while(n < a.length && n < b.length && a[n].toLowerCase() === b[n].toLowerCase()) n++;
  return n;
};
const kindOf = w => /^[^0-9A-Za-z]/.test(w) ? 0
                  : w.length <= 2          ? 1
                  : /^[A-Z]/.test(w)       ? 3
                  :                          2;
/* a stable wobble per word, so the arc is never mechanically even and the
   same word always sits the same way */
const wobble = w => {
  let h = 2166136261;
  for(let i = 0; i < w.length; i++){ h ^= w.charCodeAt(i); h = Math.imul(h, 16777619); }
  return ((h >>> 0) % 1000) / 1000 - .5;
};
/* 10 to 15. At ten the three traces under a word were a block of type with
   the rails threaded between them having nowhere to be, and the corner out
   to each one had about four pixels of vertical room to turn in. Fifteen is
   what the branch view uses for the same stack, and it is the spacing that
   makes a list of three read as three things. */
/* A LANE UNDER THE WORD FOR ITS OWN SHARE.

   The chosen word's percentage used to sit to the LEFT of the word, which
   is where the junction now is, so the two printed on top of each other.
   It belongs under its word, left-aligned with it, and that needs a lane
   of its own between the baseline and the first alternate -- 5px put it
   through the descenders. 16 clears them and leaves the alternates on the
   same rows in both drawings, which is the one thing that must not move. */
const REST_GAP = 16, REST_ROW = 15;   /* these two match --gap and --row */
/* FROM THE BASELINE, IN BOTH, AND CLEAR OF THE DESCENDERS.

   The tree measured this off the word's baseline and the writing measured
   it off the rail, which sits about four pixels higher, so the two drawings
   put the same number in two places. And eleven was not enough either way:
   at 15px type the descenders reach about three pixels under the baseline
   and a 9.5px figure stands about seven tall, so its top was landing on
   them. Sixteen off the baseline puts five clear pixels between the tail of
   a 'g' and the top of the figure, and still leaves the first alternate
   room below it. */
const PCT_DY = 16;                    /* baseline to the share under it */
/* the run-in before the first word: the sentence starts on a line, and a
   dash too short to read as one is what it had */
const STEM = 30;
/* ONE TONE SCALE FOR BOTH DRAWINGS, AND IT IS NOT THE WIDTH SCALE.

   Tone and width were the same number through the same function, so the
   whole low end of the range collapsed: .17 + p*.9 puts 0.1% at .176 and
   1% at .179, three thousandths of alpha apart, which is no difference at
   all. Every faint branch came out the same mid grey as every other faint
   branch, and since the widths down there are all at the floor too, nothing
   separated a one-in-a-thousand word from a one-in-twenty.

   Probability spans four orders of magnitude here and the eye does not read
   it linearly, so the tone is taken off the log and then curved: 0.1% lands
   near the page's own colour, 5% is halfway up, and a word the model
   actually weighed is bright. Width keeps its own linear scale, because a
   line's weight is read against its neighbours and a log width would make
   every branch look the same thickness. Two readings of one number, which
   is the point: the thin dark ones recede and the stack still tapers. */
const TONE = pr => {
  const u = cl((Math.log10(Math.max(pr, 1e-4)) + 4) / 4);
  return .04 + .52 * Math.pow(u, 1.6);
};

/* HOW MANY REJECTED WORDS STAY UNDER EACH WORD. Four was a row more trace
   than the eye reads and a row more height than the phone has. Three still
   says the word was chosen out of a field rather than typed, and the fourth
   is in the field anyway when you go back and open it. */
const KEEP_N = 3;
const MAX_CH = 13;      /* a long one is clipped so it cannot shove the line apart */
/* Not a setTimeout. The reply is written by a chain of these, and a pause
   that stopped the canvas but let the words carry on writing themselves
   would be a pause of half the page. This one spends real time only while
   the sequence is running, so one button holds everything. */
const pause = ms => new Promise(r => {
  let left = ms, last = performance.now();
  (function tick(t){
    const dt = t - last; last = t;
    if(!(window.isPaused && window.isPaused())) left -= dt;
    left <= 0 ? r() : requestAnimationFrame(tick);
  })(last);
});
/* HOW MUCH ROOM ONE WORD'S STACK NEEDS, MEASURED.

   Counted in characters before: the word's length against each kept row's
   length plus its share at .88 of a character each. Characters are the
   wrong unit for this. The word is 15px sans, the row under it is 12.5px
   sans and its share is 9.5px mono, so one "character" means three
   different widths in one sum, and the sum came out short -- which is why
   the shares were printing over the next word's branches.

   Measured instead, in pixels, with the fonts the three things are actually
   set in, by one function both drawings call. The animation pads its tokens
   with it and the tree spaces its columns with it, so they cannot drift
   apart again. */
let SLOTM = null;
function slotPx(word, rows, clipf){
  if(!SLOTM) SLOTM = document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(document.body);
  const sans = cs.fontFamily;
  const mono = getComputedStyle(document.documentElement)
                 .getPropertyValue("--mono") || "monospace";
  const fs = parseFloat(cs.fontSize) || 15;
  SLOTM.font = fs + "px " + sans;
  const ww = SLOTM.measureText(word || "").width;
  let need = 0;
  (rows || []).forEach(r => {
    const w = (r.w || "").trim() || "\u00b7";
    SLOTM.font = "12.5px " + sans;
    const a = SLOTM.measureText(clipf ? clipf(w) : w).width;
    SLOTM.font = "9.5px " + mono;
    const b = SLOTM.measureText(share(r.p)).width;
    need = Math.max(need, TREE.alt + a + 7 + b);
  });
  /* AND THE WORD IS IN THE MIDDLE OF ITS SLOT.

     need is measured from the word's LEFT edge: the indent, the alternate,
     the gap, the share. The slot was then made that wide and the word
     centred in it, which pushes the word, and the whole stack hanging off
     it, half the padding to the right -- so the stack ran past the end of
     its own slot by that much and printed over the next word's branches.
     Measured on "start": need 116, word 35, slot 125, and the stack
     finishing 36px beyond it.

     The padding is symmetric because the token is, so the slot has to be
     wide enough that half of what is left over still clears the stack:
     slot - (slot - word)/2 >= need, which is slot >= 2*need - word. Then
     the word sits in the middle and the stack still ends inside. */
  return { word: ww, slot: Math.max(ww, 2 * need - ww + 9) };
}

const share = p => p >= .995 ? (Math.floor(p * 1000) / 10).toFixed(1) + "%"
               : p >= .1   ? (p * 100).toFixed(0) + "%"
               : p >= .001 ? (p * 100).toFixed(1) + "%"
               : p >= .00005 ? (p * 100).toFixed(2) + "%" : "<0.01%";
const bitsOf = p => Math.log2(1 / Math.max(p, 1e-9));
const el = (t, c) => { const e = document.createElement(t); if(c) e.className = c; return e; };

/* One word: the field it was chosen from, and the word rising out of it. */
function buildTok(step){
  const tok = el("span", "tok");
  const word = el("span", "word");
  word.textContent = step.tok;
  /* THE COLOUR COMES WITH THE WORD.

     The haystack hands over a map from a word to where it sits in the
     attention head's space, and every word the model offered here has a
     place in it. So the field is drawn across the spectrum of that space:
     the candidates are not six shades of one thought, they are different
     regions, and now they look like it. The word taken arrives in the
     sentence wearing the colour of where it came from and cools to the
     page's ink over the next couple of seconds, so a finished line is
     ordinary type and a line being written still shows its origins. */
  const hue = window.hueOf ? window.hueOf(step.tok, .66) : null;
  if(hue){
    word.style.color = hue;
    /* It holds the colour for about as long as its share is in the air, and
       only then cools. Four hundred milliseconds was the word going white
       while the number saying why it was chosen was still rising off it,
       which split one event into two. They belong together: the word
       arrives in the colour of where it came from, the figure rises away in
       the same colour, and the word goes to ink behind it. */
    setTimeout(() => { word.style.color = ""; }, 1150);
  }
  tok.appendChild(word);

  /* Rank order, by share, every time. The recording puts the word that was
     taken first and the rest behind it, and the decoding was not greedy, so
     in about one step in six the word taken is NOT the likeliest one and the
     list was opening with a 0.8% word above an 8.8% one. Which row was taken
     is a question of identity, not of position: the list is sorted and the
     highlight moves down it. */
  const ranked = step.cands.slice().sort((a, b) => b.p - a.p);
  const field = ranked.slice(0, FAN_N);
  let wi = field.findIndex(c => c.w === step.tok);
  if(wi < 0){
    /* Taken from further down than the field reaches. Rather than quietly
       dropping a row to make space, it is added below the others, so a word
       the model reached a long way for is visibly a long way down. */
    const taken = ranked.find(c => c.w === step.tok);
    if(taken){ field.push(taken); wi = field.length - 1; }
    else wi = 0;
  }
  const far = wi >= FAN_N;
  const clip = w => w.length > MAX_CH ? w.slice(0, MAX_CH - 1) + "\u2026" : w;
  /* the line spaces itself so every field has somewhere to sit, plus a little
     over, because words butted together read as one word */
  /* THE SLOT IS SIZED FOR WHAT RESTS IN IT, not for what passes through it.

     A row at rest is the word AND its share, set in two different sizes, and
     only the word was being counted -- so "add 0.38%" was measured as three
     characters, every column was a third too narrow, and the traces of
     neighbouring words sat on top of each other in a band of type nobody
     could read as anything. The share is 9.5px mono against 12.5px text, so
     it is worth about .88 of a character each, plus the gap between them.

     Measured over the rows that STAY -- the top few that are not the word
     taken -- because they are what has to fit side by side. The ones that
     only appear while the field is open reach out to the right, over
     everything, and are gone before the next word starts. */
  const restRows = field.filter((c, i) => i !== wi).slice(0, KEEP_N);
  const sp = slotPx(step.tok, restRows, clip);
  tok.style.setProperty("--pad",
    Math.max(2, (sp.slot - sp.word) / 2).toFixed(1) + "px");

  /* how wide the whole arc opens: how surprised the model was by its own
     first choice, which is the plainest certainty figure the piece has */
  const span = FAN_SPAN0 + (FAN_SPAN1 - FAN_SPAN0)
                         * cl(bitsOf(field[0].p) / 3.2);

  /* Where each one leaves. Kind pulls it toward its own quarter of the arc,
     and an even share of the arc keeps it off its neighbours: kind alone put
     four capitals on the same ray, stacked at nearly equal reach, which is a
     collision rather than a grouping. Order is by kind, so the quarters still
     read top to bottom even when the even share dominates. */
  const rank = i => {
    const w = field[i].w;
    /* a candidate sharing a stem with the word taken is a near miss, a
       different ending on the same thought, so it sits next to it; a word
       that shares nothing is a real fork and swings away. After that, by how
       long the word is, which is the one thing left that is a property of the
       candidate rather than of its odds. */
    return kindOf(w) * 100 + (stem(w, step.tok) >= 3 ? 0 : 40)
         + Math.min(w.length, 14) * 2;
  };
  const order = field.map((c, i) => i).sort((a, b) => rank(a) - rank(b) || a - b);
  const place = field.map((c, i) => {
    const slot  = field.length > 1 ? order.indexOf(i) / (field.length - 1) : .5;
    const u     = .68 * slot + .32 * (kindOf(c.w) + .5) / 4;
    const f     = field.length > 1 ? i / (field.length - 1) : 0;
    return {
      a: FAN_TILT + span * (.5 - u) + wobble(c.w) * span * .11,
      R: FAN_R0 + (FAN_R1 - FAN_R0)
                * (.55 * cl(bitsOf(c.p) / 8) + .45 * f) + wobble(c.w) * 16
    };
  });
  /* and a last pass so nothing overlaps: reaches differ, but two rows on
     nearly the same ray still land on top of each other. Push the pair apart
     in the only direction that matters for reading, and keep the reach. */
  const ys = place.map((q, i) => ({ i, y: -Math.sin(q.a * Math.PI / 180) * q.R }))
                  .sort((m, n) => m.y - n.y);
  for(let i = 1; i < ys.length; i++){
    const d = ys[i].y - ys[i - 1].y;
    if(d < FAN_MINY){ ys[i].y += FAN_MINY - d; }
  }
  ys.forEach(({ i, y }) => {
    const q = place[i];
    q.a = -Math.asin(cl(y / q.R, -.94, .94)) * 180 / Math.PI;
  });

  const fan = el("span", "fan");
  field.forEach((c, i) => {
    const row = el("i");
    row.appendChild(document.createTextNode(clip(c.w)));
    const sh = el("s"); sh.textContent = share(c.p); row.appendChild(sh);
    /* opacity still carries probability, but off a higher floor: the long
       shots were landing near invisible, and a candidate worth nothing is
       still worth seeing */
    row.style.setProperty("--o", (.24 + Math.sqrt(c.p) * .66).toFixed(3));
    row.dataset.p = c.p;            /* the trunk and the spur are drawn from it */
    const ch = window.hueOf ? window.hueOf(c.w, .62) : null;
    if(ch) row.style.color = ch;
    /* THE FIELD OPENS IN THE SHAPE IT IS GOING TO SETTLE INTO.

       It used to fan out: six rows thrown along a spray of angles at a
       spray of radii, each on its own oblique leader back to the cursor.
       That was the right picture for the drawing this step used to be, and
       it is now the only part of it still speaking the old language -- the
       tree it collapses into a second later is a vertical trunk, square
       corners, every option left-aligned off the same edge, with the
       weight of a line carrying the odds instead of its length and angle.
       So the field opened as a starburst and resolved into a list, and the
       resolve was a reshuffle rather than a settling.

       Open and settled are now the same arrangement: the same stack, the
       same left edge, the same spacing. What changes between them is how
       many rows are standing and how bright they are. The one taken rises
       onto the line and the others simply stay, which is the move the
       picture was always describing and now the only one it makes. */
    row.style.setProperty("--cx", "0%");
    row.style.setProperty("--y", (REST_GAP + i * REST_ROW) + "px");
    if(i === wi) row.classList.add("win");
    if(far && i === wi) row.classList.add("far");
    fan.appendChild(row);
  });
  tok.appendChild(fan);
  /* what the spine is as thick as going INTO this word: how likely the word
     actually written was, not how likely the best one was. The sentence that
     exists is the one the rail is drawing, so the rail reports the odds the
     sentence was taking, and a word reached for a long way down the list
     shows as a rail that nearly disappears. */
  tok.dataset.top = field[wi] ? field[wi].p : 0;
  return { tok, fan, word, wi, field, took:field[wi] };
}

/* One line from the word to each thing it might have been. Drawn after the
   token is in the document, because where the rows land depends on how wide
   their own text is, and that is only known once laid out. */
const NS = "http://www.w3.org/2000/svg";
/* one id per gradient, because a gradient is referenced by name and several
   of these are alive at once while the line is being written */
let WGID = 0;
function wires(tok, fan, field, wi){
  const tb = tok.getBoundingClientRect();
  const rows = [...fan.children];
  if(!rows.length || !tb.width) return null;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("class", "wires");
  /* FROM THE MIDDLE OF THE CURSOR, not its foot. The lines left from the
     bottom edge, which is where a line leaves a word that is sitting on a
     baseline. What they leave here is a cursor, and a cursor is a bar with
     no baseline to sit on: a line from the bottom of it reads as hanging off
     the end rather than coming out of the thing. From the centre they read
     as radiating, which is what they are: one position, several ways it
     could go. */
  /* ASKED, not assumed. The cursor used to be centred in the token, so the
     middle of the token WAS the middle of the cursor. It sits on the word's
     left edge now, and the lines have to leave from the thing they are
     supposed to be leaving from, so its box is measured. */
  const cel = tok.querySelector(".caret");
  const cr = cel ? cel.getBoundingClientRect() : null;
  const ox = cr ? (cr.left - tb.left + cr.width / 2) : tb.width / 2;
  const oy = cr ? (cr.top - tb.top + cr.height / 2) : tb.height / 2;
  let deepest = 0;
  const lines = [];
  rows.forEach((row, i) => {
    const rb = row.getBoundingClientRect();
    const x = rb.left - tb.left, y = rb.top - tb.top + rb.height / 2;
    deepest = Math.max(deepest, y);
    const ln = document.createElementNS(NS, "line");
    ln.setAttribute("x1", ox.toFixed(1)); ln.setAttribute("y1", oy.toFixed(1));
    ln.setAttribute("x2", (x - 3).toFixed(1)); ln.setAttribute("y2", y.toFixed(1));
    const p = field[i] ? field[i].p : 0;
    /* THE LINE IS THE COLOUR OF WHAT IT POINTS AT. Clay for the one taken
       and grey for the rest said which was taken, which the highlight on
       the row already says. Now that every candidate carries the colour of
       where it sits in the attention space, a line in that colour says
       which REGION the model is reaching into, and six lines of six
       colours leaving one word is the shape of the choice. */
    const cw = field[i] && window.hueOf ? window.hueOf(field[i].w, .60) : null;
    ln.setAttribute("stroke", cw || (i === wi ? "#d97757" : "#8a8a8a"));
    /* the likelier the candidate, the heavier the line to it */
    ln.setAttribute("stroke-width", (0.5 + Math.sqrt(p) * 2.1).toFixed(2));
    ln.setAttribute("stroke-opacity", (0.2 + Math.sqrt(p) * 0.68).toFixed(2));
    lines[i] = ln;
    svg.appendChild(ln);
  });
  svg.setAttribute("width", Math.max(1, tb.width));
  svg.setAttribute("height", Math.max(1, deepest + 4));
  /* AND A LIGHT GOES DOWN THE ONE IT TAKES.

     Six lines leave the cursor and a moment later a word appears on the end
     of one of them, and which one did it was something you worked out after
     the fact from where the word had gone. The same thing is said in the
     volume by sending a light along the line from the word doing the
     pushing to the word being pushed, so it is said the same way here: a
     short bright segment travels the chosen line, from the cursor out, and
     the word lands as it arrives. The decision is watchable rather than
     inferable, which is the whole argument of this step. */
  const wl = rows[wi] && lines[wi];
  if(wl){
    const x1 = +wl.getAttribute("x1"), y1 = +wl.getAttribute("y1");
    const x2 = +wl.getAttribute("x2"), y2 = +wl.getAttribute("y2");
    /* THE SAME LIGHT THE VOLUME USES. It was a hard-edged dash sliding down
       the line, which is a different thing: the volume sends a soft point of
       light along the line, made of a gradient that is transparent at both
       ends and white where the light is, and it goes the whole way. A dash
       reads as an object moving over the line; a gradient reads as the line
       lighting up, which is what this is for. Built the same way here, in
       SVG rather than canvas, with the bright stop walked from one end to
       the other. */
    const gid = "wg" + (++WGID);
    const grad = document.createElementNS(NS, "linearGradient");
    grad.setAttribute("id", gid);
    grad.setAttribute("gradientUnits", "userSpaceOnUse");
    grad.setAttribute("x1", x1); grad.setAttribute("y1", y1);
    grad.setAttribute("x2", x2); grad.setAttribute("y2", y2);
    const mk = (off, col) => {
      const st = document.createElementNS(NS, "stop");
      st.setAttribute("offset", off); st.setAttribute("stop-color", col);
      grad.appendChild(st); return st;
    };
    /* FIVE STOPS, NOT THREE. Three -- clear, white, clear -- is one ramp up
       and one ramp down across the whole line, so at every moment most of
       the line is partly lit and what you see is the line going white
       rather than a light going along it. The bright stop is penned between
       two clear ones a short way either side of it, and everything outside
       that window stays dark, which is the volume's light: a point you can
       watch move. */
    mk(0, "rgba(255,255,255,0)");
    const b0 = mk(0, "rgba(255,255,255,0)");
    const hot = mk(0, "rgba(255,255,255,1)");
    const b1 = mk(0, "rgba(255,255,255,0)");
    mk(1, "rgba(255,255,255,0)");
    const defs = document.createElementNS(NS, "defs");
    defs.appendChild(grad); svg.appendChild(defs);

    const pl = document.createElementNS(NS, "line");
    pl.setAttribute("class", "pulse");
    pl.setAttribute("x1", x1); pl.setAttribute("y1", y1);
    pl.setAttribute("x2", x2); pl.setAttribute("y2", y2);
    pl.setAttribute("stroke", "url(#" + gid + ")");
    pl.setAttribute("stroke-width", "2.2");
    pl.setAttribute("stroke-linecap", "round");
    pl.setAttribute("opacity", "0");
    svg.appendChild(pl);
    /* walked by hand, because the offset of a gradient stop is an SVG
       attribute and not a property any of the animation machinery will
       interpolate */
    svg.__pulse = () => {
      /* and the light goes down the line faster than the word arrives, so
         it reads as the choice being made rather than as a thing to wait
         through */
      const T = 300, t0 = performance.now();
      pl.setAttribute("opacity", "1");
      const step = () => {
        if(!pl.isConnected) return;
        const u = Math.min(1, (performance.now() - t0) / T);
        const at = 0.02 + u * 0.96, W = 0.10;
        b0.setAttribute("offset", Math.max(0, at - W).toFixed(3));
        hot.setAttribute("offset", at.toFixed(3));
        b1.setAttribute("offset", Math.min(1, at + W).toFixed(3));
        /* and it goes out as it arrives, so the line is not left lit */
        pl.setAttribute("opacity", (u < .82 ? 1 : (1 - u) / .18).toFixed(3));
        if(u < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    };
  }
  tok.appendChild(svg);
  return svg;
}

/* The reply, written into the thread a word at a time. Pace carries meaning:
   a word the model was sure of barely pauses, an uncertain one holds long
   enough that its field can be read. */
async function writeReply(bot, G, my, at, qi){
  const p = el("p", "reply");
  const caret = el("span", "caret");
  p.appendChild(caret);
  p.__q = qi; p.__base = G.reply; p.__forks = []; p.__hist = [];
  /* the question in its own words, kept with the answer: a branch computed
     later has to be asked in exactly the terms the first one was */
  p.__qtext = G.prompt || "";
  /* Dropped onto the caret the engine just folded the whole network into,
     in the engine's own page coordinates, so the first letter lands exactly
     where the cursor is rather than wherever the thread's flow would have
     put it. That continuity was the point of returning the position at all,
     and nothing had been using it. */
  const st = $("stage");
  if(st && at && st.isConnected){
    const r = st.getBoundingClientRect();
    p.classList.add("inglass");
    /* The column's left edge, worked out by the same rule the engine uses to
       aim the caret, so the two agree exactly rather than nearly. Across is
       the column; down is wherever the fold finished. */
    const colw = Math.round(Math.min(r.width, window.replyColW()));
    p.style.left = Math.round((r.width - colw) / 2) + "px";
    p.style.top = Math.round(at.y - r.top) + "px";
    /* kept, because the writing may have to slide up out of this to stay in
       view, and when it is finished it comes back to it */
    p.__top0 = Math.round(at.y - r.top);
    p.style.width = colw + "px";
    st.appendChild(p);
    /* Measured, not computed: nudge the paragraph so its cursor sits exactly
       on the one the canvas drew, centre on centre. Both are now 2px by
       1.05em of the same type, so this is the last piece of the handover
       and it makes it pixel for pixel. */
    const c = caret.getBoundingClientRect();
    p.style.top = Math.round(parseFloat(p.style.top)
                             + (at.y - (c.top + c.height / 2))) + "px";
    /* and the canvas stops drawing its own caret, so there are not two */
    if(window.dropCaret) window.dropCaret();

  } else {
    bot.appendChild(p);
    scroll();
  }
  await writeWords(p, caret, G.reply, my, 1);
  caret.remove();
  /* NOTHING IS STILL MOVING WHEN THE DOORS SHUT.

     Each word's share floats up off the line as it is chosen and takes two
     and a half seconds to go. The last two or three were therefore still
     drifting when the tray closed over them, so after the machinery had
     packed up and the message had been handed to the thread there were a
     couple of orange numbers rising out of it, which reads as a fault
     whatever it is. Writing is over, so they go. */
  p.querySelectorAll(".lift").forEach(l => l.remove());
  /* THE TREE STAYS UP FOR THE BEAT, and comes down with the doors.

     .done starts the trace and its rails fading, and it was being set here
     -- before the full second this sequence deliberately holds on the
     finished answer with its alternatives still hanging under every word.
     So the beat that is supposed to say "that is the answer, and here is
     everything it nearly was" was spent watching the everything-it-nearly
     was disappear, and by the time the panels moved there had been an
     empty pane on screen for most of a second. Filmed at 390x844, two of
     the first four frames of the close are a blank rectangle.

     It is set at the top of the close instead, so the hold holds the whole
     picture and the tree, the panels and the page all go together. */
  /* AND THE CAPTION GOES QUIET BEFORE THE DOORS MOVE, not after them.

     The mark and the caption are both alive: three dots pulsing on a loop
     and a light sweeping along the line of type. They were only silenced
     once the close had finished, which left them running right through it,
     and a pulse peaking while the glass slides shut reads as the loading
     indicator coming BACK after it had gone -- the one thing the close is
     supposed to be free of.

     Nothing is left to report the moment the last word lands, so they go
     then, over the half second the band is already taking to settle, and
     the glass closes in silence. The steering is deliberately not included:
     somebody stepping through needs it to press for the close itself, and
     it goes with everything else once that has happened. */
  if(bot) bot.classList.add("quiet");
  /* and the band settles before anything else happens. It eases shut over
     half a second, which was exactly the half second the doors were closing
     in: the message was being re-laid out underneath a panel coming down
     over it, and the seam was aiming at a line that was still moving. */
  /* AND IT HOLDS, AT FULL SIZE, WITH THE FIELD STILL UP.

     The close used to run in four separate moves: the band eased shut, then
     the glass shrank to fit the shorter paragraph, then the thread scrolled
     to bring it into view, then the doors came down. Four things moving one
     after another over a second and a half, each of them a layout change
     the eye had to follow, and the glass changing size twice on the way.

     It holds first instead. The last word lands, the alternatives are still
     hanging under every word, the glass is still the size it was written
     at, and nothing moves for a full second -- which is the beat that says
     "that is the answer" before anything starts tidying up. Half a second
     did not read as deliberate; it read as a pause before the next thing
     rather than as the end of this one. */
  await new Promise(r => setTimeout(r, 1000));
  settle(p);
  /* AND THEN THE ANSWER IS BROUGHT ON SCREEN, BEFORE THE DOORS MOVE.

     The glass grows downward to hold a long answer and the thread follows
     the writing down, so on a phone the top of the answer is a long way
     above the fold by the time the last word lands. Everything after this
     is built to keep the answer on the exact pixel it was written on, which
     it did: it kept it on a pixel off the top of the screen, the doors shut
     over nothing anybody could see, and the thread was left parked below
     the end of the conversation.

     Nothing moves during the close, so the answer has to be in view BEFORE
     the close, not after. It happens while the band is still easing shut
     and the paragraph is giving back the room it was written in -- a phone
     drops from seventeen lines to four here -- so it reads as the writing
     settling rather than as a jump, and by the time the sheen goes across
     everything is where it will stay. */
  /* AND THEN ONE MOVE. The band settles, the glass gives back the room the
     wide-set shape needed, the page comes up, and the doors come down,
     all on the same beat and the same easing. See glideTo for why the
     scroll is a chase rather than a tween. */
  /* THE PAGE COMES UP FIRST, AND THEN NOTHING MOVES IT AGAIN.

     These ran together, on the reasoning that a chase re-reads the layout
     every frame and would absorb the shrink happening underneath it. It
     does re-read it. What it cannot do is keep scroll that is being taken
     away: measured on a short window, the thread grew by 231px as the close
     began, the chase spent it -- scrolling to 49 and carrying the answer
     43px up the glass -- and then the collapse removed that height again,
     scrollTop was forced back to 0, and the answer dropped 57px in four
     frames. That is the jump up and the snap back down, exactly, and it is
     not a timing fault: the chase was spending height that no longer
     existed by the time it had finished spending it.

     So the page comes up while the paragraph is still contracting, which is
     the overlap that mattered, and the close starts once the scroll has
     settled and the numbers are final. Then holdStill pins the answer's
     position on the glass for the whole collapse: whatever the heights do
     underneath it, the one thing on screen anybody is looking at stays on
     the pixel it was on. */
  /* AND THE FLOOR GOES IN BEFORE ANY OF IT.

     The glass starts giving its room back as soon as the paragraph is
     marked done, which is before this runs, and the chase after it takes up
     to another second and a half. Anything that reads a height after those
     has read it from the bottom of the fall. So the floor is put under the
     thread first, and it is what makes the chase safe: the scroll the chase
     spends is scroll that is still there when it has finished spending it. */
  /* 1500, not 2500: the hold has to outlast the close and nothing more.
     The panels meet at about 1.3s, so the drain starts as they land and
     runs into the chase that is still holding the answer, which makes the
     range shrinking and the answer settling one movement instead of a
     correction arriving a second after everything else had finished. */
  /* AND THE TWO OF THEM TAKE TURNS.

     The chase pins the answer where it is; the drain needs the answer to
     move, because where the pad had been holding it was above the top of
     the thread. Run together they fight -- measured, the answer walked
     forty pixels out and was pulled back -- so the hold outlasts the chase
     by a hair and the drain has the tail to itself. The chase covers the
     part of the close that can shove the answer, which ends when the glass
     has finished giving its room back, and the drain covers the part where
     the page settles onto what is actually left of it. */
  /* AND THE DRAIN GOES LAST, ON ITS OWN.

     Everything in the close wants to decide where the answer is: the glide
     aims it, the chase pins it, the glass changes the ground under both.
     The drain needs it to MOVE, because the room the pad was holding had
     the answer above the top of the thread. Overlapped with any of the
     others it is two hands on the wheel, and the measured shape of that is
     the answer walking twenty pixels out and being snapped back.

     So it waits until the close is unambiguously over and then settles the
     page by itself, a few pixels a frame. It is the last thing that
     happens and nothing is arguing with it. */
  floorPad(4000, p);
  /* THE TEXT COMES BACK FIRST, AND THE VIEW FOLLOWS IT THE WHOLE WAY.

     THE FAULT, SEEN RATHER THAN REASONED ABOUT. Filmed at 390x844: the
     answer sat 182px above the top of the window for every frame of the
     close, and what a reader saw was a blank page with a question box at
     the bottom of it. Not the tree contracting, not the panels meeting --
     a blank page.

     TWO THINGS WERE FIGHTING. While an answer is being written and runs
     past the glass's room, growGlass slides the paragraph UP inside the
     pane so the newest line stays off the bottom lip and the older lines
     pass behind the top one. On a phone that accumulates: by the last word
     the paragraph was seated 336px above the pane's own top edge. fitGlass
     exists to undo exactly that -- it puts the text back on its first line
     as the pane closes in around it -- and it was being called INTO a
     chase whose whole job was to hold the answer's position on the glass
     constant. So every pixel fitGlass moved the text down, the chase spent
     scroll to move the page up by the same pixel, and the two cancelled
     perfectly. Nothing was broken in either of them. They were each doing
     their job, at each other.

     AND SCROLLING COULD NEVER HAVE SAVED IT. The glide before them tried,
     and could not: the thread was already at scrollTop 0. The answer was
     not scrolled out of view, it was POSITIONED out of view, inside a pane
     that was itself fully on screen. No amount of scroll reaches that.

     So the order is reversed and the chase is given a target instead of a
     memory. fitGlass goes first and starts the text back down on the same
     easing the panels travel on. The chase then aims at where the answer
     should END -- its first line a margin below the top of the thread --
     and eases toward it every frame, re-reading the layout as the pane
     collapses, the paragraph relaxes and the thread loses height
     underneath it. Everything is moving and everything is converging on
     the same place, which is the one arrangement that cannot cancel. */
  fitGlass(p);
  chaseTo(p, 2600);
  await new Promise(r => setTimeout(r, 60));
}

/* THE PAGE COMES UP, AND KEEPS COMING UP AS THE GROUND MOVES.

   The thread follows the writing down, so by the last word the top of the
   answer can be well above the fold, and on a phone it always is. It has to
   come back, and the way it came back before was a smooth scroll fired at a
   target worked out before the glass had shrunk -- a target that was wrong
   by the height of the shrink by the time the scroll arrived, which is why
   this has never quite settled and why it could land with the answer half
   off the top.

   This does not aim at a number. Every frame it looks at where the answer
   actually is NOW, works out how far it is from where it should sit, and
   eases a fraction of the way there. The glass can shrink underneath it,
   the paragraph can relax from seventeen lines to four underneath it, the
   thread can lose scroll height underneath it -- the chase re-reads all of
   it on the next frame and keeps closing the gap. It ends when the gap is
   closed rather than when a clock runs out, and because every step is a
   fraction of what is left, it decelerates into place instead of stopping.

   The clamp is what keeps it from ever being a jerk: no frame may move the
   page more than a modest number of pixels, so a large correction becomes a
   longer glide rather than a jump. */
function glideTo(p, ms){
  const th = $("thread");
  if(!th || !p) return Promise.resolve();
  return new Promise(done => {
    const t0 = performance.now(), cap = 26;
    const tick = () => {
      if(!p.isConnected || !th.isConnected) return done();
      const tr = th.getBoundingClientRect(), pr = p.getBoundingClientRect();
      const want = tr.top + 20;
      let d = pr.top - want;
      const over = pr.bottom - (tr.bottom - 14);
      /* AN ANSWER ABOVE THE TOP OF THE THREAD IS NOT "ALREADY FINE".

         This read: if the answer is higher than the target and is not
         hanging off the bottom, leave it. The second half of that is a
         good rule -- a short answer that already fits should not be
         dragged up to the margin for the sake of it -- and the first half
         was never checked against the one case that matters. On a phone
         the glass is most of the screen, the thread follows the writing
         down, and by the last word the top of the answer is a couple of
         hundred pixels ABOVE the top of the thread. d is then very
         negative, the answer is nowhere near the bottom, and the rule
         fired: do nothing.

         So the glide returned on its first frame having moved nothing, the
         chase then pinned the answer exactly where the glide had left it,
         and the entire close -- the tree contracting, the panels meeting,
         the pane giving its height back -- happened off the top of the
         screen. Measured at 390x844: the answer sat at -182 for every
         frame of it, and what a reader saw was a blank page.

         Leaving it alone is now conditional on it actually being visible.
         If any part of the answer is cut off at the top, the glide brings
         it down to the margin, which is what it was for. */
      const cutOff = pr.top < tr.top + 2;
      if(d < 0 && over <= 0 && !cutOff) d = 0;
      else if(d > 0) d = Math.min(d, Math.max(0, over > 0 ? d : 0) || d);
      const el = performance.now() - t0;
      if(Math.abs(d) < 1.2 || el > ms + 900) return done();
      const can = th.scrollHeight - th.clientHeight;
      const step = Math.max(-cap, Math.min(cap, d * .18));
      const next = Math.max(0, Math.min(can, th.scrollTop + step));
      if(Math.abs(next - th.scrollTop) < .3 && el > 120) return done();
      th.scrollTop = next;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

/* AND THEN IT IS PINNED THERE.

   A servo, not a tween. The close changes the thread's scrollHeight twice
   and the stage's height continuously, and any of those can move the answer
   on the glass without anything having moved the answer. This reads where it
   actually is every frame and spends scroll to put it back, which is the
   only formulation that does not have to know in advance what the layout is
   about to do.

   It can only correct what scroll can reach. When the thread has run out of
   range -- the usual case on a desktop, where it never scrolled at all --
   this does nothing and the margin the answer carries out of the glass is
   what holds it instead. Both together cover it. */
/* The thread keeps the height it had, for as long as the close takes.

   Everything else in the close is arranged so the answer does not move, and
   all of it depends on scrollTop being able to absorb what the layout does.
   It cannot absorb anything once the content no longer overflows: the
   browser clamps scrollTop to 0, and measured on a short window that single
   clamp moved the answer twelve pixels in one frame. A pad at the end of the
   scroller takes up exactly the height that has gone, sized each frame from
   what the scroller would measure without it, so the range never collapses
   while anybody is watching. It is lifted once the panels have met, by which
   point the thread is shorter than its own box and lifting it is invisible.

   In the scroller itself, not in the element that holds the conversation:
   the glass sits beside that one, not inside it, so a floor under it holds
   nothing. */
function floorPad(ms, keep){
  const th = $("thread");
  if(!th) return;
  /* THE HIGH WATER MARK, NOT THE FIRST READING.

     The thread does not simply shrink across the close. It grows first, by
     a little over two hundred pixels, at the frame the answer leaves the
     glass and is placed in the conversation carrying the margin that keeps
     it where it was -- and then the glass gives its room back and all of
     that goes again. Measured: 541, then 761, then 541. So a floor taken
     when this is installed is taken before the growth and holds nothing,
     and the scroll the chase spends in between is scroll that exists for
     about a quarter of a second.

     The floor tracks the largest the thread has been. Whatever appears
     during the close stays available until the close is over. */
  let floor = th.scrollHeight;
  const pad = document.createElement("div");
  pad.setAttribute("aria-hidden", "true");
  pad.className = "floorpad";
  pad.style.cssText = "height:0;flex:0 0 auto;pointer-events:none";
  th.appendChild(pad);
  let padH = 0;
  const t0 = performance.now();
  /* AND IT IS NOT LET GO OF AT ALL.

     Three endings were tried and all three bump, because the premise was
     wrong. The thread anchors its content to the bottom, so a pad at the
     end of it is not slack that can be quietly reclaimed: while there is
     free space, the pad is what is holding the answer up off the floor of
     the box. Taking it away lowers the answer by whatever that space was,
     fourteen pixels in the measured case, and it does not matter whether
     that is done in one frame or over twenty.

     So it stays. It is an empty, unfocusable, aria-hidden div below the
     last thing in the conversation, it is holding the answer exactly where
     the close left it, and the next question clears it on its way in --
     at which point the thread is growing anyway and nobody is looking at
     the bottom of it. The bump this was written to remove is gone and no
     new one is introduced at the end to replace it. */

  const tick = () => {
    if(!th.isConnected){ pad.remove(); return; }
    const bare = th.scrollHeight - padH;
    const age = performance.now() - t0;
    /* AND THEN IT DRAINS, which is the half of this that was missing.

       It was right that the pad cannot be dropped: the answer is standing
       on it. It was wrong that it therefore had to stay. What it holds is
       room the close needs WHILE the close is happening, and once that is
       over it is several hundred pixels of empty black under the answer
       that the page can still be scrolled down into. On a phone, where the
       scrollbar is the only thing telling you how much page there is, it
       said most of it was somewhere below the last word. It was not.

       So the floor eases down to whatever the thread actually needs, an
       eighth of the way a frame, which is the same let-down the servo
       above was already written to absorb: the range stays alive while it
       shrinks, the chase keeps something to push against, and by the time
       the pad is empty there is nothing left to correct. The scrollbar
       ends up describing the page that is there. */
    /* AND NOT WHILE THE CHASE IS STILL HOLDING. Both of them want to
       decide where the answer is: the chase pins it, the drain needs it
       to move, because the room the pad was holding had the answer above
       the top of the thread. Run together they fight, and the measured
       shape of the fight is the answer walking thirty pixels out and
       being pulled straight back. So the drain waits for the chase to let
       go rather than for a clock to run out -- the two no longer have to
       be guessed into agreement. */
    if(age < ms || HOLDING){ if(bare > floor) floor = bare; }
    else{
      /* an eighth a frame emptied it in about half a second, and the
         answer finished a hundred and fifty pixels from where it started:
         correct, since the pad had been holding it above the top of the
         thread, but arriving as a shove. A twentieth spreads the same
         correction over a couple of seconds, a few pixels a frame, which
         is a page settling rather than a page jumping. */
      floor += (bare - floor) * .05;
      if(floor - bare < 2 && padH < 2){ pad.remove(); return; }
    }
    let need = Math.max(0, floor - bare);
    /* AND WHILE IT IS DRAINING, NO MORE THAN FIVE PIXELS A FRAME.

       Easing the floor by a proportion is only smooth while the thing it
       is chasing holds still, and it does not: the thread's own height
       changes under it as the glass finishes giving its room back, so one
       frame in the middle of the drain took two hundred pixels out at once
       and the answer jumped eighty-seven. The proportion decides the
       direction and the pace; this decides the most that pace is allowed
       to amount to in any one frame. Nothing above it is rate-limited,
       because while the close is still happening the pad has to be able to
       appear as fast as the room it is replacing disappears. */
    if(age >= ms){
      const d = need - padH;
      if(d < -7) need = padH - 7;
      else if(d > 7) need = padH + 7;
    }
    if(Math.abs(need - padH) > .5){ padH = need; pad.style.height = need + "px"; }
    /* AND IT IS LET DOWN, NOT DROPPED.

       Taking four hundred pixels of range away in one frame leaves the
       answer standing on nothing, and no amount of correcting afterwards
       makes that invisible: the correction lands a frame late because the
       browser does not pull scrollTop into the new range until it next
       lays out, so there is always one painted frame of the full drop.
       Lowering the floor a few pixels a frame instead keeps the range alive
       while it goes, which means the servo above still has something to
       push against the whole way down and absorbs it continuously. By the
       time the pad is actually empty there is nothing left to correct. */
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* whether the chase has the answer. The drain below waits on it. */
let HOLDING = false;
/* THE CHASE: a servo with a target, not with a memory.

   It used to hold the answer wherever it found it, which is right when the
   only thing that can move it is something you do not want to have moved
   it -- the thread losing height, the pane giving its room back -- and
   catastrophic when the answer starts somewhere it must not stay. On a
   phone it starts 182px above the top of the window, and a servo told to
   hold that holds exactly that.

   It aims instead: the answer's first line a margin below the top of the
   thread, re-read every frame, so it absorbs the pane collapsing and the
   paragraph relaxing the same way it always did and ALSO converges on
   somewhere a person can read. Where there is not enough scroll to reach
   the target it gets as close as the range allows and stops pushing, which
   is the short-answer case: the thread does not overflow, the answer is
   already wholly visible, and nothing needs to move at all. */
function chaseTo(p, ms){
  const th = $("thread");
  if(!th || !p) return;
  HOLDING = true;
  const t0 = performance.now();
  const tick = () => {
    if(!p.isConnected || !th.isConnected){ HOLDING = false; return; }
    const tr = th.getBoundingClientRect(), pr = p.getBoundingClientRect();
    /* THE LEAST SCROLL THAT MAKES THE ANSWER WHOLLY VISIBLE.

       Aiming its first line at the top margin is the right target when the
       answer is taller than the thread, and too much when it is not: a
       four-line answer on a phone was dragged to the ceiling, taking the
       question that prompted it off the top of the screen for no reason.
       An answer nobody can see is the fault being fixed; an answer with
       its own question above it is better than an answer alone.

       So: if any of it is below the bottom, bring up just enough to clear
       it. If any of it is above the top, bring down just enough to show
       it. If neither, it is already readable and nothing moves. The
       top-margin aim survives as the fallback for an answer too tall to
       fit either way, which is the only case that has to choose. */
    const below = pr.bottom - (tr.bottom - 16);
    const above = (tr.top + 20) - pr.top;
    let d = 0;
    if(pr.height > tr.height - 36) d = -above;        /* taller than the room */
    else if(above > 0) d = -above;                    /* cut off at the top */
    else if(below > 0) d = Math.min(below, -above);   /* hanging off the bottom */
    if(Math.abs(d) > .5){
      const can = th.scrollHeight - th.clientHeight;
      /* eased rather than taken in one frame: the pane is closing on the
         same half second and the two have to read as one movement */
      const step = Math.max(-34, Math.min(34, d * .2));
      th.scrollTop = Math.max(0, Math.min(can, th.scrollTop + step));
    }
    if(performance.now() - t0 < ms) requestAnimationFrame(tick);
    else HOLDING = false;
  };
  requestAnimationFrame(tick);
}


/* The answer, put where it can be read.

   Only ever called when the answer is NOT already somewhere it can be read,
   which on a desktop is never: a short answer in a tall window is in view
   the moment it is written and this does nothing. It scrolls to put the top
   of the answer just inside the thread, unless the whole answer already fits
   and is merely hanging off the bottom, in which case it comes up by just
   enough to clear it. Smooth, because this is the one place in the sequence
   that is allowed to move: the writing has finished and the paragraph is
   relaxing out of the shape it was written in. */
function reveal(p){
  const th = $("thread");
  if(!th || !p || !p.isConnected) return;
  const tr = th.getBoundingClientRect(), pr = p.getBoundingClientRect();
  const top = tr.top + 18, bot = tr.bottom - 16;
  let d = 0;
  if(pr.top < top) d = pr.top - top;
  else if(pr.bottom > bot) d = Math.min(pr.top - top, pr.bottom - bot);
  if(Math.abs(d) < 2) return;
  const want = Math.max(0, th.scrollTop + d);
  if(th.scrollTo) th.scrollTo({ top: want, behavior: "smooth" });
  else th.scrollTop = want;
}

/* THE GLASS IS MADE TALL ENOUGH FOR WHAT IS GOING INTO IT.

   Its height is a proportion of the reading column, which is a fair way to
   size an empty panel and no way at all to size one about to have a
   paragraph written inside it. On a wide screen the answer is two or three
   lines and there is room over. On a phone the same answer was running on
   past the lower door and being written behind it.

   It is worse than the finished answer being too tall, and that is why this
   cannot be worked out in advance. While a word's field is open its token is
   padded wide to make room, and its neighbours part a little to let it, so
   the paragraph being written is far wider-set than the paragraph that will
   be left: on a phone, seventeen lines where the finished answer is four.
   That depends on which word is live, so there is no text to measure that
   would give the answer before the writing starts.

   Measured as it goes, then. After each word, if the paragraph has reached
   the bottom of the glass, the glass is told to be taller, with enough over
   to take the next few lines as well so that it is not re-sized at every
   word. It eases into the new height over the same half second it opened
   in, the lower door goes down with it, and it only ever grows: a panel
   that shrank back as the wide-set writing relaxed would be a second
   animation nobody asked for, and the next question resets it. */
/* HOW TALL THE GLASS IS ALLOWED TO GET.

   The tray took its height from the width of the reading column and grew
   from there to hold whatever was being written, and neither of those ever
   looked at how much height the window actually had. On a wide screen that
   is invisible, because there is always more height than the writing needs.
   Narrow it to the shape of a phone, or of a vertical video, and both halves
   go wrong at once: the wide-set paragraph wraps to twice as many lines, the
   tray grows to hold every one of them -- seven hundred and fifty pixels of
   it inside a five hundred and sixty-five pixel thread -- and the thread
   starts scrolling. Then the thread follows the writing down, which carries
   the question off the top, and the stop it lands on is the bottom of the
   panel, which is the empty part. You end up watching a blank pane with the
   writing somewhere above it and no way to see both.

   The glass is a gap in the surface, and a gap cannot be deeper than the
   surface it is cut in. So it has a ceiling: everything from the top of the
   question to the bottom of the window, less what is above the tray and a
   margin under it, measured rather than guessed because what is above it is
   a line of type that may itself have wrapped. */
function glassRoom(st){
  const t = $("thread");
  if(!t) return Infinity;
  const tb = t.getBoundingClientRect();
  const top = st && st.isConnected
    ? st.getBoundingClientRect().top - tb.top + t.scrollTop
    : 140;
  return Math.max(190, Math.round(t.clientHeight - top - 34));
}

function growGlass(p){
  const st = $("stage");
  if(!st || !st.isConnected || !p.classList.contains("inglass")) return;
  if(!p.isConnected) return;   /* see the note on transportUI */
  const sb = st.getBoundingClientRect();
  /* It grows BEFORE the writing gets there, not when it arrives. The panel
     eases into a new height over about half a second, so a growth triggered
     by the text reaching the door leaves the text behind the door for that
     half second, which is the thing being fixed. Triggering a line and a
     half early, and taking enough to clear several more, means the room is
     already there by the time the words need it. */
  const over = p.getBoundingClientRect().bottom - (sb.bottom - 96);
  if(over <= 0) return;
  const want = Math.ceil(sb.height + over + 34), room = glassRoom(st);
  if(want <= room){ st.style.height = want + "px"; return; }
  /* AND WHEN THERE IS NO MORE ROOM, THE WRITING MOVES INSTEAD OF THE GLASS.

     Taking the last of the room and then simply letting the text run past
     the bottom door would hide the words behind it, which is the fault the
     growing was there to avoid. So the paragraph slides up by exactly what
     the growth could not cover. The newest line stays the same distance off
     the bottom lip it has had all along, the lines before it pass up behind
     the top one, and the frame around all of it holds still: the question
     stays where it was, the steering stays where it was, and nothing
     scrolls. Which is what a window onto something is supposed to do. */
  if(room > sb.height + 1) st.style.height = room + "px";
  const short = want - Math.max(room, sb.height);
  if(short > 0) p.style.top = ((parseFloat(p.style.top) || 0) - short) + "px";
}

/* AND GIVES IT BACK WHEN THE WRITING IS DONE.

   The panel only ever grew. It takes room a line early so the words are
   never behind a door that is still moving, and every growth leaves a
   margin under the last line for the same reason, so by the end of a long
   answer on a phone there was a third of a screen of empty glass below the
   writing -- and then the paragraph relaxed out of its wide-set shape, four
   lines where there had been seventeen, and the empty part doubled.

   Letting it shrink back was refused once, on the grounds that a panel
   changing size after the writing stops is a second animation nobody asked
   for. That was right about a panel that had grown by a line or two and
   wrong about this: what is left is not a margin, it is a hole, and the
   doors then have to travel the length of it to close over nothing. It
   comes back to the answer it is holding, on the same easing it grew with,
   while the band is still settling. */
function fitGlass(p){
  const st = $("stage");
  /* Not conditional on its having grown. The band came down far enough
     that a phone answer now fits the resting height without the panel ever
     taking more, which meant the one case with the biggest hole in it --
     four relaxed lines in five hundred and twenty pixels -- was the one
     case this did not run for. */
  if(!st || !st.isConnected || !p.classList.contains("inglass")) return;
  /* AND NOT FOR A PARAGRAPH THAT HAS BEEN TAKEN AWAY.

     This runs on a timer, a third of a second after the writing is called
     finished, which is long enough for somebody to have pressed back in the
     meantime. The paragraph is torn out by the restart but it keeps its
     classes on the way out, so every test above still passed and the only
     thing that had changed was that measuring it returned nothing. A height
     was then set from that nothing -- the floor, 190px -- and because an
     inline height outlives the step that set it, every step after that one
     was drawn into a tray a fifth of the size it asks for. Which is the
     shrink that would not go away. */
  if(!p.isConnected) return;
  const sb = st.getBoundingClientRect();
  /* AND THE WRITING COMES BACK DOWN TO ITS FIRST LINE.

     If the paragraph had to slide up behind the glass to keep the newest
     line in view, it is sitting with its opening words above the top lip --
     which was right while it was being written and is wrong the moment it
     is finished, because a finished answer is read from its first word. It
     relaxes out of the wide-set shape at the same time, to a third of the
     height, so by now there is room for all of it. Back to where it was
     written, or as far down as will fit if even the relaxed shape is too
     tall for the room. Both moves ride the easing the panel is already on,
     so the text settling and the glass closing in around it are one
     movement rather than two. */
  const room = glassRoom(st), h = p.offsetHeight;
  let top = p.__top0 || 0;
  if(top + h + 96 > room) top = Math.max(8, room - 96 - h);
  if(Math.abs((parseFloat(p.style.top) || 0) - top) > .5) p.style.top = top + "px";
  /* BELOW ITS RESTING HEIGHT TOO, not just below whatever it grew to.
     The resting height is sized for the volume in steps two and three, which
     needs the room; a four-line answer does not, and on a phone that is a
     four hundred pixel hole under the last line for the doors to travel the
     length of. The floor is enough glass left for the close to read as a
     close. */
  /* Worked out from where the paragraph is going rather than measured where
     it is: it is in the middle of sliding there, and a rectangle read now
     would be a rectangle from halfway through the move. */
  const want = Math.min(room, Math.max(190, Math.ceil(top + h + 96)));
  if(want < sb.height - 10) st.style.height = want + "px";
}

/* The words themselves, one at a time, into whatever paragraph and from
   wherever the caret is. Written once for the first answer and again for
   every branch taken out of it, because a branch has to arrive the same way
   the answer did: watching the new path being chosen is the whole argument,
   and a tail that merely appeared would make the choice look like a result
   rather than a decision. `rate` runs the second pass quicker, since by then
   nobody is learning how this works, they are following a fork. */
/* ---------------------------------------------------------------------------
   THE RAILS. The sentence as a tree, drawn under the type.

   Every word already left its near-misses stacked beneath it, and that was
   read as three faint words sitting there rather than as a decision: nothing
   joined a word to what it nearly was, and nothing joined the words to each
   other. Three lines do all of it.

   The SPINE runs between one chosen word and the next, and it is as thick as
   the probability of the word it is running INTO. So it is fat going into a
   word the model was sure of and thin going into one it nearly did not pick,
   and the places where this sentence was nearly another sentence show up as
   a narrowing rather than as a figure to read. Across a line break it runs
   out to the margin and picks up at the margin below, the way a rule does.

   The TRUNK drops from each word down past its alternatives, and between one
   spur and the next it carries everything still below it, so it thins as the
   alternatives peel off. A word whose second choice was nearly as good keeps
   a fat trunk for two rungs.

   The SPUR is the corner out to one alternative, at that one word's own
   odds. Nothing is at an angle, which is the point: these are not forces
   pulling on anything, they are entries in a list that was sorted.

   Drawn on one canvas under the paragraph rather than per word, because the
   spine crosses between words and a line that stops at a word's own box is
   not a spine. Redrawn after every word and on every reflow: the line breaks
   move as the sentence grows, and a rail drawn to where a word used to be is
   worse than no rail. */
/* FINISHING A SENTENCE IS ONE OPERATION, not a class and a reminder.

   .done was added in three places and the tree was taken down in one of
   them, so forking from the hover panel left the whole canvas standing --
   rails, trunks and spurs drawn around alternatives the stylesheet had
   already hidden. Branches with no words beside them, which is exactly what
   it looked like. The class and the clearing are the same act and they are
   now the same call. */
/* The clock for one segment of the spine. Per token rather than one loop
   over all of them: only one is ever running, and it ends by itself when
   the word it belongs to has arrived or the paragraph it was drawn in has
   been cut away underneath it. */
function growSpine(p, tok, ms){
  tok.dataset.grow = "0";
  const t0 = performance.now();
  const tick = now => {
    if(!tok.isConnected || !p.isConnected) return;
    const t = Math.min(1, (now - t0) / Math.max(1, ms));
    tok.dataset.grow = (1 - Math.pow(1 - t, 2.1)).toFixed(3);
    rails(p);
    if(t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function settle(p){
  if(!p) return;
  /* the class starts both fades, the trace's and the canvas's, on the same
     .72s. The canvas is only wiped once it is already invisible: clearing
     it here would take the rails off in a frame while the words they
     belong to were still on their way out. */
  p.classList.add("done");
  setTimeout(() => rails(p), 800);
}

function rails(p){
  if(!p) return;
  let cv = p.__rails;
  /* and re-made if it has been torn out. Taking a fork empties the
     paragraph back to the forked word, and a canvas held in a property
     survives that as a reference to an element that is no longer in the
     document: drawn to, and invisible. */
  if(!cv || !cv.isConnected){
    cv = el("canvas", "rails");
    p.insertBefore(cv, p.firstChild);
    p.__rails = cv;
  }
  const pr = p.getBoundingClientRect();
  /* THE CANVAS REACHES LEFT OF THE PARAGRAPH, so the sentence has somewhere
     to start from. The first word sits at the column's left edge, so a stub
     drawn before it had nowhere to go and was clipped to a few pixels or to
     nothing -- which is why there has been no visible start to the stem.
     Widening the drawing surface leftwards costs the text nothing: not a
     word moves, there is simply canvas where there was none. */
  const W = Math.max(1, Math.round(pr.width)) + STEM;
  /* AND AS TALL AS WHAT IT IS DRAWING.

     The height was the paragraph's own, and the field hangs off the bottom
     of the line it belongs to: absolutely positioned, so it adds nothing to
     that height. Measured over a whole run, a row sits below the bottom of
     this canvas on EVERY frame, by as much as 157px. Everything under that
     edge was being drawn and then clipped away, which is why the second and
     third branches were missing and why they appeared the moment the cursor
     wrapped to a new line: the paragraph got taller, the canvas got taller
     with it, and the lines that had been outside it were suddenly inside.
     Nothing was blocking them. There was no canvas there.

     Measured off the rows themselves rather than computed from the row
     spacing, because the field reaches further down while it is OPEN than
     the settled rows do, and it is open exactly when this is drawn. */
  let deep = 0;
  p.querySelectorAll(".fan i").forEach(e => {
    const r = e.getBoundingClientRect();
    if(r.height > 1) deep = Math.max(deep, r.bottom - pr.top);
  });
  /* and then a band on top of that, because this is drawn WHILE the field
     is moving: the rows measured above are where they are this frame, and
     the open arc swings further down before it settles. Measured from the
     deepest a row ever got over a whole run, which was 157px below the
     paragraph. The canvas is an overlay with no pointer events and nothing
     laid out around it, so reaching past the text costs nothing and being
     one pixel short costs a branch. */
  const H = Math.max(1, Math.round(Math.max(pr.height, deep + 14)) + 200);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if(cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)){
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  }
  cv.style.width = W + "px"; cv.style.height = H + "px";
  cv.style.left = -STEM + "px";
  const X = cv.getContext("2d");
  X.setTransform(dpr, 0, 0, dpr, 0, 0);
  X.clearRect(0, 0, W, H);
  if(p.classList.contains("done")) return;   /* the tree goes with the writing */

  const toks = [...p.querySelectorAll(".tok")];
  if(!toks.length) return;
  /* every x in here is measured from the canvas's own left edge, which is
     now STEM to the left of the paragraph's */
  const box = e => { const r = e.getBoundingClientRect();
    return { x: r.left - pr.left + STEM, y: r.top - pr.top, w: r.width, h: r.height,
             cx: (r.left + r.right) / 2 - pr.left + STEM,
             by: r.bottom - pr.top, ty: r.top - pr.top }; };

  /* THE LINE IS READ OFF THE TOKEN, THE GAP OFF THE WORD.

     The rail was seated on each word's own box, and a word's box is as tall
     as the word: "When" and "," gave two different heights, so two words on
     the same line came out at two different y values, every pair failed the
     same-line test, and every pair drew itself the full width of the column
     as though it were crossing a line break. Which is the rule running
     through all the type.

     A token's box is the line box, the same height for every word on the
     line, so the line is what the seat and the break test are taken from.
     The horizontal ends still come off the word, because the gap the rail
     has to leave is the gap around the letters. */
  const cols = toks.map(t => {
    const b = box(t);
    const wd = t.querySelector(".word");
    const wb = wd ? box(wd) : b;
    /* and seated just under the middle of the letters, where a rule between
       two words goes, rather than across the middle of them */
    /* THE RAIL SITS IN THE X-HEIGHT.

       .30 of the word's box up from its bottom edge, and that box is the
       line box: a third of it is the leading under the baseline, so the
       rail was landing on the baseline or, once it got thick, under it.
       The branch view draws its own rail four pixels above the baseline at
       14px type, which is .29 of the font size, and a line box is 1.3 of
       the font size: .49 of the box puts this one in exactly the same
       place. The two views now agree, which they visibly did not. */
    wb.rail = Math.round(wb.by - wb.h * .49);
    /* WHILE A FIELD IS OPEN, ALL OF ITS ROWS GET RAILS, not only the three
       that will stay. The open word used to be drawn by a separate thing
       -- an SVG of oblique leaders back to the cursor -- so for about a
       third of a second the newest word in the sentence was joined to its
       options in one language and every word behind it in another. Same
       trunk, same corners, same weights: one drawing, and when the extra
       rows fade the drawing simply has fewer branches. */
    /* AND THE WORD BEING TAKEN IS NOT ONE OF THE BRANCHES.

       While a field is open its rows included the one about to win, whose
       share is most of the probability at that position, so a single very
       thick branch was drawn into the stack and then vanished the instant
       the word rose onto the line. What that looked like is every branch
       being drawn at some default weight and then snapping to its real
       one once the animation had moved on. Nothing was snapping: the fat
       one left.

       Its line was never a branch. The word taken is the sentence, and
       the sentence's line is the spine, which grows into it from the word
       behind as it arrives. So the stack holds only what was NOT taken,
       at the widths it will keep, and the moment of taking changes
       nothing about the stack at all -- which is what it should do, since
       nothing about those words changed. */
    /* EVERY ROW THAT IS STILL THERE, NOT ONLY THE ONES THAT STAY.

       This switched to i.keep the instant .rest landed, so the three rows
       that are leaving were dropped out of the drawing on that frame --
       before a pixel of their fade had run. The weighting below had nothing
       to weight: the words faded over a quarter second and the branches
       went from six to three between two frames, which is the snap.

       All of them, always. A row that has faded out weighs nothing and is
       skipped a few lines down, so the stack thins as the rows go and the
       three that remain slide up into the gap, on the same clock. */
    const open = "i:not(.win)";
    const alts = [...t.querySelectorAll(".fan " + open)]
      .map(e => ({ b: box(e), p: +(e.dataset.p || 0), el: e,
                   w: (e.firstChild && e.firstChild.nodeValue || "").trim() }))
      .filter(a => a.b.h > 1)
      .sort((m, n) => m.b.y - n.b.y);
    return { b, wb, alts, top: +(t.dataset.top || 0),
             grow: t.dataset.grow === undefined ? 1 : +t.dataset.grow };
  });

  /* THE SPINE GROWS INTO ITS WORD.

     A segment used to appear whole the instant the word it ran to had
     settled, so a sentence being written was a rail flicking into
     existence a piece at a time, and the one thing a spine is for -- the
     sense of a single line being drawn through the answer from left to
     right -- was the thing the drawing of it destroyed. Each segment now
     reaches from the word behind it toward the word ahead, and arrives
     exactly as that word does.

     AND IT IS THE COLOUR OF THE WORDS IT JOINS. It was clay, running
     between words that are white, while the branches hanging below were
     grey: three colour schemes in one drawing, and the one accent in it
     was spent on the least surprising thing on the page -- that the
     sentence goes left to right. Every line here is white now, and what
     varies is weight and how much of it there is, both read off the same
     number. Colour is left to the alternates, where it means something:
     where that word sits in the space the cloud was drawn in. */
  /* OPAQUE LINES THAT LOOK TRANSLUCENT.

     These were white at a fraction of alpha, which is the obvious way to
     make a faint line and the wrong way to make a faint DRAWING: two
     translucent strokes crossing composite, so every place a corner met
     its trunk, or one branch passed another, came out brighter than
     either. The tree was a field of bright knots at exactly the junctions
     meant to be the quietest part of it.

     The grey is mixed by hand against the ground and painted at full
     alpha. The same tone appears, and crossing it with itself changes
     nothing, because an opaque stroke over an identical opaque stroke is
     that stroke. It also means the joins no longer have to be pixel
     perfect to look right, which is the only reason they ever did. The
     ground is the page's own colour, which is what is behind the
     paragraph in the glass and in the thread alike. */
  const G = 25;                      /* --page, #191919 */
  const ink = a => { const v = Math.round(G + (255 - G) * a);
    return "rgb(" + v + "," + v + "," + v + ")"; };
  /* ONE ALPHA FOR ALL OF IT, from the probability a line is carrying. The
     trunk, the corner and the spine all ask the same function, so where
     two of them meet they agree, and a line that carries more is brighter
     and thicker together rather than brighter on one rule and thicker on
     another. */
  const alph = TONE;
  const wid = pr => Math.max(.7, Math.min(4.6, pr * 10));
  /* THE SPINE HAS ITS OWN SCALE, AND IT IS CURVED.

     It was using the branch scale, which is linear and clamps at .46 --
     and a word the sentence actually took is almost never under half, so
     nearly every segment came out at the same maximum. The one number the
     spine exists to show was being thrown away at exactly the range it
     lives in.

     The spread that matters is between a word the model was sure of and
     one it only just preferred, which is the difference between .99 and
     .55, so the curve is squared: the gap between those two is more than
     four pixels now where linearly it would be one and a half. Low values
     collapse toward nothing, which costs nothing here, because a sentence
     is not made of words the model did not pick. */
  const spineW = pr => .7 + 5.8 * cl(pr) * cl(pr);
  /* THE DROPS GO DOWN FIRST, AND THE SPINE GOES OVER THEM.

     The trunk was drawn after the spine and it is darker than the spine,
     so every word had a dark bar cut through the rail running into it.
     The spine is the sentence; nothing in the drawing crosses it. */
  cols.forEach(c => {
    if(!c.alts.length) return;
    /* THE TRUNK AND ITS CORNERS ARE ONE DRAWING.

       They were two strokes in two greys at two unrelated alphas, ending
       and starting three pixels apart with round caps lapping over the
       gap: so the turn was usually brighter than the thing it turned off,
       the join was a visible lump, and at a wide trunk the corner came out
       of the SIDE of it rather than out of its end.

       The trunk carries whatever is still below it, so it steps narrower at
       every branch, and each corner leaves it at exactly that branch's own
       width. Butt caps, meeting on the centre line, with the corner's
       radius taken from the trunk's own half-width so it turns around the
       trunk rather than pinching off it. The numbers add up down the
       length of it: what goes in at the top is what leaves it sideways. */
    /* ONE BRANCH IS ONE STROKE, AT ONE WIDTH, THE WHOLE WAY.

       The drop carried the sum of everything still below it and the corner
       carried only its own share, so the vertical was ALWAYS wider than
       the turn leaving it -- necessarily, since a sum is bigger than any
       of its parts. There is no pair of numbers that makes that join line
       up, and the drop read as too thick at every word because it was:
       the eye reads the pair at the corner, not the stack as a whole.

       The subdivision was a true statement about the tree and the wrong
       thing to draw it with. A branch is now drawn as what it is on its
       own -- the drop down to it, the turn, and the run out to its word,
       at that branch's own weight and tone from end to end. The corner
       cannot be mismatched, because there are no longer two things at the
       corner. It is a single path and the junction has gone, rather than
       being made accurate.

       Nothing is lost in what it says: the odds were already in the width
       of each branch, and the stack still thins downward, because each
       branch is thinner than the one above it. What goes is only the claim
       that the drop is a bundle, which was costing every corner in the
       drawing to make.

       The segment above each branch starts at the one before it, so the
       drops still join end to end down the column and read as a trunk --
       a trunk that steps narrower at every branch it gives up. */
    /* AND THE HEAVIER BRANCH IS PAINTED LAST.

       The drops run down the same centre line and the one feeding a branch
       starts where the one above it ended, so they touch end to end. Drawn
       top down, each thin lower branch landed ON TOP of the thicker one
       above it, and what you saw at every step was a narrow line sitting
       over a wide one with the wide one's edges showing round it: the
       column looked like a stack of mismatched pieces rather than
       something tapering.

       Reversed, the thicker piece goes down after the thinner one and
       covers where they meet. The seam is inside the heavier line, which
       is the only place a seam can hide. */
    /* IT BRANCHES BEFORE THE WORD, NOT UNDER IT.

       The drop hung from the chosen word's own left edge and ran down from
       its underside, so the alternates read as belonging to it: a heading
       with a list indented beneath. That is backwards. The chosen word did
       not produce those options, it was picked from among them. They are
       siblings, and a sibling does not hang off a sibling.

       So the junction moves back into the gap before the word, onto the
       spine itself. What arrives at that point is the mass about to be
       divided. One share continues along the rail into the word the
       sentence took; the rest turns down the trunk, and each alternate
       leaves it at its own width until there is nothing left. The word on
       the line is now visibly one arm of the same fork as the words under
       it, which is what it is.

       AND THE WIDTHS ADD UP AGAIN. The old drawing gave every branch one
       width end to end, because a trunk carrying a sum is always wider than
       the turn leaving it and the pair never lined up at the corner. That
       was true while each branch had its own tone: two tones meeting at a
       corner show every pixel of the mismatch. One tone for the whole
       junction, painted opaque, has no corner to show -- a wider stroke and
       a narrower one in the same colour are one shape. So the trunk can
       carry the sum honestly and step down at each branch, and what goes in
       at the top is exactly what leaves it sideways.

       Colour is not lost by this. It was never saying anything here that
       the alternates' own words were not already saying in their own
       colour, which is where that word sits in the space the cloud was
       drawn in. */
    const prev = cols[cols.indexOf(c) - 1];
    const sameLine = prev && prev.wb.x < c.wb.x
                     && Math.abs(prev.wb.rail - c.wb.rail) < 2;
    const gapL = sameLine ? prev.wb.x + prev.wb.w + 2 : c.wb.x - 11;
    const jx = Math.round(Math.max(gapL + 1.5, c.wb.x - 8));
    const mass = c.alts.reduce((t, a) => t + a.p, 0);
    const tone = ink(alph(Math.min(1, mass + c.top)));
    X.strokeStyle = tone;
    X.lineCap = "butt"; X.lineJoin = "round";
    /* A RIVER, NOT A TAPERING PIPE.

       The trunk carried the whole remaining mass and each branch left it at
       its own much smaller width, so every corner was a wide line turning
       into a narrow one: the join had a step in it at every single branch,
       and the first branch, where the trunk is at its thickest and the arm
       is one share of it, was the worst.

       The band is the sum, and it is divided across its WIDTH rather than
       stepped down its length. The slice on the right is the first
       alternate's share and it peels off at the first row; what is left
       carries on down and the next slice peels off the new right edge, and
       so on, so the far left edge is the last alternate's share and runs
       all the way to the bottom. Every arm leaves at exactly the thickness
       of the slice it is made of, so there is no step at any corner, and
       the whole thing reads as one flow dividing rather than a pipe losing
       pressure.
       Each slice is one stroke of its own width, run down from the spine
       and turned right, so its vertical part and its arm are the same line
       and cannot disagree. */
    /* WEIGHTED BY HOW MUCH OF EACH BRANCH IS STILL THERE.

       The field opens on six and settles to three, and the drawing was
       taken from whichever rows existed on the frame it ran: six slices,
       then three, with no state in between. The words crossfade over a
       quarter of a second and the lines they belong to changed between one
       frame and the next, which is the snap.

       A branch that is half faded out is half there, so its slice is drawn
       half as wide. The trunk is the sum of its slices, so it thins by
       exactly as much as is leaving, and the band closes up as the rows go
       rather than jumping to its new width. Nothing is interpolated or
       invented: the opacity is read off the row itself. */
    const slices = c.alts.map(a => {
      const o = a.el ? parseFloat(getComputedStyle(a.el).opacity) : 1;
      const base = a.el ? (parseFloat(a.el.style.getPropertyValue("--o")) || .35) : .35;
      const k = cl(o / Math.max(.05, base * .92), 0, 1);
      return (isFinite(k) ? k : 1) < .04 ? 0 : Math.max(.8, wid(a.p) * (isFinite(k) ? k : 1));
    });
    let right = jx + slices.reduce((t, w) => t + w, 0) / 2;
    c.alts.forEach((a, i) => {
      const w = slices[i];
      if(w <= 0) return;             /* faded out: nothing left to draw */
      const cx = right - w / 2;
      const ry = a.b.y + a.b.h / 2;
      const r = Math.max(2.2, w * .5 + 1.8);
      /* drawn a hair wider than its share so neighbouring slices meet.
         Butted exactly, antialiasing leaves a seam down every join and the
         band reads as the four separate lines it is made of instead of one
         river. The step is still the true width, so the arms and the
         arithmetic are untouched; only the paint overlaps. */
      X.lineWidth = w + .9;
      X.beginPath();
      X.moveTo(cx, c.wb.rail);
      X.lineTo(cx, ry - r);
      X.quadraticCurveTo(cx, ry, cx + r, ry);
      X.lineTo(Math.max(cx + r + 2, a.b.x - 2), ry);
      X.stroke();
      right -= w;
    });
  });

  X.lineCap = "butt"; X.lineJoin = "round";
  for(let i = 1; i < cols.length; i++){
    const a = cols[i - 1], c = cols[i];
    const g = c.grow;
    if(g <= 0) continue;
    X.strokeStyle = ink(alph(c.top));
    X.lineWidth = spineW(c.top);
    const ay = a.wb.rail, cy = c.wb.rail;
    X.beginPath();
    if(c.wb.x > a.wb.x){
      const y = (ay + cy) / 2;
      const x0 = a.wb.x + a.wb.w + 2, x1 = c.wb.x - 2;
      X.moveTo(x0, y);
      X.lineTo(x0 + (x1 - x0) * g, y);
    }else{
      /* across a break it is one run in two pieces, so the growth is spent
         on the first piece and then the second, not on both at once */
      const x0 = a.wb.x + a.wb.w + 2, e0 = W - 2;
      const x1 = 2, e1 = c.wb.x - 2;
      const l0 = Math.max(1, e0 - x0), l1 = Math.max(1, e1 - x1);
      const run = (l0 + l1) * g;
      X.moveTo(x0, ay); X.lineTo(x0 + Math.min(run, l0), ay);
      if(run > l0){ X.moveTo(x1, cy); X.lineTo(x1 + (run - l0), cy); }
    }
    X.stroke();
  }

  /* the sentence starts on a line of its own, so the first junction has
     something to hang from rather than floating as a dash */
  if(cols.length && cols[0].grow > 0){
    const c0 = cols[0];
    X.strokeStyle = ink(alph(c0.top));
    X.lineWidth = spineW(c0.top);
    X.beginPath();
    X.moveTo(Math.max(1, c0.wb.x - STEM), c0.wb.rail);
    X.lineTo(c0.wb.x - 2, c0.wb.rail);
    X.stroke();
  }


  /* and each word's own share under it, flush with it, in the lane the
     tree draws it in: the two have to carry the same marks, not only the
     same lines */
  X.textAlign = "left"; X.textBaseline = "alphabetic";
  X.font = "9.5px " + (getComputedStyle(document.documentElement)
             .getPropertyValue("--mono") || "monospace");
  cols.forEach(c => {
    if(c.grow <= 0 || !c.alts.length) return;
    X.fillStyle = "#ffffff52";
    /* off the baseline, which is where the tree measures it from: the rail
       is the x-height and the two were four pixels apart */
    const base = c.wb.by - c.wb.h * .35;
    X.fillText(share(c.top), c.wb.x, base + PCT_DY);
  });
}

async function writeWords(p, caret, steps, my, rate){
  for(const step of steps){
    if(my !== token) return;
    const { tok, fan, word, wi, took, field } = buildTok(step);
    /* A real space between words, not just the padding that holds a field
       open. Padding alone spaces the line while it is being written and then
       has nothing to relax to, so the finished answer keeps animation gaps
       and its punctuation floats off on its own. */
    if(p.querySelector(".tok") && !/^[,.;:!?)\]'’]/.test(step.tok))
      p.insertBefore(document.createTextNode(" "), caret);
    else if(!p.querySelector(".tok")) tok.classList.add("first");
    p.insertBefore(tok, caret);
    /* into the word while its field is open, so the cursor sits at the point
       all the lines to the candidates start from */
    tok.appendChild(caret);
    growGlass(p);
    scroll();
    /* and the stack is lined up with the word now that there is a layout to
       measure: the same offset the settled trace uses, worked out the same
       way, so nothing moves sideways when the field resolves */
    {
      const tb = tok.getBoundingClientRect(), wb = word.getBoundingClientRect();
      const dx = Math.round(wb.left - (tb.left + tb.width / 2)) + 11;
      [...fan.children].forEach(r => r.style.setProperty("--x", dx + "px"));
    }
    /* and the spine sets off for it. The run is the whole time between the
       field opening and the word taking its place on the line, so the rail
       is still travelling while the candidates are up and lands with the
       one that wins: the line is drawn through the answer at the speed the
       answer is being decided, rather than catching up afterwards. */
    growSpine(p, tok, 315 * rate);

    const w = null;        /* the rails draw the open field now, see rails() */
    fan.classList.add("in");
    if(w) w.classList.add("in");
    await pause(80 * rate);
    if(my !== token) return;
    /* ONE PACE. It used to be a function of how uncertain the model was at
       this position: seventy milliseconds where it was sure, up to six
       hundred and eighty where it was not, so the dwell carried the same
       information the percentages carry. Nearly ten to one is too wide a
       range to read as pacing; it reads as the thing stalling on some words
       and not others, and the number above the word was already saying it.
       The field opens, the pulse crosses to the one taken, the word lands:
       the same beat every time, so what varies between words is what the
       words themselves are doing. */
    if(w) w.classList.add("chose");
    if(w && w.__pulse) w.__pulse();
    /* The pace of the writing. It was three hundred and thirty, which is
       about the speed of somebody reading aloud, and the step is not being
       read aloud: every word already carries its own field and its own
       light, so the eye has plenty without the clock being slow too. */
    await pause(235 * rate);
    if(my !== token) return;

    /* STRAIGHT DOWN, AND NOTHING SIDEWAYS.

       This put every row back on the token's centre, and the step after it
       put the keepers on the word's left edge again, so the whole field
       slid left to contract and then slid right to settle. Two horizontal
       moves that cancel each other, and the branch lines, which are drawn
       from the rows, went with them.

       The rows are built on the word's left edge and they end on the word's
       left edge. Keeping them there for the contraction leaves one thing
       changing: which rows are standing, and how far up. */
    const rows = [...fan.children];
    const win = rows[wi];
    const hx = (() => {
      const tb = tok.getBoundingClientRect(), wb = word.getBoundingClientRect();
      return Math.round(wb.left - (tb.left + tb.width / 2)) + 11;
    })();
    rows.forEach((row, i) => {
      row.style.setProperty("--cx", "0%");
      row.style.setProperty("--x", hx + "px");
      row.style.setProperty("--y", (REST_GAP + i * REST_ROW) + "px");
    });
    win.style.setProperty("--y", (-(tok.offsetHeight - 2)) + "px");
    /* the lines go when the words they point at go, or the moment between
       the field fading and the row settling is a spray of naked lines */
    if(w) w.classList.remove("in");
    /* THE SURVIVORS ARE NAMED BEFORE ANY OF IT, AND NEVER LET GO.

       .out sends every row but the winner to zero and .rest brings three of
       them back, so whatever order those two happen in there is a moment
       with five rows falling and nothing standing: five lines out, a hole,
       three lines in. Two animations with a gap between them, which is what
       reads as the snap no matter how carefully each half is eased.

       The three that stay are known the instant the winner is, so they are
       named here, before the field begins closing at all, and the CSS holds
       a named row through .out as well as .rest. What happens then is two
       rows fading while three hold their ground, which is one animation
       from the five-line state to the three-line state rather than two
       animations about it. */
    {
      const pre = [...fan.children];
      let kept = 0;
      pre.forEach((c, i) => {
        if(i === wi) return;
        if(kept >= KEEP_N) return;
        c.classList.add("keep");
        kept++;
      });
    }
    fan.classList.add("out");
    /* AND THE LINES START FOLLOWING HERE, NOT AT .rest.

       Filmed frame by frame: the option words vanish on the frame .out
       lands, and the five branch lines under them stay at full width for
       several frames afterwards, five empty brackets with nothing on them,
       before going all at once. The redraw loop was only started at .rest,
       so through the whole of the field closing the canvas was holding a
       drawing made before any of it happened. The weighting could not
       thin anything because nothing was being redrawn to thin.

       Started here, the lines lose weight on the same frames the words
       lose ink, because both are reading the same opacity. */
    {
      const t0 = performance.now();
      (function follow(){
        if(!p.isConnected || my !== token) return;
        rails(p);
        if(performance.now() - t0 < 900) requestAnimationFrame(follow);
      })();
    }

    /* The share used to rise off the word here and fade out. It was the only
       place the figure appeared, so it had to move to be seen, and several
       were in the air at once to make the line read as a run of decisions.
       Every word now keeps its share printed in the lane underneath it,
       where it stays and can be read at leisure, so the rising copy was a
       second answer to a question already answered -- and a moving one over
       a drawing whose whole point is that it holds still. */

    await pause(300 * rate);
    if(my !== token) return;
    tok.classList.add("set");
    p.appendChild(caret);          /* and back to the end of the line */
    await pause(40);
    /* MOVED AGAIN, TO BEFORE .out. (see the note at fan.classList.add("out")) */
    /* THE SURVIVORS ARE NAMED BEFORE THE STATE CHANGES.

       .rest sends every row to zero and .rest i.keep brings the keepers
       back up, and keep was being added several lines AFTER rest. So for
       a quarter of a second all five were falling, and only then did three
       of them climb again: five lines out, nothing, three lines in. Two
       animations with a hole between them, which is what reads as the snap
       however carefully each half is eased.

       Named first, a keeper matches .rest i.keep on the frame rest lands
       and never leaves its own opacity. What is left is two rows fading
       while three hold, which is one animation from the five-line state to
       the three-line state rather than two about it. */
    fan.classList.remove("in", "out");
    fan.classList.add("rest");
    /* AND THE LINES ARE REDRAWN WHILE IT HAPPENS.

       The rows crossfade and glide on CSS transitions, .26s for the ones
       leaving and .42s for the ones moving. The rails under them are canvas
       and have no transitions at all: they were drawn once at the start of
       that and once at the end, so the words moved smoothly over lines that
       had already jumped. Redrawn every frame for the length of the longer
       transition, the lines travel with the rows they belong to and thin
       out with the rows that are leaving, which is the whole of the fade
       the eye was missing. */
    {
      const t0 = performance.now();
      (function follow(){
        if(!p.isConnected || my !== token) return;
        rails(p);
        if(performance.now() - t0 < 760) requestAnimationFrame(follow);
      })();
    }
    /* THE WORD TAKEN DOES NOT STAY IN ITS OWN TRACE.

       It settled into the stack at its rank position, so the sentence said
       "heat" and the line under it said "heat" again, with the other two
       sharing the gap around it. The chosen word is already the thing you
       are reading: what hangs below it is what it was NOT. Dropping it also
       closes the stack up, so three alternatives are three rows rather than
       three rows with a hole somewhere in them. */
    /* LEFT-ALIGNED UNDER THE WORD, not centred on it.

       Centred, a stack of alternatives wider than its own word reached out
       past the word on both sides, so the word's left edge -- which is
       where the trunk has to hang from, because that is the one vertical
       the eye already has -- fell in the MIDDLE of the stack. The trunk
       came out drawn through the type.

       They start where the word starts, with room for the trunk and its
       corner in front of them, which is the geometry the branch view uses
       and the reason it reads as a list hanging off something. The offset
       is measured from the field's own anchor rather than assumed to be
       half the word: the first word of the answer takes all its padding on
       the right, so there the anchor is nowhere near the word's centre. */
    const tb0 = tok.getBoundingClientRect(), wb0 = word.getBoundingClientRect();
    const dx = Math.round(wb0.left - (tb0.left + tb0.width / 2)) + 11;
    let r = 0;
    /* the rows that go are the ones past the keep, and they go by fading
       where they stand rather than by sliding anywhere: they are already
       in the right column */
    rows.forEach((c, i) => {
      if(i === wi) return;
      if(r >= KEEP_N) return;
      c.classList.add("keep");
      c.style.setProperty("--cx", "0%");
      c.style.setProperty("--x", dx + "px");
      c.style.setProperty("--y", (REST_GAP + r * REST_ROW) + "px");
      c.dataset.rest = r;
      r++;
    });
    /* THE WORD TAKEN LANDS ON THE WORD.

       It travelled from its place in the stack to --x:0, and the stack had
       been given --cx:0% so that every row's LEFT edge lines up under the
       trunk. Left-aligned at the anchor means left-aligned at the middle
       of the token, so the row flew up to the token's centre, which for
       most words is left of where the word starts: it crossed the spine on
       the way and then jumped right as the real word took over from it.

       Its target is the word's own left edge, which is the stack's edge
       less the room the trunk was given. Nothing crosses anything and
       there is nothing left to jump: the row arrives exactly where the
       word it is becoming already is. */
    win.style.setProperty("--cx", "0%");
    /* FLUSH WITH THE WORD, NOT dx PAST IT.

       MEASURED, finally, instead of reasoned about. Over a whole run the
       row's left edge comes out at the token's centre plus --x, exactly,
       every time. So landing it on the word means --x = wordLeft - tokCentre,
       and the word is centred in its token, so that is minus half the word's
       own width and nothing else. Not a constant: it is 11px on a short word
       and 50 on a long one, which is why a constant left the long words
       sitting out over the rail coming in from behind them.

       offsetWidth, not the bounding box, because the word is mid-transform
       while this is set and the box would carry the scale with it. */
    win.style.setProperty("--x", (-word.offsetWidth / 2).toFixed(1) + "px");
    /* AND IT FLIES AS A WORD, NOT AS A WORD AND A FIGURE.

       Filmed frame by frame, the thing lying across the rail is not the
       word. The row carries the word AND its share, so a comma lands its
       own two characters correctly and then prints "98%" in clay along the
       next four centimetres of spine. Aligning the row's left edge was
       right and was never going to help, because what overhangs is on the
       other end of it.

       The share is in the lane under the word now and does not need
       carrying up the screen as well. The row sheds it at the moment it is
       sent, so what travels is the word, and the word is the width of the
       word. */
    const wsh = win.querySelector("s");
    if(wsh) wsh.style.display = "none";
    win.style.setProperty("--y", "0px");
    rails(p);
  }
}

/* ---------------------------------------------------------------------------
   The finished answer, reopened.

   Every word still carries the field it was chosen from. Once the sentence
   has settled they are out of the way, but they are the whole point, so
   moving a pointer or dragging a finger along the line swells the words back
   open around wherever you are: full at the word itself, less either side,
   gone two words out. The line opens its band once so the fields have
   somewhere to be, and the bulge travels along inside it.
--------------------------------------------------------------------------- */
function inspector(p){
  if(!p) return;
  /* Called again after every fork, and the paragraph is the same paragraph:
     attaching a second set of listeners to it would leave the first set
     holding a list of words that no longer exists. The word list is what
     gets replaced, not the wiring. */
  if(p.__ins){ p.__ins(); return; }
  let toks = [...p.querySelectorAll(".tok")];
  if(!toks.length) return;
  p.classList.add("ready");

  /* Offsets inside the paragraph, not viewport coordinates, so scrolling
     never invalidates them. Nothing in the finished text moves any more, so
     one measurement holds for the life of the paragraph. */
  let boxes = null;
  const measure = () => {
    const pr = p.getBoundingClientRect();
    boxes = toks.map(t => {
      const r = t.getBoundingClientRect();
      return { x:(r.left + r.right) / 2 - pr.left,
               y:(r.top + r.bottom) / 2 - pr.top,
               w:r.width, h:r.height };
    });
  };

  /* the bulge: full size under the pointer, falling away over two words
     either side, so the eye is led along the sentence rather than snapped to
     one word */
  const LENS = [1, .5, .22];
  const GROW = .13;
  /* and the way the displacement is handed back. Each word is pushed out by
     half its own growth plus all the growth between it and the focus, which
     is what keeps the gaps even; that total would otherwise shift the whole
     rest of the line sideways, and a word that has drifted is a word you
     aim at and miss. So it is walked back to nothing over the next three,
     compressing three gaps by a pixel or two each, which nobody sees. */
  const TAIL = [.6, .28, .1];

  let at = -1, pinned = -1;
  const apply = idx => {
    if(idx === at) return;
    at = idx;
    if(!boxes) measure();
    const grow = i => {
      const d = Math.abs(i - idx);
      return d > 2 ? 0 : boxes[i].w * GROW * LENS[d];
    };
    /* how far word i has to move to give the growth between it and the focus
       somewhere to go */
    const shove = i => {
      if(idx < 0 || i === idx) return 0;
      const dir = i < idx ? -1 : 1;
      let sum = grow(idx) / 2;
      for(let j = Math.min(i, idx) + 1; j < Math.max(i, idx); j++) sum += grow(j);
      const d = Math.abs(i - idx);
      if(d <= 2) return dir * (sum + grow(i) / 2);
      return dir * sum * (TAIL[d - 3] || 0);
    };
    toks.forEach((t, i) => {
      const d = idx < 0 ? 99 : Math.abs(i - idx);
      const lens = d > 2 ? 0 : LENS[d];
      t.style.setProperty("--lens", lens);
      t.style.setProperty("--push", shove(i).toFixed(2) + "px");
      t.style.setProperty("--hide", idx < 0 ? 0 : (.66 * (1 - lens)).toFixed(3));
      /* only one field at a time. Five overlapping fields were unreadable,
         and reading one is the whole point of stopping on a word. */
      t.style.setProperty("--mag", d === 0 ? 1 : 0);
      t.classList.toggle("at", d === 0);
      if(d !== 0) t.classList.remove("up");
    });
    p.classList.toggle("inspect", idx >= 0);
    if(idx >= 0) place(toks[idx]);
  };

  /* The panel hangs under its word, unless that would put it off the bottom
     of the thread, and it is centred on the word, unless that would put it
     past the edge of the column. Both are read from the laid-out panel rather
     than guessed from the word's position, because how big it is depends on
     how long the words inside it are. */
  const place = t => {
    const fan = t.querySelector(".fan");
    if(!fan) return;
    fan.style.setProperty("--nudge", "0px");
    t.classList.remove("up");
    requestAnimationFrame(() => {
      if(!t.classList.contains("at")) return;
      const view = document.getElementById("thread").getBoundingClientRect();
      let r = fan.getBoundingClientRect();
      if(r.bottom > view.bottom - 10 && r.height < t.getBoundingClientRect().top - view.top)
        t.classList.add("up");
      r = fan.getBoundingClientRect();
      const over = Math.max(0, r.right - (view.right - 12))
                 - Math.max(0, (view.left + 12) - r.left);
      if(over) fan.style.setProperty("--nudge", (-over).toFixed(1) + "px");
    });
  };

  /* Which word the pointer is on. A word owns the full height of its line and
     the gap to its neighbours, so there is nowhere along a line that answers
     with nothing: sliding never flickers through a dead spot. */
  const hit = (cx, cy) => {
    if(!boxes) measure();
    const pr = p.getBoundingClientRect();
    const x = cx - pr.left, y = cy - pr.top;
    if(x < -40 || y < -30 || x > pr.width + 40 || y > pr.height + 30) return -1;
    let best = -1, bd = Infinity;
    boxes.forEach((b, i) => {
      const dy = Math.abs(b.y - y);
      if(dy > b.h * .85) return;                       /* a different line */
      const dx = Math.max(0, Math.abs(b.x - x) - b.w / 2);
      const d = dx + dy * .25;
      if(d < bd){ bd = d; best = i; }
    });
    return bd < 90 ? best : -1;
  };

  /* Hovering follows the pointer. A click holds a word still so its field can
     actually be read, because a field that vanishes the moment you look away
     from the word cannot be read at all. Clicking it again lets go. */
  /* The panel hangs over whatever is below the word, so a pointer moving down
     into it to read it would otherwise land on the words behind and take the
     panel away mid-sentence. Inside its own panel, nothing changes. */
  const inPanel = () => {
    if(at < 0) return null;
    const f = toks[at].querySelector(".fan");
    return f ? f.getBoundingClientRect() : null;
  };
  const onPanel = (x, y) => {
    const r = inPanel();
    return !!r && x >= r.left - 6 && x <= r.right + 6
               && y >= r.top - 4 && y <= r.bottom + 6;
  };
  const hover = (x, y) => {
    if(onPanel(x, y)) return;
    /* Holding a word open does not freeze the paragraph: the pointer goes on
       working, and off every other word it falls back to the one being held.
       Only one is ever open, so a second click moves the hold rather than
       adding to it. */
    const i = hit(x, y);
    apply(i < 0 ? pinned : i);
  };
  /* CLICKING A WORD OPENS THE GLASS ON IT.

     It used to pin the word so its panel stayed put, which is a way of
     making one field readable and not a way of reading the sentence. The
     panel is still what a pointer moving along the line gets: a look at the
     word under it, free, no commitment. A click is the other gesture, and it
     asks the bigger question -- what else could this sentence have been --
     so it gets the bigger answer: the doors open and the whole tree is in
     there, every word's field at once, with the ones that have a recorded
     continuation ready to be taken.

     Which is also the rule the rest of the piece runs on. Nothing that is
     more than the finished text is shown in the thread; it is shown through
     the glass. The sentence shut that glass over itself when it was done,
     and editing it opens the same glass back up. */
  const pin = (x, y) => {
    const i = hit(x, y);
    if(i < 0){ pinned = -1; apply(-1); return; }
    pinned = -1; apply(-1);
    openBranchView(p, i);
  };

  /* A POINTER IN THE OPEN PANEL IS REACHING FOR A ROW IN IT.

     The panel hangs below the word, outside every token's box, so moving
     down into it put the pointer over nothing the hit test recognises: the
     word was dropped, the panel it was reaching for shut, and the reach
     failed. Whether it failed depended on whether the word had been clicked
     first, since a pinned word survives, which is why it came and went.

     The same rule a finger has had all along, now that a mouse has it too.
     And the same for leaving the paragraph: the panel can hang past the
     bottom of the last line, so stepping onto it there is leaving p without
     leaving the thing p is showing. */
  p.addEventListener("pointermove", e => {
    if(e.pointerType === "touch") return;
    if(at >= 0 && onPanel(e.clientX, e.clientY)) return;
    hover(e.clientX, e.clientY);
  });
  p.addEventListener("pointerleave", e => {
    if(at >= 0 && e && onPanel(e.clientX, e.clientY)) return;
    apply(pinned);
  });
  p.addEventListener("click", e => pin(e.clientX, e.clientY));

  /* On a finger there is no hover, so the drag IS the gesture: the bulge
     tracks the finger, and where it is lifted is where it stays. */
  let slid = false;
  /* A finger landing in the open panel is reaching for a row in it, not for
     whatever word the panel happens to be lying on top of. Without this the
     touch picked the word behind, the panel moved out from under the finger,
     and the tap arrived nowhere: on a phone the panel was unusable. */
  p.addEventListener("touchstart", e => {
    const t = e.touches[0]; if(!t) return;
    if(onPanel(t.clientX, t.clientY)) return;
    slid = false; pinned = -1; measure(); apply(hit(t.clientX, t.clientY));
  }, { passive:true });
  p.addEventListener("touchmove", e => {
    const t = e.touches[0]; if(!t) return;
    if(onPanel(t.clientX, t.clientY)) return;
    slid = true; apply(hit(t.clientX, t.clientY));
  }, { passive:true });
  p.addEventListener("touchend", () => { pinned = at; }, { passive:true });

  /* letting go of it: anywhere else, or escape */
  addEventListener("pointerdown", e => {
    if(pinned >= 0 && !p.contains(e.target)){ pinned = -1; apply(-1); }
  }, true);
  addEventListener("keydown", e => {
    if(e.key === "Escape" && at >= 0){ pinned = -1; apply(-1); }
  });
  addEventListener("resize", () => { boxes = null; });

  /* ---- the roads not taken, from inside the panel ----
     A row is a branch. Hovering one dims everything the sentence said after
     that word and lays the other sentence out underneath it, so both paths
     are there at once and neither has to be remembered. Taking one rewrites
     the tail. Letting go puts it back, because a tree you have to tidy up
     after is not one anybody explores. */
  const rowsOf = t => [...t.querySelectorAll(".fan i")];
  let ghost = null;
  const clearGhost = () => {
    p.classList.remove("ghosting");
    toks.forEach(t => t.classList.remove("doomed"));
    if(ghost){ ghost.remove(); ghost = null; }
  };
  /* AND IT DOES NOT SHOW YOU WHERE THAT BRANCH GOES.

     It used to lay the other sentence out underneath the panel, which was
     a nice thing to be able to see and the wrong thing to show here. The
     whole point of taking a branch is watching the prediction happen: the
     word lands, the next one is chosen from what that word made likely,
     and the sentence arrives a word at a time with the reasons visible. A
     reader who has already read the finished sentence in a grey paragraph
     below the menu is not watching that, they are waiting for it to catch
     up with something they know.

     What stays is the dimming of everything after the hovered word, which
     is not a spoiler: it says this much of the sentence is about to be
     rewritten, without saying what into. */
  const markDoomed = k => {
    clearGhost();
    p.classList.add("ghosting");
    toks.forEach((t, i) => { if(i >= k) t.classList.add("doomed"); });
  };

  /* Which branch a row is, if there is one. A row is takeable when the file
     has a continuation recorded for it: the word taken has none, because it
     is the path you are already on, and neither has anything inside a branch,
     which is where the recording stops and the model would have to start. */
  const branchAt = (k, row) => {
    const d = BRANCH[p.__q];
    if(!d) return null;
    /* ANYWHERE STILL ON THE MODEL'S OWN PATH, even while a branch is taken.

       Taking one used to close the paragraph: the recording only knows what
       the model said next at each point of ITS answer, so once you are off
       that answer there is nothing recorded to go to, and the simplest way
       to say so was to refuse every row. But the words BEFORE the fork were
       never left: they are still the model's, still at their original index,
       and the recording still knows what else it nearly said at each of
       them. Refusing those too meant one branch per visit and a trip back
       through the way you came to try a second, which is the opposite of
       what this is for. A fork earlier in the sentence simply replaces the
       one that was taken, since everything after it was going to be
       rewritten anyway. */
    const fork = p.__forks.length ? p.__forks[0].at : Infinity;
    if(k >= fork) return null;
    const rows = d.at[String(k)];
    if(!rows) return null;
    const w = row.firstChild.nodeValue.trim();
    return rows.find(r => r.w === w) || null;
  };
  const origAt = k => {
    const b = p.__base;
    return b && b[k] ? b[k].tok : null;
  };

  p.addEventListener("pointerover", e => {
    const row = e.target.closest(".fan i");
    if(!row || at < 0) return;
    const k = at, br = branchAt(k, row);
    if(br) markDoomed(k);
    else clearGhost();
  });
  p.addEventListener("pointerout", e => {
    if(e.relatedTarget && p.contains(e.relatedTarget) &&
       e.relatedTarget.closest(".fan")) return;
    clearGhost();
  });
  /* THE PANEL SHOWS. IT DOES NOT CHOOSE.

     A row used to be takeable where it stood, which made two ways of doing
     the same thing and they did not behave the same. The panel is a few
     rows wide and gone when the pointer moves, so a branch taken from it
     was taken out of a glimpse: no sight of what the rest of the sentence
     was offering, no sight of what the branch would cost, and the answer
     rewritten underneath a panel that had already closed. It also had the
     thinner end of the plumbing -- the stale rails and the way back that
     stayed pointing at a word nobody had chosen were both found down this
     path and nowhere else, because this was the path the rest of the piece
     was not built around.

     So the gesture is split by what it means, not by where the pointer is.
     Hovering is looking: the field under the word, free, no commitment, and
     it costs nothing to run the pointer along the whole line reading them.
     Clicking is choosing, and choosing happens where you can see what the
     choice is: the doors open and the whole tree is in there. One way in,
     the same way every time, whichever word the pointer is on. */
  p.addEventListener("click", e => {
    const row = e.target.closest(".fan i");
    if(!row || at < 0) return;
    e.stopPropagation();
    clearGhost();
    openBranchView(p, at);
  }, true);

  /* every row the file can actually follow says so, quietly */
  const mark = () => {
    const d = BRANCH[p.__q];
    if(!d) return;
    /* the same rule branchAt uses, or the rows would be takeable without
       looking takeable: the dot beside a row is how anybody knows there is
       anywhere to go, and the stylesheet hangs the pointer off it too */
    const fork = p.__forks.length ? p.__forks[0].at : Infinity;
    toks.forEach((t, k) => {
      const can = k < fork && d.at[String(k)];
      rowsOf(t).forEach(r => {
        const w = r.firstChild.nodeValue.trim();
        r.classList.toggle("go", !!(can && can.some(x => x.w === w)));
        /* ONLY ON THE WORD THAT WAS CHANGED.

           It was set on every position whose model word was still in the
           list, which is most of them, so a sentence with one fork had
           back arrows scattered through words nobody had touched. There is
           one place the sentence stopped being the model's and one word
           that undoes it. Everywhere else the list is just the other words
           that were in reach. */
        r.classList.toggle("back",
          !!(p.__forks.length && k === p.__forks[0].at && w === origAt(k)));
      });
    });
  };
  /* what a fork hands back: the new words, nothing measured, nothing lit */
  p.__ins = () => {
    toks = [...p.querySelectorAll(".tok")];
    /* the words that survived a fork still carry whatever the lens last left
       on them, and a paragraph half dimmed by a pointer that has gone is not
       a paragraph anybody asked for */
    toks.forEach(t => {
      t.style.removeProperty("--lens");
      t.style.removeProperty("--hide");
      t.style.removeProperty("--push");
      t.classList.remove("at", "up", "doomed");
    });
    boxes = null; at = -1; pinned = -1;
    p.classList.remove("inspect");
    p.classList.add("ready");
    clearGhost(); mark();
  };
  if(BRANCH[p.__q]) mark(); else loadBranches(p.__q).then(mark);
}


/* ---------------------------------------------------------------------------
   THE BRANCH VIEW. The whole answer as a tree, behind the glass.

   The finished sentence carries every field it was chosen from, and until
   now the only way to see one was to put the pointer on a word and read the
   panel that opened under it: one word at a time, and the panel gone the
   moment you looked away. That is a magnifier, and what this step wants at
   the end is a map -- all of it at once, the way the writing drew it, so the
   shape of the whole decision is there to be read rather than assembled from
   fourteen separate looks.

   It opens behind the doors, because everything in this piece that is more
   than the finished text is behind the doors. The sentence closed the glass
   over itself when it was done; asking to edit it opens that same glass back
   up, the tree expands into the room, and taking a branch shuts it again.
   There is one rule for where the machinery lives and this follows it.

   What is takeable and what is only visible. The recording holds, for every
   word of every recorded answer, three alternatives AND the whole
   continuation the model wrote when it was forced down each of them: 435 of
   them across the five questions. Those are takeable. Every word's full
   field is eight deep, and the five without a recorded continuation are
   drawn too, because what the model nearly said is worth seeing whether or
   not this page can follow it -- but they are drawn as what they are, and
   the view says so in words rather than letting a reader find out by
   clicking something that does nothing. */
/* ONE GEOMETRY, AND THE SENTENCE OWNS IT.

   The two drawings were never going to agree, because they were two
   layouts. The writing animation lays the sentence out in the browser --
   15px type in a column of replyColW(), alternates at 12.5px on 15px rows
   starting 5px under the token, three of them. The tree laid itself out on
   a canvas -- 14px type across the whole pane, alternates at 11.5px mono on
   16px rows, six of them, and every word spread far enough apart to fit its
   own alternates side by side. Different font, different size, different
   column, different spacing, different count, different word positions.
   Every round of "it moved" was that, and no amount of nudging the pane was
   ever going to close it.

   So these numbers are the sentence's, read off the same CSS the paragraph
   uses, and the tree is laid out with them: natural word spacing, so the
   words land where the sentence puts them, and the alternates crowd each
   other horizontally exactly as they do while it writes. The edit view is
   the animation stopped, not a diagram of it.

   drop is the distance from a word's baseline down to the middle of its
   first alternate. The token's line box is 1.3 of the type, its baseline
   sits about .95 of the type below its top, so its bottom edge is .35 below
   the baseline; then REST_GAP to the field and half a row to the middle of
   the first one. */
const TREE = {
  row: REST_ROW,                 /* --row, the settled spacing */
  maxk: KEEP_N,                  /* and the same three */
  alt: 11,                       /* the indent a branch turns in at */
  get drop(){
    const fs = parseFloat(getComputedStyle(document.body).fontSize) || 15;
    return fs * .35 + REST_GAP + REST_ROW / 2;
  },
  head: 24, gap: 13
};

function treeCols(X, steps, forks, W, ox){
  const cs = getComputedStyle(document.body);
  const sans = cs.fontFamily;
  const mono = getComputedStyle(document.documentElement)
                 .getPropertyValue("--mono") || "monospace";
  /* the paragraph's own type, not a smaller bolder stand-in for it */
  const FS = parseFloat(cs.fontSize) || 15;
  const SP = FS + "px " + sans, AL = "12.5px " + sans, SH = "9.5px " + mono;
  const X0 = ox || 0;
  X.font = SP;
  const SPACE = X.measureText(" ").width;
  const cols = steps.map((st, k) => {
    const word = (st.tok || "").trim() || "·";
    X.font = SP;
    const ww = X.measureText(word).width;
    const ranked = (st.cands || []).slice().sort((a, b) => b.p - a.p);
    const taken = (forks && forks[k]) || [];
    const tw = new Set(taken.map(b => b.w));
    /* the takeable ones first, then the rest of the field, so what you can
       actually do is at the top of the stack rather than scattered down it */
    /* AND WITH THE MODEL HERE, ALL OF THEM CAN BE TAKEN.

       go is the recorded branch, and an alternate without one was drawn and
       could not be clicked: five questions have their forks captured a
       single ply deep, so a second fork off a first opened a diagram whose
       every option led nowhere. The recording is not the limit, it is the
       part that was free. The model is in the page already for custom
       questions and can answer "and then what" for the cost of one
       continuation, paid when somebody asks rather than for everyone in
       advance.

       A recorded branch is still preferred where there is one: it is the
       same words the piece has always shown, and it costs nothing. The rest
       are marked live and computed on the click. */
    const canLive = !!LIVE;
    const liveGo = c => canLive ? { live:true, w:c.w, p:c.p } : null;
    const alts = [];
    ranked.forEach(c => { if(c.w !== st.tok && tw.has(c.w))
      alts.push({ w:c.w, p:c.p, go:taken.find(b => b.w === c.w) || liveGo(c) }); });
    taken.forEach(b => { if(b.w !== st.tok && !alts.some(a => a.w === b.w))
      alts.push({ w:b.w, p:b.p, go:b }); });
    ranked.forEach(c => { if(c.w !== st.tok && !tw.has(c.w) && alts.length < TREE.maxk)
      alts.push({ w:c.w, p:c.p, go:liveGo(c) }); });
    const keep = alts.slice(0, TREE.maxk);
    let aw = 0;
    keep.forEach(a => {
      X.font = AL; const x1 = X.measureText(a.w.trim() || "·").width;
      X.font = SH; const x2 = X.measureText(share(a.p)).width;
      aw = Math.max(aw, x1 + 6 + x2);
    });
    return { word, k, wSpine:ww, w:Math.max(ww, aw + 15, 28),
             top: (st.cands || []).find(c => c.w === st.tok),
             alts:keep };
  });
  cols.forEach(c => { c.top = c.top ? c.top.p : 0; });
  /* THE SAME SLOT RULE THE ANIMATION PADS ITS TOKENS WITH.

     The drawing mode does not set the sentence tight: while it writes, every
     token carries left and right padding so its own stack has somewhere to
     sit, and the words are spread apart by exactly that. The contracted
     sentence in the thread is the tight one, and it is not what the edit
     view is a picture of. Matching the tight one was the wrong target --
     it made the labels truncate to two letters and a dot, which is the
     giveaway that the grid was wrong rather than the type.

     So the slot is measured here the way buildTok measures it, in the same
     ch units off the same rows: the widest of the kept alternates, counted
     as its clipped word plus its share at .88 of a character each plus the
     gap, against the word's own length, and half the difference as padding
     on each side. Same numbers, same rule, one layout -- and the words land
     where the animation leaves them. */
  X.font = SP;
  const CH = X.measureText("0").width;
  const clipw = w => w.length > MAX_CH ? w.slice(0, MAX_CH - 1) + "\u2026" : w;
  cols.forEach(c => {
    const sp = slotPx(c.word, c.alts, clipw);
    c.pad = Math.max(2, (sp.slot - sp.word) / 2);
    c.slotW = c.wSpine + c.pad * 2;
  });
  let x = X0, lines = [], cur = [];
  cols.forEach(c => {
    const adv = c.slotW + SPACE;
    if(x + adv > X0 + W && cur.length){ lines.push(cur); cur = []; x = X0; }
    /* c.x is the WORD's left edge inside its slot, which is what every
       other number in both drawings is measured from */
    c.slotX = x; c.x = x + c.pad; cur.push(c); x += adv;
  });
  if(cur.length) lines.push(cur);
  let y = TREE.head, ink = TREE.head;
  const drop = TREE.drop;
  lines.forEach(ln => {
    const deep = Math.max.apply(null, ln.map(c => c.alts.length));
    ln.forEach(c => { c.y = y; });
    /* where the last thing drawn on this line actually ends: the lowest
       alternate's row, plus enough of it for the type to sit in. H adds a
       whole empty row and the gap after it on top of that, so centring on
       H put the drawing high by half of what it was not using. */
    ink = y + drop + Math.max(0, deep - 1) * TREE.row + TREE.row * .42;
    y += drop + deep * TREE.row + TREE.gap;
  });
  cols.forEach((c, i) => {
    /* the room a stack has is the room to the next word on its own line,
       which at the sentence's spacing is usually less than the stack wants */
    const nx = cols[i + 1];
    const room = Math.max(
      c.slotW - TREE.alt + c.pad,
      (nx && nx.y === c.y ? nx.slotX : X0 + W) - c.x - TREE.alt);
    c.room = room;
    c.alts.forEach((a, j) => {
      a.bx = c.x + TREE.alt;
      a.by = c.y + drop + j * TREE.row;
      a.bw = room; a.bh = TREE.row;
    });
  });
  return { cols, H: y + 14, x0: X0, colW: W, inkBot: ink };
}

/* a label cut to the room it has, with the cut shown, so a crowded line
   truncates instead of overprinting its neighbour */
function treeFit(X, w, px){
  if(px < 12) return "";
  if(X.measureText(w).width <= px) return w;
  let t = w;
  while(t.length > 1 && X.measureText(t + "\u00b7").width > px) t = t.slice(0, -1);
  return t + "\u00b7";
}

function drawTree(X, L, W, H, atK, hotK, hotI){
  const cs = getComputedStyle(document.body);
  const sans = cs.fontFamily;
  const mono = getComputedStyle(document.documentElement)
                 .getPropertyValue("--mono") || "monospace";
  const FS = parseFloat(cs.fontSize) || 15;
  const SP = FS + "px " + sans, AL = "12.5px " + sans, SH = "9.5px " + mono;
  const ALB = "600 12.5px " + sans;        /* the one under the pointer */
  X.clearRect(0, 0, W, H);
  X.textBaseline = "alphabetic"; X.textAlign = "left";
  const cols = L.cols;
  /* SAME RULE AS THE WRITING DRAWS ITSELF BY: every line white, weight and
     brightness both off the probability it carries, and the colour spent
     only on the alternates, where it says where that word sits in the
     space the cloud was drawn in. The spine was clay here and the spine
     words were clay too, which made the answer look like a different kind
     of thing from the answer in the thread -- it is the same answer. */
  const G = 25;
  const ink = a => { const v = Math.round(G + (255 - G) * a);
    return "rgb(" + v + "," + v + "," + v + ")"; };
  const alph = TONE;
  const wid = pr => Math.max(.8, Math.min(6, pr * 12));
  /* squared, for the reason the writing's spine is: a word the sentence
     took is almost never under half, and a linear scale that clamps there
     flattens every segment to the same maximum */
  const spineW = pr => .8 + 6.4 * Math.min(1, Math.max(0, pr)) ** 2;
  /* THE DROPS GO DOWN FIRST, AND THE SPINE GOES OVER THEM.

     The junction was drawn after the spine, so every trunk came down
     ACROSS the rail it hangs from -- and the trunk is darker than the
     spine, so each word had a dark bar cut through the line running into
     it. The spine is the sentence and nothing in the drawing should cross
     it. Drops first, spine over them, words and labels last. */
  cols.forEach(c => {
    if(!c.alts.length) return;
    /* and the same here: one branch, one stroke, one width end to end, for
       the reason the writing's own rails are drawn that way. A drop
       carrying the sum of what is left is always wider than the turn
       leaving it, so that corner can never line up. */
    /* THE SAME FORK AS THE WRITING DRAWS.

       Junction back in the gap before the word, on the spine, with the
       mass divided there: the word the sentence took goes on along the
       rail, the rest turns down and each alternate leaves the trunk at its
       own width. One tone for the whole junction so a wide stroke and a
       narrow one in the same opaque colour are a single shape and the
       corner has nothing to mismatch. The two views have to agree, because
       this one is what the writing animation opens into. */
    const pi = cols.indexOf(c);
    const prev = pi > 0 ? cols[pi - 1] : null;
    const sameLine = prev && prev.x < c.x && prev.y === c.y;
    const gapL = sameLine ? prev.x + prev.wSpine + 3 : c.x - 13;
    const tx = Math.round(Math.max(gapL + 1.5, c.x - 9));
    const sy = c.y - 4;                 /* the spine's own seat */
    const mass = c.alts.reduce((t, a) => t + a.p, 0);
    /* a branch that leads to a recorded continuation is the live one, so
       the junction keeps the brighter tone when any of its arms is live */
    const live = c.alts.some(a => a.go);
    X.strokeStyle = ink(alph(Math.min(1, mass + c.top)) * (live ? 1 : .62));
    X.lineCap = "butt"; X.lineJoin = "round";
    /* AND IT TURNS A CORNER AGAIN.

       Squaring the junction off lost the one thing that made it read as a
       tree rather than a bar chart. The trunk stops short of each branch by
       the corner's radius and the branch itself carries the turn, so the
       curve is drawn at the branch's own width and the trunk's greater
       width covers where they meet. Same opaque tone throughout, so there
       is nothing at the join to line up. */
    const slices = c.alts.map(a => Math.max(.9, wid(a.p)));
    let right = tx + slices.reduce((t, w) => t + w, 0) / 2;
    c.alts.forEach((a, i) => {
      const w = slices[i], cx = right - w / 2;
      const ry = a.by;
      const r = Math.max(2.6, w * .5 + 2);
      X.lineWidth = w + .9;   /* overlap the neighbour; see rails() */
      X.beginPath();
      X.moveTo(cx, sy);
      X.lineTo(cx, ry - r);
      X.quadraticCurveTo(cx, ry, cx + r, ry);
      X.lineTo(Math.max(cx + r + 2, a.bx - 6), ry);
      X.stroke();
      right -= w;
    });
  });

  X.lineCap = "butt"; X.lineJoin = "round";
  for(let i = 1; i < cols.length; i++){
    const a = cols[i - 1], c = cols[i];
    X.strokeStyle = ink(alph(c.top));
    X.lineWidth = spineW(c.top);
    const ay = a.y - 4, cy = c.y - 4;
    X.beginPath();
    if(c.x > a.x){ X.moveTo(a.x + a.wSpine + 4, ay); X.lineTo(c.x - 4, cy); }
    else{ /* the column's own edges, not a padding constant that no longer
             exists. TREE.pad went when the layout moved into the reply's
             column, and an undefined in a lineTo is silently dropped: the
             run to the right margin vanished, the moveTo that should have
             restarted the path on the next line vanished with it, and what
             was left was one stroke from the end of one line straight down
             across the pane to the start of the next. */
          const R = L.x0 + L.colW, Ls = L.x0;
          X.moveTo(a.x + a.wSpine + 4, ay); X.lineTo(R + 6, ay);
          X.moveTo(Ls - 6, cy); X.lineTo(c.x - 4, cy); }
    X.stroke();
  }
  /* AND THE SENTENCE STARTS ON A LINE TOO.

     Every word after the first has a rail running into it from the word
     behind, and its junction hangs off that rail. The first word had no
     rail, so its junction hung off nothing: a white dash to the left of it
     and three more dashes beside its alternates, none of them joined to
     anything. The trunk is the start of the sentence and it needs a stub
     to start from, the same weight as the segment that would have run into
     it. */
  if(cols.length){
    const c0 = cols[0];
    X.strokeStyle = ink(alph(c0.top));
    X.lineWidth = spineW(c0.top);
    X.beginPath();
    X.moveTo(Math.max(2, c0.x - STEM), c0.y - 4);
    X.lineTo(c0.x - 4, c0.y - 4);
    X.stroke();
    /* THE WAY BACK, AT THE HEAD OF THE SPINE.

       Once a branch has been computed rather than recorded there is no
       obvious way out of it: the sentence on screen is the one every index
       is counted from, so the model's own answer is simply gone. It belongs
       where the sentence starts, before the first word, because that is
       what it means -- back to the beginning of this, not back one step.
       Drawn only when there is something to go back to. */
    if(L.back){
      const bx = Math.max(2, c0.x - STEM) - 13, by = c0.y - 4;
      L.backAt = [bx - 9, by - 9, 20, 18];
      X.strokeStyle = L.backHot ? "#d97757" : "#ffffff6a";
      X.lineWidth = 1.6; X.lineCap = "round"; X.lineJoin = "round";
      X.beginPath();
      X.moveTo(bx + 5, by - 5); X.lineTo(bx - 1, by); X.lineTo(bx + 5, by + 5);
      X.stroke();
      X.beginPath();
      X.moveTo(bx - 1, by); X.lineTo(bx + 8, by);
      X.stroke();
      X.lineCap = "butt";
    }
  }
  cols.forEach(c => {
    /* the word itself, on the spine, the colour it is in the thread. The
       one asked about carries a clay rule under it: one accent in the
       drawing, spent on the one thing a reader cannot work out for
       themselves, which is which word they clicked. */
    /* the word in hand is clay, rather than being white with a clay rule
       under it: a rule under a word is a second mark to read, and the
       thing it has to say is only "this one", which the word can say by
       itself in the one colour the rest of the drawing has given up */
    X.font = SP; X.fillStyle = c.k === atK ? "#d97757" : "#e9e5e2";
    X.fillText(c.word, c.x, c.y);
    /* THE SHARE SITS UNDER THE LINE IT IS ABOUT.

       It was set to the right of its word, on the spine's own level, so
       the rail ran straight through it: the thicker the line -- which is
       to say the more confident the step -- the more of its own number it
       covered. And it was in the wrong place anyway. The number is how
       likely THIS word was, which is what the segment arriving at it is as
       thick as, so it belongs on that segment: just under the rail, ending
       short of the word, reading as a label on the line rather than as
       something attached to the type. The first word has no segment coming
       into it and gets no label. */
    if(c.k > 0){
      /* under its word and flush with it. To the left is where the
         junction is now, and the two were printing over each other. */
      X.font = SH; X.fillStyle = "#ffffff52"; X.textAlign = "left";
      X.fillText(share(c.top), c.x, c.y + PCT_DY);
    }
    if(!c.alts.length) return;
    if(c.k === hotK && !L.__second) return;   /* it goes down last, on top */
    c.alts.forEach((a, i) => {
      const ry = a.by;
      /* HOVER LANDS IN THE TYPE, NOT IN A BOX BEHIND IT.

         A translucent panel under the word is a shape arriving to say
         something about a word, and this drawing has no other panels in
         it: the one under the pointer went from being a word to being a
         word in a container. The word answers in its own right instead --
         set bold, holding its colour, which is the one thing about it
         worth not disturbing -- and its share turns white, so the pair
         under the pointer is brighter and heavier than the pair above and
         below it and nothing has been added to the picture. */
      const hot = c.k === hotK && i === hotI && a.go;
      /* AND THE COLOUR IS HERE AND NOWHERE ELSE. Every alternative in this
         view has a measured position in the same attention head the cloud
         was drawn in, including the ones the recorded answer never
         reached: they were put there by projecting them through the frame
         that head was already using. */
      /* the weight changes and the colour does not. Lifting the lightness
         on hover washed the word toward white, which is the one thing
         about it worth leaving alone: its colour is where it sits in the
         space, and that does not change because a pointer is near it. */
      const ch = window.hueOf ? window.hueOf(a.w, a.go ? .70 : .52) : null;
      X.globalAlpha = a.go ? 1 : .5;
      X.fillStyle = ch || (a.go ? "#e6e6e6" : "#9a9a9a");
      X.font = hot ? ALB : AL;
      /* INSIDE ITS OWN COLUMN.

         At the sentence's own spacing a word is a word and a space from
         the next, and an alternate is usually wider than the word it
         stands under, so four stacks of them printed over each other. Each
         is cut to the room it has and the cut is shown. The spread-out
         layout that used to prevent this is what made the two drawings
         disagree about where every word was, which cost more. */
      /* THE ONE UNDER THE POINTER IS READ IN FULL.

         Matching the sentence's spacing is what makes the two drawings
         agree, and it leaves a stack about forty pixels of room: every
         label came out as two letters and a dot. Both things cannot be had
         at once with the alternates laid out under their words.

         So the drawing keeps the sentence's positions and spends the room
         where the reader is actually looking. The column under the pointer
         prints its labels at full length over its neighbours and is drawn
         last so it sits on top; every other column is cut to its own room.
         Nothing moves when the pointer does -- the lines, the stacks and
         the words stay exactly where they are -- only how much of each
         label is spelled out. */
      const room = (c.k === hotK ? Math.max(260, a.bw) : a.bw) - 4;
      const lab = treeFit(X, a.w.trim() || "\u00b7", room * .66);
      X.fillText(lab, a.bx - 2, ry + 3.5);
      const aw = X.measureText(lab).width;
      X.font = SH; X.fillStyle = hot ? "#ffffff" : "#ffffff42";
      const pw = X.measureText(share(a.p)).width;
      const fits = aw + 6 + pw <= room;
      if(fits) X.fillText(share(a.p), a.bx - 2 + aw + 6, ry + 3.5);
      /* what the row actually occupies, for the pointer to aim at */
      a.aw = fits ? aw + 6 + pw : aw;
      X.globalAlpha = 1;
    });
  });

  /* and the hot column again, over the top of its neighbours */
  if(hotK >= 0){
    L.__second = 1;
    cols.forEach(c => {
    /* the word itself, on the spine, the colour it is in the thread. The
       one asked about carries a clay rule under it: one accent in the
       drawing, spent on the one thing a reader cannot work out for
       themselves, which is which word they clicked. */
    /* the word in hand is clay, rather than being white with a clay rule
       under it: a rule under a word is a second mark to read, and the
       thing it has to say is only "this one", which the word can say by
       itself in the one colour the rest of the drawing has given up */
    X.font = SP; X.fillStyle = c.k === atK ? "#d97757" : "#e9e5e2";
    X.fillText(c.word, c.x, c.y);
    /* THE SHARE SITS UNDER THE LINE IT IS ABOUT.

       It was set to the right of its word, on the spine's own level, so
       the rail ran straight through it: the thicker the line -- which is
       to say the more confident the step -- the more of its own number it
       covered. And it was in the wrong place anyway. The number is how
       likely THIS word was, which is what the segment arriving at it is as
       thick as, so it belongs on that segment: just under the rail, ending
       short of the word, reading as a label on the line rather than as
       something attached to the type. The first word has no segment coming
       into it and gets no label. */
    if(c.k > 0){
      /* under its word and flush with it. To the left is where the
         junction is now, and the two were printing over each other. */
      X.font = SH; X.fillStyle = "#ffffff52"; X.textAlign = "left";
      X.fillText(share(c.top), c.x, c.y + PCT_DY);
    }
    if(!c.alts.length) return;
    if(c.k === hotK && !L.__second) return;   /* it goes down last, on top */
    c.alts.forEach((a, i) => {
      const ry = a.by;
      /* HOVER LANDS IN THE TYPE, NOT IN A BOX BEHIND IT.

         A translucent panel under the word is a shape arriving to say
         something about a word, and this drawing has no other panels in
         it: the one under the pointer went from being a word to being a
         word in a container. The word answers in its own right instead --
         set bold, holding its colour, which is the one thing about it
         worth not disturbing -- and its share turns white, so the pair
         under the pointer is brighter and heavier than the pair above and
         below it and nothing has been added to the picture. */
      const hot = c.k === hotK && i === hotI && a.go;
      /* AND THE COLOUR IS HERE AND NOWHERE ELSE. Every alternative in this
         view has a measured position in the same attention head the cloud
         was drawn in, including the ones the recorded answer never
         reached: they were put there by projecting them through the frame
         that head was already using. */
      /* the weight changes and the colour does not. Lifting the lightness
         on hover washed the word toward white, which is the one thing
         about it worth leaving alone: its colour is where it sits in the
         space, and that does not change because a pointer is near it. */
      const ch = window.hueOf ? window.hueOf(a.w, a.go ? .70 : .52) : null;
      X.globalAlpha = a.go ? 1 : .5;
      X.fillStyle = ch || (a.go ? "#e6e6e6" : "#9a9a9a");
      X.font = hot ? ALB : AL;
      /* INSIDE ITS OWN COLUMN.

         At the sentence's own spacing a word is a word and a space from
         the next, and an alternate is usually wider than the word it
         stands under, so four stacks of them printed over each other. Each
         is cut to the room it has and the cut is shown. The spread-out
         layout that used to prevent this is what made the two drawings
         disagree about where every word was, which cost more. */
      /* THE ONE UNDER THE POINTER IS READ IN FULL.

         Matching the sentence's spacing is what makes the two drawings
         agree, and it leaves a stack about forty pixels of room: every
         label came out as two letters and a dot. Both things cannot be had
         at once with the alternates laid out under their words.

         So the drawing keeps the sentence's positions and spends the room
         where the reader is actually looking. The column under the pointer
         prints its labels at full length over its neighbours and is drawn
         last so it sits on top; every other column is cut to its own room.
         Nothing moves when the pointer does -- the lines, the stacks and
         the words stay exactly where they are -- only how much of each
         label is spelled out. */
      const room = (c.k === hotK ? Math.max(260, a.bw) : a.bw) - 4;
      const lab = treeFit(X, a.w.trim() || "\u00b7", room * .66);
      X.fillText(lab, a.bx - 2, ry + 3.5);
      const aw = X.measureText(lab).width;
      X.font = SH; X.fillStyle = hot ? "#ffffff" : "#ffffff42";
      const pw = X.measureText(share(a.p)).width;
      const fits = aw + 6 + pw <= room;
      if(fits) X.fillText(share(a.p), a.bx - 2 + aw + 6, ry + 3.5);
      /* what the row actually occupies, for the pointer to aim at */
      a.aw = fits ? aw + 6 + pw : aw;
      X.globalAlpha = 1;
    });
  });
    L.__second = 0;
  }
}

function hitTree(L, x, y){
  if(L.backAt){
    const [bx, by, bw, bh] = L.backAt;
    if(x >= bx && x <= bx + bw && y >= by && y <= by + bh) return { back:true };
  }
  for(const c of L.cols)
    for(let i = 0; i < c.alts.length; i++){
      const a = c.alts[i];
      /* the row's own ink, not its column. bw is the room the slot reserves,
         which after the spacing fix is most of the way to the next word, so
         the target ran far past the end of the percentage and a pointer
         nowhere near a word was lighting one up. aw is measured when the
         label is drawn: the word, the gap and the share. */
      if(x >= a.bx - 8 && x <= a.bx + Math.max(34, a.aw || 0) + 6
         && y >= a.by - 11 && y <= a.by + 5)
        return { k:c.k, i, a };
    }
  return null;
}

/* OPENING THE GLASS BACK UP.

   The close was: the sentence comes to the surface, the light sweeps the
   pane, the panels shut over the line it is standing on, and the glass goes.
   This is that run backwards. A pane appears at no height with its seam on
   the sentence's own line, grows to the height the tree needs, and the two
   panels retract from that seam to uncover it.

   It is a second pane rather than the one the engine runs in. The engine's
   glass is a singleton holding two canvases and a WebGL context that cannot
   be cloned, it is parked between turns, and bringing it back around an old
   answer would mean unwinding every measurement the close made of where
   that answer was going to stand. This one is the same element with the
   same doors and the same stylesheet, holding one canvas of its own, and it
   can be built in front of any answer in the thread -- including an answer
   from four questions ago, which the engine's glass could never be. */
let TREEVIEW = null;

window.closeBranchView = closeBranchView;
/* THE EDIT VIEW IS PUT AWAY, NOT DEMOLISHED.

   The borrowed glass is the one the next run needs, so closing an edit
   means taking the edit's things off it and giving it its own height back,
   never removing it. One function, called from every path that ends an
   edit, so no path can forget half of it. */
function unglass(){
  const el = $("stage");
  if(!el) return;
  el.classList.remove("bglass", "seamed", "open", "sweep", "rev");
  el.style.removeProperty("--trayh");
  el.style.removeProperty("--seam");
  el.style.height = "";
  const cv = el.querySelector(".btree"); if(cv) cv.remove();
  const cap = el.querySelector(".bcap"); if(cap) cap.remove();
}

function closeBranchView(then){
  const v = TREEVIEW; if(!v) return Promise.resolve();
  TREEVIEW = null;
  return new Promise(r => {
    v.el.classList.add("sweep", "rev");
    setTimeout(() => v.el.classList.remove("open"), 150);
    setTimeout(() => {
      v.el.classList.remove("seamed");
      v.el.style.height = "0px";
      /* the paragraph comes back before the pane has finished shutting, so
         the line it is standing on is already there behind the panels as
         they meet on it */
      if(v.p) v.p.classList.remove("editing");
    }, 150);
    setTimeout(() => {
      unglass();
      if(!v.took && v.p){
        const bt = v.p.closest(".turn.bot");
        if(bt){ bt.classList.remove("writing"); bt.classList.add("spoken"); }
      }
      if(then) then();
      r();
    }, 820);
  });
}

/* THE REWRITE HAPPENS IN THE ROOM THAT IS ALREADY OPEN.

   The pane is standing open on the prediction step with the tree in it, and
   what a branch does is run that step again. So nothing closes and nothing
   is rebuilt: the tree fades out of the room, the paragraph goes into it at
   the seam the doors parted from, the words arrive, and the panels come
   back together over the finished line with the sheen across them, the same
   way they did the first time. The reader does one thing and sees one
   thing. */
async function forkInGlass(p, k, br){
  const v = TREEVIEW;
  if(!v){ takeFork(p, k, br); return; }
  const my = token;
  const pane = v.el, seam = v.seam;
  const host = p.parentNode;
  const bot = p.closest(".turn.bot");

  /* the drawing goes, the room stays */
  v.cv.style.transition = "opacity .42s ease";
  v.cv.style.opacity = "0";
  if(window.hudSay) window.hudSay("one word drawn from 49,152 candidates, "
    + "then the whole thing run again");
  await new Promise(r => setTimeout(r, 300));
  if(my !== token) return;

  /* the sentence comes back into the glass, seated on the line the doors
     opened from, so it is standing where its own words were */
  const toks0 = [...p.querySelectorAll(".tok")];
  const from0 = toks0[k];
  if(!from0){ closeBranchView(() => takeFork(p, k, br)); return; }
  /* and the seal comes off. .sealed is what takes the field out from
     under the closing doors, and it was only ever added, never removed,
     so a paragraph that had been through one close carried it forever:
     every rewrite after the first wrote its words with its fans set to
     display:none and its rails at zero. The branches were being built
     and drawn the whole time -- measured, 86 rows and 12,906 painted
     pixels -- under a rule that said do not show any of this. */
  p.classList.remove("editing", "inspect", "ready", "done", "sealed");
  markFork(p, null);
  revert(p, null);
  cutAfter(p, from0);
  /* a restore is not a fork: it is the sentence going back to being the
     model's own, so nothing in it is marked as having been changed */
  p.__forks = br.restore ? [] : [{ at:k, w:br.w, reply:br.reply }];
  const r0 = pane.getBoundingClientRect();
  p.classList.add("inglass");
  /* THE TWO STATES START IN THE SAME CORNER.

     The tree is laid out from TREE.pad in and TREE.head down, the same two
     numbers whatever you clicked. The rewrite was placed at the seam, which
     is the row of the word you clicked, and centred in the pane -- so
     reviewing a word on the first line put the diagram at the top left and
     rewriting a word on the third line put the sentence most of the way
     down and across. Same stage, same pane, two different origins, and the
     further down the sentence you worked the further apart they got. Which
     is the whole of the "it keeps getting more messed up": nothing was
     accumulating, the two origins just disagree more the lower you click.

     The rewrite now begins where the tree's own first row begins. The seam
     still decides where the panels part, because that is the line the word
     was standing on and that is worth keeping. Where the drawing sits is no
     longer the same question. */
  /* the rewrite stands in the tree's own column, at the tree's own first
     line, so the words it writes land on the words it replaced */
  const cw = Math.min(Math.round(r0.width), window.replyColW());
  const ox = Math.round((r0.width - cw) / 2);
  const oy = Math.round(TREE.head
    - parseFloat(getComputedStyle(document.body).fontSize || 15)
    + (v.restY || 0));
  p.style.left = ox + "px";
  p.style.width = cw + "px";
  p.style.top = oy + "px";
  p.__top0 = oy;
  pane.appendChild(p);
  v.cv.remove();

  const caret = el("span", "caret");
  p.appendChild(caret);
  await writeWords(p, caret, br.reply, my, .55);
  if(my !== token) return;
  caret.remove();
  settle(p);
  if(br.restore) markFork(p, null); else markFork(p, k, br.w);

  /* and the panels come back together over it */
  TREEVIEW = null;
  /* THE SAME CLOSE THE FIRST RUN USES. NOT ANOTHER ONE.

     Everything that has gone wrong with the edited close for days has been
     this path doing its own version of a thing that already exists and
     already works. It aimed its own seam, lifted its own answer, shut its
     own doors and handed the paragraph back itself, each a near-copy of
     collapse() a step out of time with the original -- which is exactly why
     the first run has been fine throughout and this one has not, and why
     every fix here had to be made twice and still drifted.

     Now that the edit borrows the one glass, there is nothing left that
     makes this close different from any other, so it is not a different
     close. The edit's own things come off the stage first: the tree, the
     caption, the bglass modifier and the per-element seam, so the doors
     fall back to the same --split on the root that collapse writes. Then
     collapse runs, the whole of it, the way it does at the end of a run.

     One seam, set once, by the code that has always set it correctly. */
  await new Promise(r => setTimeout(r, 480));
  if(my !== token) return;
  const tcv = pane.querySelector(".btree"); if(tcv) tcv.remove();
  const tcap = pane.querySelector(".bcap"); if(tcap) tcap.remove();
  /* bglass only. seamed is what lights the clay rule along the join, and
     the first run keeps it through its whole close -- taking it off here
     took the door edges off the edited close entirely, which is why there
     was suddenly no orange line at all rather than too many. */
  pane.classList.remove("bglass");
  pane.style.removeProperty("--seam");
  pane.style.removeProperty("--trayh");
  await collapse(pane, bot);
  if(my !== token) return;
  pane.style.height = "";
  inspector(p);
  actions(bot);
}

async function openBranchView(p, k){
  if(TREEVIEW) await closeBranchView();
  /* AND NOTHING FROM A PREVIOUS ROUND IS STILL IN THE ROOM.

     Each pane carries its own clay rule at its own seam, and a pane on its
     way out lives for another 620ms after the one replacing it is built.
     Click through two or three edits at a reader's pace and the panes
     overlap, so what closes is two or three clay lines at two or three
     different heights, each on its own clock. That is the "multiple orange
     door lines trying to close", and it is not one line misbehaving, it is
     several lines each behaving correctly.

     closeBranchView above only handles the pane this session knows about.
     Any other is a leftover, and a leftover has nothing left to say. */
  /* any paragraph still living inside the glass from a round that did not
     finish goes back to the thread before the glass is reused */
  document.querySelectorAll(".reply.inglass").forEach(q => {
    q.classList.remove("inglass");
    q.style.left = q.style.top = q.style.width = "";
    const g = q.closest(".stage");
    if(g && g.parentNode) g.parentNode.insertBefore(q, g);
  });
  unglass();
  const host = p.parentNode; if(!host) return;
  const d = BRANCH[p.__q];
  /* THE SENTENCE ON SCREEN, NOT THE ONE THAT WAS RECORDED.

     __base is the model's own answer and never changes, which is right: it
     is what every branch index is counted from. Once a fork has been taken
     the words after it are the branch's, so a tree built from __base drew a
     sentence the reader was no longer looking at. It is assembled the same
     way the paragraph was: the recorded steps up to the fork, then the
     branch's own. */
  const fork = (p.__forks && p.__forks.length) ? p.__forks[0] : null;
  const steps = fork && fork.reply
    ? p.__base.slice(0, fork.at).concat(fork.reply) : p.__base;
  if(!steps || !steps.length) return;
  /* AND WHERE IT CAN STILL GO.

     The recording knows what else the model nearly said at each point of
     ITS answer, and nothing at all about the inside of a branch: that is
     where the recording stops and the model would have to start. So every
     word BEFORE the fork is live -- it is still the model's, still at its
     original index, and taking one simply replaces the branch currently
     being shown -- and every word from the fork on is drawn without one.
     The same rule the panel has always used, said here in one place. */
  const stop = fork ? fork.at : Infinity;
  const forks = {};
  if(d && d.at) for(const j in d.at) if(+j < stop) forks[j] = d.at[j];

  /* WHERE THE WORD IS. Measured before anything moves, because everything
     after this is arranged so that this point on the screen does not. */
  const tokEl = p.querySelectorAll(".tok")[k];
  const wr = (tokEl || p).getBoundingClientRect();
  const keepY = wr.top + wr.height * .5;

  /* ONE GLASS. THE ONE THAT IS ALREADY THERE.

     This used to build a second pane, with a second pair of doors and a
     clay rule of its own, and slot it into the thread under the answer. So
     an edit put two glasses on screen: the finished run's tray, still
     sitting there with its seam lit, and a new one underneath it. Two sets
     of doors shutting on two different lines, two seams, two coordinate
     systems for the same drawing, and a close that was two panes resolving
     over each other. Every "why is it in a different place this time" came
     out of that, because the tree was being laid out in one box and the
     rewrite animated in the other.

     #stage is a singleton that gets claimed into whichever turn is current
     -- that is how the original run works, and the machinery for parting
     its doors, aiming its seam and sweeping its sheen is all there and
     already correct. The edit borrows it rather than building a rival.
     bglass stays as a modifier on it, so the styling that made the edit
     view read differently from a run still applies, to the same element.

     Which means there is now exactly one set of doors in the document and
     exactly one clay line, in every state. */
  const el = $("stage");
  if(!el) return;
  claim(el, p.closest(".turn.bot") || host);
  el.classList.add("bglass");
  el.style.setProperty("--trayh", "auto");
  let cv = el.querySelector(".btree");
  if(!cv){ cv = document.createElement("canvas"); cv.className = "btree";
           el.appendChild(cv); }
  let cap = el.querySelector(".bcap");
  if(!cap){ cap = document.createElement("div"); cap.className = "bcap";
            el.appendChild(cap); }
  /* ONE GLASS AT A TIME.

     The finished run leaves its tray in the thread: an empty pane, 380px
     tall, doors shut, with its clay seam lit at full strength. Opening an
     edit adds a second pane under it with a seam of its own, so there are
     two glasses, four doors and two orange lines on screen at once, and the
     close is two panes resolving over each other. That is the bunching up.

     The old tray is the one with nothing in it, so it stands down while the
     edit is open: its seam goes out and it stops answering to the sheen.
     Nothing is removed, so the thread keeps its shape and the tray comes
     back exactly as it was when the pane goes. */

  /* THE ROW ABOVE IT IS THE SAME ROW. A pane with doors, open on the
     prediction step, is not a different kind of thing from the pane the
     answer was written in, and it should not be wearing different
     furniture: the stepper comes back, the stage reads 4. Prediction, and
     the caption says what is behind the glass. Which is also where the
     note about what can be taken belongs -- beside the dots, with
     everything else that describes what you are looking at. */
  const bot0 = p.closest(".turn.bot");
  if(bot0){ bot0.classList.remove("spoken"); bot0.classList.add("writing"); }
  if(window.setStage) window.setStage(4, "Prediction");
  /* THE SENTENCE GOES BACK BEHIND THE GLASS, it does not get a panel put
     above it.

     It opened upward from the answer and left the answer sitting under it,
     dimmed, which read as a second thing arriving rather than as this thing
     opening -- and the word asked about, the one the whole view is about,
     ended up somewhere below the bottom edge. The tree already contains
     that sentence, every word of it, on the spine: showing the paragraph
     as well was showing it twice. It stands down while the glass is up and
     comes back when the glass goes, which is the same trade the close
     made in the other direction. */
  p.classList.add("editing");

  el.style.transition = "none";
  el.style.height = "0px";
  void el.offsetHeight;

  /* AND IN THE SAME COLUMN THE SENTENCE IS IN.

     The tree was laid out across the whole pane from 20px in. The sentence
     it is a picture of is laid out in a column of replyColW(), centred in
     that pane -- which on a wide window is three hundred pixels further in
     and half the width. So the same word was in two places depending on
     which of the two you were looking at, every line broke somewhere else,
     and the diagram appeared to jump every time one replaced the other.
     That is the whole of "it's moving all over the place": not the pane
     moving, the drawing inside it laid out on a different grid. */
  const PW = Math.max(280, Math.round(el.getBoundingClientRect().width));
  const CW = Math.min(PW, window.replyColW());
  const CX = Math.round((PW - CW) / 2);
  const W = PW;
  const X = cv.getContext("2d");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  X.setTransform(1, 0, 0, 1, 0, 0);
  const L = treeCols(X, steps, forks, CW, CX);
  /* there is a way back only once a branch has replaced the answer */
  L.back = !!(p.__hist && p.__hist.length);
  /* THE OPENING IS SIZED TO THE DRAWING, NOT TO THE CANVAS.

     L.H is the canvas: the layout's last line plus its own tail. The thing
     that wants framing is the ink, which starts at the top of the first
     line's type and ends under the last branch, so the glass is opened to
     the ink plus a margin, the same margin top and bottom. The column was
     already centred left and right; this is the other pair. */
  const FSQ = parseFloat(getComputedStyle(document.body).fontSize) || 15;
  const MARG = 24;
  const inkTop = TREE.head - FSQ;
  const inkBot = Math.max(inkTop + 20, L.inkBot || (L.H - 14));
  const inkH = inkBot - inkTop;
  const H = Math.max(140, Math.min(inkH + MARG * 2, Math.round(innerHeight * .74)));
  cv.width = Math.round(W * dpr); cv.height = Math.round(L.H * dpr);
  cv.style.width = W + "px"; cv.style.height = L.H + "px";
  X.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawTree(X, L, W, L.H, k, -1, -1);

  /* THE NOTE IS A CAPTION, NOT A FOOTER.

     Three lines of small type across the bottom of the pane, inside the
     doors, under the drawing: it read as part of the picture, it was the
     longest piece of prose anywhere in the piece, and it was sitting in
     the one place where everything else is measured rather than
     explained. The caption beside the dots is where the piece says what
     you are looking at, so it says this too, in a line. */
  const nGo = L.cols.reduce((t, c) => t + c.alts.filter(a => a.go).length, 0);
  cap.remove();
  const note = nGo
    ? "the bright words are recorded: take one and the rest of the answer "
      + "was written down. the dim ones it nearly said, with nothing after."
    : "nothing recorded past this answer.";
  if(window.hudSay) window.hudSay(note);

  /* THE SEAM IS THE LINE THE WORD IS ON.

     Not the middle of the pane and not its top: the clay rule comes up
     along the line that word is standing on, and the panels part from
     exactly there. That is what the close did in reverse -- it shut over
     the line the finished sentence had just been written on -- and it is
     the reason this reads as the same glass reopening rather than as a
     drawer. The tree is laid out so the word's own row in it falls on
     that line, so the sentence is uncovered where it already was and the
     rest of the answer grows away from it in both directions. */
  const at = L.cols[k] || L.cols[0];
  /* set on the pane, never on the root: the root's one belongs to the
     engine's glass, which is still standing behind all of this */
  const split = Math.round(Math.max(14, Math.min(H - 14, (at ? at.y : H / 2) - 5)));
  el.style.setProperty("--seam", split + "px");

  /* A PORTHOLE MOVING OVER A DEEPER LAYER.

     The drawing was pinned to the top of the glass, so where it ended up
     depended on which line you had clicked: edit a word on the first line
     and the tree sat jammed against the top door with the room all below
     it. Opening the doors and leaving it where it fell is not a window
     onto anything, it is a lid coming off a picture that happens to be
     under it.

     So the two are separated. The seam is still the line the word was
     standing on, and the panels still part from exactly there, because
     that is the continuity between the sentence and what is behind it.
     The drawing starts with that same row ON the seam -- so the word you
     clicked is at the join at the instant it opens -- and then travels, on
     the doors' own clock and curve, to sit centred in the opening with the
     same margin above it as below.

     What that reads as is the glass and the page moving together over
     something further back, which is what it is: the tree was never on the
     surface. The panels part, the layer behind slides into frame, and it
     comes to rest square in the window. A tree too tall to centre keeps
     the edited row in the middle of the porthole instead, since that is
     the part being looked at. */
  const rowY = at ? at.y : inkTop + inkH / 2;
  const fits = inkH <= H - MARG * 2;
  const restY = Math.round(fits ? (H - inkH) / 2 - inkTop : H / 2 - rowY);
  const startY = Math.round(split - rowY);
  cv.style.transition = "none";
  cv.style.transform = "translateY(" + startY + "px)";
  void cv.offsetHeight;

  /* the rule first, then the panels. One beat between them, so what opens
     the glass is plainly the line the word is on and not the pane itself. */
  el.style.transition = "";
  requestAnimationFrame(() => {
    el.style.height = H + "px";
    el.classList.add("sweep", "seamed");
    /* the same curve and the same duration the doors travel on, started
       with them, so the layer and the panels are one movement */
    cv.style.transition = "transform .62s cubic-bezier(.45,.04,.25,1)";
    setTimeout(() => {
      el.classList.add("open");
      cv.style.transform = "translateY(" + restY + "px)";
    }, 190);
    setTimeout(() => el.classList.remove("sweep"), 1150);
  });

  /* AND THE WORD STAYS WHERE IT WAS WHILE ALL OF THIS HAPPENS.

     The pane takes the sentence's place and then grows by however tall the
     tree is, almost all of it above the line in question, so left alone the
     word would be shoved down the screen -- or, for an answer partway up
     the thread, straight off the top of it. The thread is spent against
     the growth, frame by frame, to hold the seam at the exact point on the
     screen where the word was standing when it was clicked.

     A servo rather than one scroll at the end, for the same reason the
     close uses one: the height is on a transition, the tree's own line
     breaks depend on a width that is not final until it has been laid out,
     and the paragraph coming out of the flow moves everything under it. The
     only thing that is known is where the word has to stay, so that is the
     thing that is held, and the arithmetic is left to look after itself. */
  const th = $("thread");
  if(th){
    let n = 0;
    (function follow(){
      if(!el.isConnected) return;
      const eb = el.getBoundingClientRect();
      const seamNow = eb.top + split;
      const d = seamNow - keepY;
      if(Math.abs(d) > .5) th.scrollTop = Math.max(0, th.scrollTop + d);
      if(++n < 50) requestAnimationFrame(follow);
    })();
  }

  /* restY travels with the view: the drawing comes to rest translated down
     into the middle of the opening, and the rewrite that replaces it has to
     begin on the same line the tree's first row ended on. Without it the
     writing started at the untranslated origin and the sentence appeared to
     jump the moment the tree went. */
  TREEVIEW = { el, cv, L, p, k, seam: split, restY, took: false };

  let hotK = -1, hotI = -1;
  const at2 = e => {
    const r = cv.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  cv.addEventListener("pointermove", e => {
    const [x, y] = at2(e);
    const h = hitTree(L, x, y);
    const back = !!(h && h.back);
    const nk = h && h.a && h.a.go ? h.k : -1, ni = h && h.a && h.a.go ? h.i : -1;
    cv.style.cursor = (nk >= 0 || back) ? "pointer" : "default";
    if(nk !== hotK || ni !== hotI || back !== !!L.backHot){
      hotK = nk; hotI = ni; L.backHot = back;
      drawTree(X, L, W, L.H, k, hotK, hotI);
    }
  });
  cv.addEventListener("pointerleave", () => {
    if(hotK >= 0){ hotK = hotI = -1; drawTree(X, L, W, L.H, k, -1, -1); }
  });
  /* TAKING A BRANCH DOES NOT SHUT THE GLASS FIRST.

     It used to close the pane and then start the rewrite in the thread
     underneath, so the doors flew apart and away, the pane vanished, and
     the new sentence was typed out on the open page with no glass round it
     at all -- three things where the reader did one. The pane is already
     open on the prediction step and the rewrite IS the prediction step. So
     the tree fades, the sentence takes its place in the same room, the
     words arrive behind the same doors, and the doors close over the
     finished line at the end, which is the one shape this piece has for
     "something was worked out and here it is". */
  cv.addEventListener("click", e => {
    const [x, y] = at2(e);
    const h = hitTree(L, x, y);
    if(h && h.back){
      if(TREEVIEW) TREEVIEW.took = true;
      const base = p.__base, hist = p.__hist;
      if(backToOriginal(p) && base)
        forkInGlass(p, 0, { w:(p.__base[0] || {}).tok, reply:p.__base, restore:true });
      return;
    }
    if(!h || !h.a || !h.a.go) return;
    if(TREEVIEW) TREEVIEW.took = true;
    if(h.a.go.live){ runLive(p, h.k, h.a.go, steps); return; }
    forkInGlass(p, h.k, h.a.go);
  });
  addEventListener("keydown", function esc(ev){
    if(ev.key !== "Escape") return;
    removeEventListener("keydown", esc);
    closeBranchView();
  });
}

/* Take the fork: everything the sentence said after that word goes, and the
   other one writes itself in its place at twice the speed. The words before
   the fork are untouched, so the paragraph above it does not move. */
/* Everything from this word on, and the space that was holding it apart from
   the one before, which the rewrite puts back itself. */
function cutAfter(p, from){
  while(p.lastChild && p.lastChild !== from) p.lastChild.remove();
  from.remove();
  while(p.lastChild && p.lastChild.nodeType === 3 && !p.lastChild.nodeValue.trim())
    p.lastChild.remove();
}

/* ---- a branch the recording never had -------------------------------- */
/* ASKED FOR, THEN COMPUTED.

   The words of the sentence as it currently stands, up to the fork, plus
   the alternate, are handed back to the model as the start of its own
   answer, and it carries on from there. What comes back is the same shape
   the recording holds, so everything downstream of this -- the writing, the
   diagram, the next fork off this one -- cannot tell the two apart.

   __base is moved to the sentence being forked FROM rather than the model's
   original answer, because every index in the panel and the tray is counted
   off __base and the sentence on screen is what the reader is pointing at.
   The one that was there is pushed onto __hist, which is what the way back
   reads. */
async function runLive(p, k, go, steps){
  const my = token;
  const bot = p.closest(".turn.bot");
  if(!LIVE){ return; }
  if(window.hudSay)
    window.hudSay("running the model on from “" + (go.w || "").trim()
      + "” — one word at a time, same as before");
  if(window.setStage) window.setStage(4, "Prediction");
  const before = steps.slice(0, k);
  const prefix = before.map(x => x.tok).join("") + go.w;
  let reply = null;
  try{
    const cont = await LIVE.branch(p.__qtext || "", prefix, 64);
    if(my !== token) return;
    /* the alternate itself is the branch's first word, and its candidates
       are the ones already on screen: this is the distribution the reader
       just chose from, so it is shown rather than measured again */
    const head = { tok: go.w, p: go.p,
                   cands: (steps[k] && steps[k].cands) || [] };
    reply = [head].concat(cont || []);
  }catch(e){
    if(window.hudSay)
      window.hudSay("the model could not run that branch just now");
    return;
  }
  if(!reply || reply.length < 2){
    if(window.hudSay) window.hudSay("that branch ran out immediately");
    return;
  }
  p.__hist = p.__hist || [];
  p.__hist.push({ base: p.__base, forks: p.__forks || [] });
  p.__base = steps;
  forkInGlass(p, k, { w: go.w, reply });
}

/* ---- back to the sentence the model actually gave -------------------- */
function backToOriginal(p){
  if(!p.__hist || !p.__hist.length) return;
  const first = p.__hist[0];
  p.__hist = [];
  p.__base = first.base;
  p.__forks = [];
  return true;
}

async function takeFork(p, k, br){
  const my = token;
  const toks = [...p.querySelectorAll(".tok")];
  const from = toks[k];
  if(!from) return;
  p.classList.remove("inspect", "ready");
  /* flat first. cutAfter walks back from the paragraph's last child until it
     reaches the word being cut from, and once a previous branch has been
     wrapped for its underline that word is inside the wrapper rather than a
     child of the paragraph: the walk would never find it and would empty the
     paragraph instead. */
  markFork(p, null);
  /* and the old way back goes now, not when the new branch has finished
     arriving: it names a word that stopped being the fork the moment this
     one was chosen, and it sat there through the whole rewrite saying so */
  revert(p, null);
  cutAfter(p, from);
  p.__forks = [{ at:k, w:br.w, reply:br.reply }];
  const caret = el("span", "caret");
  p.appendChild(caret);
  p.classList.remove("done", "sealed");
  /* THE STEPPER COMES BACK WHILE A BRANCH IS BEING WRITTEN.

     .spoken is what puts the turn to bed: it hides the stepper and the
     caption and leaves the row to back and replay. Taking a branch runs the
     same word-by-word prediction the first answer ran, on the same clock,
     with the same caption describing it -- so for that stretch the turn is
     not asleep and should not be dressed as though it is. The stage reads
     4. Prediction, the dots turn, and the stepper can be used on it, which
     is the whole point of a step you are allowed to take twice.

     Back and replay stay out of the way meanwhile, because what they refer
     to does not exist until the sentence they would act on is finished. */
  const bot = p.closest(".turn.bot");
  if(bot){ bot.classList.remove("spoken", "quiet"); bot.classList.add("writing"); }
  if(window.setStage) window.setStage(4, "Prediction");
  await writeWords(p, caret, br.reply, my, .55);
  if(my !== token) return;
  caret.remove();
  if(bot){ bot.classList.remove("writing"); bot.classList.add("quiet", "spoken"); }
  settle(p);
  if(br.restore) markFork(p, null); else markFork(p, k, br.w);
  inspector(p);
  revert(p, k);
  scroll();
}

/* THE WAY BACK, SAID OUT LOUD.

   The model's own word is still a row in the forked word's field, so going
   back was always the same gesture as going: click it. Which is neat, and
   invisible. Nobody tries a second branch if leaving the first one looks
   like a dead end, and several branches quickly is the whole point -- so the
   way back is a control on the page, under the sentence it undoes, naming
   the word it returns to. */
/* THE BUTTON IS GONE. The word carries it now, see markFork. This stays as
   the one place that clears any button a previous version left standing. */
function revert(p, from){
  const host = p.parentNode;
  if(!host) return;
  const was = host.querySelector(".undo");
  if(was) was.remove();
  return;
  const b = document.createElement("button");
  b.className = "undo";
  /* UNDER THE WORD IT UNDOES. At the left margin it named a word that could
     be anywhere in the paragraph, so it said what it would do without
     saying where, and where is the one thing somebody needs: which word the
     sentence stopped being the model's at. Set to that word's own left
     edge, clamped so a fork near the end of a line is not pushed off the
     side. */
  /* FOLLOWED, not measured once.

     The word's left edge is not settled when the branch finishes arriving.
     The inspector rebuilds every field after the rewrite and the line
     reflows underneath, so a reading taken then had the word at a hundred
     and ninety-six and by the time anybody looked it was at four hundred
     and seventy-five. Two frames later was still wrong, because what the
     reflow waits on is not frames.

     So it follows the word until the word stops moving: a frame at a time
     for at most a second and a half, stopping early once the answer has
     held still for a few frames. The cost is a rectangle measured sixty
     times for about half a second, once, when somebody takes a branch. */
  let last = null, still = 0, until = performance.now() + 1500;
  const place = () => {
    if(!b.isConnected) return;
    const tk = p.querySelectorAll(".tok")[from];
    if(tk){
      const hb = host.getBoundingClientRect(), tb = tk.getBoundingClientRect();
      const x = Math.max(0, Math.min(Math.round(tb.left - hb.left),
                                     Math.round(hb.width - 66)));
      if(x === last){ still++; } else { still = 0; last = x; }
      b.style.marginLeft = x + "px";
    }
    if(still < 6 && performance.now() < until) requestAnimationFrame(place);
  };
  requestAnimationFrame(place);
  /* THE RETURN ARROW, TURNED A QUARTER. The enter key's mark goes down and
     then left; turned clockwise it goes left and then up, which is the
     shape of this: back along the sentence, then out of the branch. It no
     longer names the word either -- it sits under the word, which says
     which one it means better than repeating it does, and a button whose
     label changes length was also a button that moved. */
  b.innerHTML = '<svg viewBox="0 0 14 14" aria-hidden="true">'
    + '<path d="M12.2 10.6H5.9a1.9 1.9 0 0 1-1.9-1.9V5.2" fill="none" '
    + 'stroke="currentColor" stroke-width="1.35" stroke-linecap="round" '
    + 'stroke-linejoin="round"/>'
    + '<path d="M4 1.7 6.9 5.3H1.1Z" fill="currentColor" stroke="none"/></svg>'
    + '<span>back</span>';
  b.onclick = () => { unFork(p, from); };
  host.insertBefore(b, p.nextSibling);
}

/* THE MARK IS THE OPTION'S OWN DOT, MOVED INTO THE SENTENCE.

   Two marks were tried over this and both were the same mistake: a rule and
   then a wash, each of them a decoration laid over a run of words. A run of
   words in this paragraph is not a stable thing to lay anything over. Every
   token here scales about its own centre when the pointer reaches it, which
   is the magnifier and the point of the magnifier, so a line drawn along
   their shared baseline comes apart and a box drawn around them breathes.
   There is no third decoration that survives it.

   There is also no need for one. The field under a word already draws a
   coloured dot beside every row it offers, in that word's own hue, and that
   dot is what was clicked. Bringing it into the sentence at the fork says
   which option this is, in the colour it was chosen in, in one glyph that
   belongs to no run and is scaled by nothing. The eye that picked a pink
   dot out of a menu finds a pink dot standing where the sentence turned,
   directly above the arrow that undoes it.

   And it marks the right thing. The underline and the wash both tried to
   say "all of this is yours", which needs a length and is why they needed
   a run. What actually happened is a single event at a single word: here
   is where the sentence left the model's path. A point, marked at a point. */
/* THE WORD YOU PUT THERE KEEPS THE COLOUR IT HAD.

   A mark beside the word, and a button under the paragraph naming it, were
   both ways of saying "the sentence stopped being the model's here" with
   something other than the sentence. The word can say it itself. It was
   chosen out of the tree, where it was drawn in the colour of its own place
   in the space the cloud is built from, and it keeps that colour when it
   lands in the line: one word in the answer is not white, and that is
   where you went in.

   It is a standing signpost rather than an event, which is what was wrong
   with the button. A button says "undo" and then has to decide when to
   stop saying it. A coloured word is simply true for as long as the
   sentence has that word in it, and the way back is where the way forward
   was: hover it, and the model's own word is in the list with an arrow
   beside it. */
function markFork(p, from, word){
  p.querySelectorAll(".pip").forEach(n => n.remove());
  p.querySelectorAll(".tok.forked").forEach(t => {
    t.classList.remove("forked");
    const w = t.querySelector(".word");
    if(w) w.style.color = "";
  });
  if(from == null) return;
  const toks = [...p.querySelectorAll(".tok")];
  const t = toks[from];
  if(!t) return;
  const w = t.querySelector(".word");
  const hue = (word && window.hueOf) ? window.hueOf(word, .70) : null;
  t.classList.add("forked");
  if(w && hue) w.style.color = hue;
}

/* And back. The model's own word is still a row in that word's field, so
   going back is the same gesture as going: no second idea to learn. */
async function unFork(p, k){
  const my = token;
  const rest = p.__base.slice(k);
  const toks = [...p.querySelectorAll(".tok")];
  const from = toks[k];
  if(!from || !rest.length) return;
  p.classList.remove("inspect", "ready");
  markFork(p, null);
  /* and the way back goes before the rewriting starts, not after it. Going
     back is the one case where it is certainly wrong to still be there: it
     names the fork it is in the middle of undoing. */
  revert(p, null);
  cutAfter(p, from);
  p.__forks = [];
  const caret = el("span", "caret");
  p.appendChild(caret);
  p.classList.remove("done", "sealed");
  await writeWords(p, caret, rest, my, .45);
  if(my !== token) return;
  caret.remove();
  settle(p);
  markFork(p, null);
  revert(p, null);
  inspector(p);
  scroll();
}

function actions(t){
  if(t.querySelector(".acts")) return;
  const a = document.createElement("div");
  a.className = "acts";
  /* THE SAME TWO CONTROLS, NOT TWO NEW ONES.

     These were pills: a border, a fill on hover, a word inside, the pair of
     them sitting under the answer at the weight of a call to action. They
     are neither. They do what the steering above was doing a second earlier
     -- back a step, run it again -- and drawing them as something else said
     the opposite, that these are decisions to make about the answer rather
     than the same two moves still being available. The eye went to them
     before it went to the sentence they were under.

     So they are the steering, still. Same class, same round target, same
     glyph at the same size, same hairline-less quiet until the pointer is on
     one. The words go: they were only ever naming glyphs that had just
     spent a whole sequence unlabelled, and they go into the label the
     pointer and a screen reader get instead. */
  const mk = (key, label) => {
    const b = document.createElement("button");
    b.dataset.a = key;
    b.className = "trb";
    b.title = label;
    b.setAttribute("aria-label", label);
    a.appendChild(b); return b;
  };
  /* The transport steered the sequence, which by now has finished and gone.
     Replay is the only thing left that means anything here, and it is drawn
     as the same control wearing a name: the glyph in its round target, the
     hairline that a control standing on its own needs in order to read as
     one at all. */
  /* Stepping back is the other thing that still means something here, and it
     is the transport's own move: the sequence has finished and handed the
     caret to the page, so the page asks the question again with the step to
     stop on already set. It keeps the glyph and the side it had up there, to
     the left of the thing that plays, because that is where it was a moment
     ago and the controls are the same controls. */
  mk("back", "Step back").innerHTML =
    '<svg viewBox="0 0 13 13" aria-hidden="true">'
    + '<path d="M10.2 2.5 4.6 6.5l5.6 4Z"/>'
    + '<rect x="2.6" y="2.5" width="1.7" height="8" rx=".7"/>'
    + '</svg>';
  mk("replay", "Replay").innerHTML =
    '<svg viewBox="0 0 13 13" aria-hidden="true">'
    + '<path d="M6.5 1.7a4.8 4.8 0 1 0 4.6 6.1l-1.6-.4A3.15 3.15 0 1 1 6.5 3.3'
    + 'c.85 0 1.63.34 2.2.88L7.1 5.8h4.2V1.6L9.86 3.04A4.78 4.78 0 0 0 6.5 1.7Z"/>'
    + '</svg>';
  a.querySelector('[data-a="back"]').onclick = () => {
    const n = window.stepCount ? window.stepCount() : 5;
    rerun(Math.max(1, n - 1), t);
  };
  /* Replay runs this message again in place, rather than asking the question
     over: asking makes another turn, and a thread that grew a copy of itself
     every time somebody pressed Replay was never what the button said. */
  a.querySelector('[data-a="replay"]').onclick = () => { rerun(0, t); };
  /* ABOVE THE ANSWER, IN THE ROW THE TRANSPORT HAD.

     They went underneath, the way a chat puts copy and retry there, and
     that was the wrong read twice over. These are not things to do about an
     answer, they are the last two moves of the steering that was running a
     second earlier, and the steering was above. Arriving below meant the
     eye had to find them somewhere new, and it meant a block of controls
     appearing at the bottom of a sentence that had just finished settling
     into place.

     Put where the transport was, the change reads as what it is: five
     controls becoming two, in the same row, at the same size. Nothing is
     added under the sentence, so nothing below the sentence moves. */
  /* INTO THE ROW THE STEERING WAS IN.

     Not above the answer and not below it: the same row, so five controls
     becoming two is a filtering of something already on screen rather than
     a new object appearing somewhere else. The row belongs to the turn,
     unlike the transport itself, so each answer keeps its own working pair
     once the next question has taken the steering away.

     That row has been holding the stepper all along, so putting these in it
     usually changes nothing about its height. Usually is not always, and
     the one thing this sequence may not do is move the sentence: measured
     before and after, and whatever it cost comes off the margin the answer
     carries out of the glass. */
  const rep = t.querySelector(".reply");
  const row = t.querySelector(".who .wrow");
  if(!row){ if(rep) t.insertBefore(a, rep); else t.appendChild(a); return; }
  const y0 = rep && rep.isConnected ? rep.getBoundingClientRect().top : null;
  row.appendChild(a);
  if(y0 === null) return;
  const d = rep.getBoundingClientRect().top - y0;
  if(Math.abs(d) > .5){
    const m = parseFloat(rep.style.marginTop) || 0;
    const tr0 = rep.style.transition;
    rep.style.transition = "none";
    rep.style.marginTop = (m - d) + "px";
    rep.__gap = m - d;
    void rep.offsetHeight;
    rep.style.transition = tr0;
  }
}

/* ---- composer ----
   The sheet is the same panel the words open into, and reads the same way:
   a choice on the left, what it costs on the right. The recorded questions
   cost nothing, so they say nothing; the one that costs a download says so
   in the only unit that matters. */
function chips(){
  const all = RECORDED.map(g => g.prompt)
    .concat(SUGGEST.filter(s => !findSeed(s)));
  all.forEach(text => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.className = "ask";
    const sp = document.createElement("span"); sp.textContent = text;
    b.appendChild(sp);
    /* TYPED IN, NOT SENT. Picking one used to run it, which skipped the
       only moment that makes the thing read as a chat: a question sitting
       in the bar with the cursor after it, waiting to be sent. The field is
       read-only until the model is here, so this is also the only way text
       gets into it for most visitors, and the return key does the rest. */
    b.onclick = () => { closeSheet(); typeIn(text); };
    li.appendChild(b); $("chips").appendChild(li);
  });
  $("ownsize").textContent = MB + " MB";
  setGate();
  $("own").onclick = () => {
    if(okToLoad || cached){ closeSheet(); $("msg").focus(); return; }
    offer();
  };
  /* and the sheet is told what is already on the disk, once the disk has
     been asked. It is a quarter of a gigabyte in a place nobody would think
     to look for it, so saying where it is is the least of it: there is also
     a way to take it back out, which is the part that makes the first part
     worth saying. */
  /* the two marks the row can wear: what it costs to get, and what it is
     for once you have it */
  const mark = $("own").querySelector("svg");
  const ARROW = mark ? mark.innerHTML : "";
  const BEAM = '<path d="M8 3.3v9.4M5.7 3.3h4.6M5.7 12.7h4.6" '
    + 'stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>';
  weighIn().then(({ cached: have, bytes }) => {
    if(!have) return;
    $("ownsize").textContent = "ready";
    if(mark){ mark.innerHTML = BEAM; $("own").classList.add("have"); }
    setGate();
    const li = document.createElement("li");
    li.className = "stored";
    const mb = bytes ? Math.round(bytes / 1048576) : MB;
    const say_ = () => { li.innerHTML =
      "<em>" + mb + " MB in this browser, for this site alone. "
      + "Nothing was sent anywhere.</em>"; };
    say_();
    const b = document.createElement("button");
    b.textContent = "Remove it";
    let armed = false;
    b.onclick = async () => {
      if(!armed){ armed = true; b.textContent = "Remove " + mb + " MB?"; return; }
      b.disabled = true; b.textContent = "Removing";
      await dropWeights();
      LIVE = null; loading = null; okToLoad = false;
      $("ownsize").textContent = MB + " MB";
      /* and it costs something again, so it says so again */
      if(mark){ mark.innerHTML = ARROW; $("own").classList.remove("have"); }
      setGate();
      li.innerHTML = "<em>Removed. Asking anything of your own will fetch it "
        + "again.</em>";
    };
    li.appendChild(b);
    $("chips").parentNode.insertBefore(li, $("own").nextSibling);
  });
}

/* The one decision the page puts to anybody, asked where it comes up rather
   than after they have typed something and had it refused. */
async function offer(){
  const sheet = $("sheet").firstElementChild;
  const keep = [...sheet.children];
  keep.forEach(c => { c.style.display = "none"; });
  const yes = await gate(sheet, "", true);
  keep.forEach(c => { c.style.display = ""; });
  if(yes){
    closeSheet();
    $("msg").focus();
  }
}
function submit(){
  const v = $("msg").value.trim().slice(0, MAXQ);
  if(!v) return;
  $("msg").value = ""; $("send").disabled = true;
  closeSheet(); $("msg").blur();
  ask(v);
}
/* Until the model is here there is nothing to type into: the five recorded
   questions are the only things the page can answer, and a box that raises a
   keyboard and shoves the whole screen up to let somebody write a question it
   will then refuse is a box that lied. Read-only keeps the keyboard down on a
   phone and the caret away on a desktop, while the box still takes focus, so
   reaching for it still opens the list and the keyboard arrives at the moment
   typing starts meaning something. */
function setGate(){
  /* ALREADY ON THE DISK COUNTS AS OPEN. The gate is there to stop somebody
     typing a question that would silently spend 270 MB of their bandwidth.
     Once the weights are in this browser there is no bandwidth left to
     spend, so the gate has nothing to guard: it was still shutting the field
     and still offering to "add the model" next to a row saying ready, which
     is the same nonsense as the download arrow that used to sit beside it.
     The row's own handler has always treated cached as open; this is the
     rest of the page catching up with it. */
  const shut = !okToLoad && !LIVE && !cached;
  const m = $("msg");
  m.readOnly = shut;
  /* short enough to survive a phone: the sheet opening above it says what
     adding the model costs, which is the half that needs the room */
  /* AND IT ASKS FOR THE KIND OF QUESTION THE PIECE CAN SHOW.
     Not a restriction, a hint. A 360M model answers "what is the capital of
     France" in six words and ends its turn, correctly, and six words is a
     thin thing to have built all this scaffolding around. It cannot be
     argued out of that either: told to answer in two or three sentences it
     gives the same six words, and forced past its own stop token it starts
     confabulating -- "Paris is not a capital, but it is a city often
     referred to as the capital" -- which would be manufacturing length and
     would make a liar of the claim that nothing here is illustrated. What
     can be changed is what gets asked. Why and how questions have somewhere
     to go. */
  m.placeholder = shut ? "Pick a question, or add the model"
                       : "Ask why or how something works";
  bar.classList.toggle("gated", shut);
}

/* The sheet is shown when somebody reaches for the box, not before. A press
   inside it has to survive the blur that the press itself causes, so a
   pointer going down on the sheet holds it open until the click lands. */
const bar = document.querySelector(".bar");
const openChips = v => bar.classList.toggle("open", v);
const closeSheet = () => { openChips(false); chipHold = false; };
let chipHold = false;
$("sheet").addEventListener("pointerdown", () => { chipHold = true; });
/* ---- A QUESTION, TYPED IN ----

   Picking one used to fill the field in a single frame, which is a form
   being populated. The thing this page is pretending to be is a chat, and
   in a chat the question arrives a letter at a time because somebody is
   putting it there. It costs a second and reads as an intention rather
   than as a state.

   Unevenly, because evenly is a teleprinter: a few milliseconds of jitter
   per letter and a beat before the first one. A second press interrupts
   the first, so holding down the list and picking twice does not end up
   typing two questions into each other. */
let typer = 0, selfType = false, typing = false, queuedEnter = false;
function typeIn(text){
  const m = $("msg"), mine = ++typer;
  selfType = true;
  m.focus();
  selfType = false;
  m.value = "";
  m.dispatchEvent(new Event("input"));
  typing = true; queuedEnter = false;
  const step = () => {
    if(mine !== typer || !m.isConnected){ typing = false; return; }
    m.value = text.slice(0, m.value.length + 1);
    m.dispatchEvent(new Event("input"));
    try{ m.setSelectionRange(m.value.length, m.value.length); }catch{}
    if(m.value.length < text.length){ setTimeout(step, 16 + Math.random() * 30); return; }
    /* AND AN ENTER THAT ARRIVED EARLY IS HONOURED HERE, NOT DISCARDED.

       Pressing return before the letters had finished landing submitted
       whatever was in the field at that instant, which is half of one of
       the offered questions and therefore not one of them. The page quite
       correctly concluded it had never seen that string before, and asked
       for 270MB to go and answer it. Nobody types a question of their own
       by interrupting a question being typed for them, so there is only one
       thing an early return can mean: send this, I have read it. */
    typing = false;
    if(queuedEnter){ queuedEnter = false; submit(); }
  };
  setTimeout(step, 110);
}

/* and the list goes when one is picked, instead of coming straight back.
   Focusing the field is what opens the list, so the act of putting the
   question into the field was reopening the list it had just been picked
   from, and it took a click somewhere else to get rid of it. */
$("msg").addEventListener("focus", () => { if(!selfType) openChips(true); });
$("msg").addEventListener("blur", () => setTimeout(() => {
  if(!chipHold) openChips(false);
  chipHold = false;
}, 60));
addEventListener("pointerdown", e => {
  if(!bar.contains(e.target)) closeSheet();
}, true);

$("msg").addEventListener("keydown", e => {
  if(e.key !== "Enter") return;
  /* it waits for the sentence to finish writing itself; see typeIn */
  if(typing){ e.preventDefault(); queuedEnter = true; return; }
  submit();
});
$("msg").addEventListener("input", () => {
  const m = $("msg"), n = m.value.length;
  $("send").disabled = !m.value.trim();
  /* the countdown appears three quarters of the way along, so that the point
     at which the field stops taking letters is something you watched coming
     rather than something that happened to you */
  const l = $("left");
  if(l){
    const room = MAXQ - n;
    l.textContent = room;
    l.classList.toggle("on", n > MAXQ * .72);
    l.classList.toggle("full", room <= 0);
  }
});
/* THE BUTTON WAITS TOO.

   Return was taught to wait for the sentence to finish writing itself and
   the button beside it was not, so the same half-written question went
   straight through on a click and was met with an offer to download 270MB
   to answer a string nobody had ever asked. One way in, one rule. */
$("send").onclick = () => {
  if(typing){ queuedEnter = true; return; }
  submit();
};

/* ---------------------------------------------------------------------------
   Capture mode:  …/into-the-network/?capture

   The recorded questions have to be computed somewhere with the weights, and
   the only machine in this project that can reach them is whichever browser
   is reading this page. So it captures them itself: run each question once,
   and hand back a seeds.js to commit. Questions already recorded are kept
   untouched, because a capture made offline carries real embedding-matrix
   neighbourhoods and this one cannot.
--------------------------------------------------------------------------- */
/* The words a question should arrive with, by the rule the page uses now. A
   recorded question whose words do not match this was captured under an older
   rule, which is how "What is a prime number?" reached the screen as four
   words. Checking rather than assuming means a change to how words are found
   re-records exactly the questions it affects and leaves the rest alone. An
   offline capture carries neighbourhoods a browser cannot compute, so not
   overwriting one needlessly is worth the check. */
const typedWords = t => (t.match(/[A-Za-z][A-Za-z'-]*/g) || []).map(w => w.toLowerCase());
const stale = g => typedWords(g.prompt).join(" ") !== g.q.map(x => x.w.toLowerCase()).join(" ");

async function captureAll(){
  /* ?capture        fills in what is missing, and anything now out of date
     ?capture=all    records everything again, whatever its state */
  const all = /capture=all/.test(location.search);
  const want = RECORDED.map(g => g.prompt).concat(SUGGEST.filter(s => !findSeed(s)));
  const keep = new Map();
  if(!all) RECORDED.forEach(g => { if(!stale(g)) keep.set(norm(g.prompt), g); });
  const todo = want.filter(t => !keep.has(norm(t)));
  const t = turn("bot");
  who(t, "capture mode");
  if(!todo.length){ say(t, "Everything is already recorded."); return; }
  const old = todo.filter(x => RECORDED.some(g => norm(g.prompt) === norm(x)));
  const note = say(t, "About to capture " + todo.length + " question"
    + (todo.length === 1 ? "" : "s")
    + (old.length ? ", " + old.length + " of them recorded already but out of date" : "")
    + ". Keeping " + keep.size + " as they are. A few minutes; leave this tab open.");
  if(!okToLoad && !(await gate(t, ""))) return;
  const done = new Map();
  try{
    const m = await provider(msg => note.textContent = "Getting the model, " + msg + ".");
    for(const q of todo){
      note.textContent = "Capturing: " + q;
      const a = await m.associate(q);
      const steps = await m.generate(q, undefined, (st, all) => {
        note.textContent = "Capturing: " + q + "  (" + all.length + " words)";
      });
      done.set(norm(q), { prompt:q, q:a.q, emerge:m.concepts(steps, a.q.map(x => x.w)),
                 reply:m.toReply(steps), said:m.sayWhat(steps), from:"browser" });
      say(t, "\u2713 " + q + "\n   " + m.sayWhat(steps));
    }
  }catch(e){ note.textContent = "Stopped: " + e.message; return; }
  /* rebuilt in the order the chips are in, not the order they were captured */
  const out = want.map(t => done.get(norm(t)) || keep.get(norm(t))).filter(Boolean);
  const js = "window.SEEDS=" + JSON.stringify(out) + ";\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([js], { type:"text/javascript" }));
  a.download = "seeds.js";
  a.textContent = "Download seeds.js  (" + out.length + " questions, "
                + Math.round(js.length / 1024) + "KB)";
  a.style.cssText = "color:var(--clay);display:inline-block;margin-top:12px";
  t.appendChild(a);
  note.textContent = "Done. Commit this over build/into-the-network/seeds.js "
    + "and rebuild.";
  scroll();
}

chips();
if(location.search.includes("capture")) captureAll();
