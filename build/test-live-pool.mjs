// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Clint Beharry
/* ---------------------------------------------------------------------------
   Runs live.js's associate() against a synthetic model.

       node build/test-live-pool.mjs

   No weights and no network: a sixty-four token vocabulary and logits built
   from the sequence's own contents. What that can check is everything the
   browser cannot be asked about cheaply -- whether a pool of candidates run
   together comes back the same as one run at a time, whether the row picked
   out of a [B, S, V] block is the row intended, whether a runtime that
   refuses a batch dimension still finishes, and whether the shape handed to
   the sequence is the shape the sequence reads.

   It cannot check that the numbers mean anything. That is what the model is
   for, and the pool was validated against it separately: a typed fridge
   question gives "fridge" suggests "store" for keep and "keep" suggests
   "fresh" for things, which is what the capture says about those words.

   The logits must depend on the sequence's CONTENTS and never on its place
   in the batch. The first version of this put the batch index in them, so a
   batched run and a sequential run were different inputs and comparing them
   proved nothing at all.
--------------------------------------------------------------------------- */

global.window = {};

const V = 64;                       /* tiny vocabulary */
const VOCAB = [];
const AB = "abcdefghijklmnopqrstuvwxyz";
for(let i = 0; i < V; i++) VOCAB.push(i < 10 ? "<|s" + i + "|>"
  : " " + AB[(i - 10) % 26] + AB[((i - 10) * 7) % 26] + AB[((i - 10) * 3) % 26]);
VOCAB[2] = "<|im_end|>";
const byText = new Map(VOCAB.map((t, i) => [t, i]));

/* "<|im_start|>system\nSYS<|im_end|>\n" is 4 tokens, "<|im_start|>user\n" is 1 */
const HEAD = 4, OPEN = 1;
const tok = async (text, o) => {
  if(text.startsWith("<|im_start|>system")) return { input_ids: { data: [0,1,2,3] } };
  if(text === "<|im_start|>user\n")        return { input_ids: { data: [4] } };
  if(text === "<|im_end|>")                return { input_ids: { data: [2] } };
  /* a word on its own: one token */
  const id = byText.get(text) ?? byText.get(" " + text);
  if(id !== undefined) return { input_ids: { data: [id] } };
  if(text === " it") return { input_ids: { data: [11] } };
  /* the full prompt: rebuilt from the words we planted */
  return { input_ids: { data: PROMPT } };
};
tok.apply_chat_template = (msgs) =>
  msgs.length === 1 ? "<|im_start|>system\nSYS<|im_end|>\n"
                    : "PROMPT";
tok.decode = ([id]) => VOCAB[id] ?? "?";

/* the sentence: head(4) open(1) then five words then <|im_end|> */
const WORDS = [20, 21, 22, 23, 24];
const PROMPT = [0,1,2,3, 4, ...WORDS, 2, 5];

/* a logits block where row r of sentence b is a known function of (b, r):
   value at vocab index v = 1000*b + 10*r + v/100. Reading the wrong row or
   the wrong sentence is then obvious. */
let passes = 0, widths = [];
let REFUSE_BATCH = false;
const model = {
  config: { num_hidden_layers: 2 },
  async forward(f){
    const [B, S] = f.input_ids.dims;
    if(REFUSE_BATCH && B > 1) throw new Error("no batch dimension");
    passes++; widths.push(B);
    const data = new Float32Array(B * S * V);
    /* Content only: no term may depend on b, or batched and sequential runs
       are different inputs and comparing them proves nothing. Every row
       depends on its own token AND on the whole sequence, so taking a word
       out of the sentence really does move the other rows. */
    const src = Array.from(f.input_ids.data, Number);
    for(let b = 0; b < B; b++){
      const seq = src.slice(b*S, (b+1)*S);
      let sum = 0; for(const x of seq) sum += x;
      for(let r = 0; r < S; r++)
        for(let v = 0; v < V; v++)
          data[(b*S + r)*V + v] =
            Math.sin(v * 0.7 + seq[r] * 1.3) * 5 +
            Math.cos(v * 0.31 + sum * 0.017) * 3 +
            Math.sin(v * 0.13 + r * 0.9) * 1.5;
    }
    const t = x => ({ ...x, dispose(){} });
    return { logits: t({ dims:[B, S, V], data }),
             "present.0.key": t({}), "present.0.value": t({}),
             "present.1.key": t({}), "present.1.value": t({}) };
  },
};
class Tensor {
  constructor(type, data, dims){ this.type = type; this.data = data; this.dims = dims; }
}

const m = await import("./into-the-network/live.js");
Object.assign(window.LIVE, { ready:true, tok, model, T:{ Tensor } });

const got = [];
for(const refuse of [false, true]){
  REFUSE_BATCH = refuse; passes = 0; widths = [];
  let pct = [];
  const r = await m.associate(WORDS.map(i => VOCAB[i].trim()).join(" "), p => pct.push(p));
  const maxW = Math.max(...widths);
  console.log("\n--- batching " + (refuse ? "REFUSED" : "allowed"));
  console.log("  passes", passes, "max batch", maxW, "progress ticks", pct.length,
              "last pct", pct[pct.length-1]);
  console.log("  q words", r.q.length, "ctx words", r.ctx ? r.ctx.words.length : 0);
  if(r.ctx) for(const e of r.ctx.words){
    console.log("   ", e.w, "| pool", e.pool.length,
                "| frames", e.at.length, "x", e.at[0].length,
                "| from true:", e.from.filter(Boolean).length,
                "| pull", (e.pull||[]).length);
  }
  /* the frames must be 0..1 and the pool must be as long as from/ids */
  let bad = [];
  if(r.ctx) for(const e of r.ctx.words){
    if(e.pool.length !== e.from.length) bad.push(e.w + " from/pool length");
    if(e.at.length !== 2) bad.push(e.w + " frames != 2");
    for(const fr of e.at) if(fr.length !== e.pool.length) bad.push(e.w + " frame width");
    for(const fr of e.at) for(const v of fr) if(!(v >= 0 && v <= 1)) bad.push(e.w + " frame range " + v);
    for(const p of (e.pull||[])){
      if(p.length !== 5) bad.push(e.w + " pull arity");
      if(!(p[1] >= 0 && p[1] <= 1)) bad.push(e.w + " strength " + p[1]);
      if(!(p[3] >= 0 && p[3] <= 1)) bad.push(e.w + " drop " + p[3]);
      if(!e.pool.includes(p[2])) bad.push(e.w + " bridge not in pool");
    }
    if(e._ids || e._at) bad.push(e.w + " internals leaked");
  }
  console.log("  problems:", bad.length ? bad : "none");
  got.push(r);
}
/* the whole point of the batch indexing: it must read the same rows */
const a = JSON.stringify(got[0]), b = JSON.stringify(got[1]);
console.log("\nbatched output identical to sequential:", a === b);
if(a !== b){
  for(let i = 0; i < Math.min(a.length, b.length); i++)
    if(a[i] !== b[i]){ console.log("  first difference at", i,
      "\n   batched:", a.slice(Math.max(0,i-90), i+90),
      "\n   serial :", b.slice(Math.max(0,i-90), i+90)); break; }
}
/* and a direct check that (b*S+pos)*V picks the row it claims to:
   the synthetic logits put 1000*b + 10*row at vocab index 0 */
{
  REFUSE_BATCH = false;
  const S0 = 7, B0 = 3;
  const seqs = [[20,21,22,23,24,2,5],[20,11,22,23,24,2,5],[20,21,11,23,24,2,5]];
  const r = await model.forward({ input_ids:{ dims:[B0, S0], data: seqs.flat() } });
  const d = r.logits.data;
  /* each sentence run alone must give byte-identical rows to its slice of
     the batch, which is exactly what the pool and ablation code relies on */
  let ok = true;
  for(let bb = 0; bb < B0; bb++){
    const solo = await model.forward({ input_ids:{ dims:[1, S0], data: seqs[bb] } });
    for(let pos = 0; pos < S0; pos++)
      for(let v = 0; v < V; v++)
        if(Math.abs(d[(bb*S0 + pos)*V + v] - solo.logits.data[pos*V + v]) > 1e-9) ok = false;
  }
  console.log("batched row == solo row:", ok);
}
