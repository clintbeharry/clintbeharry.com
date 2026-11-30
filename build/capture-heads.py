#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Clint Beharry
"""
Lay the cloud out along the directions a real attention head reads with.

    python build/capture-heads.py --seeds build/into-the-network/seeds.js

Step three used to project the cloud onto principal components of the whole
embedding space: true, measured, and unconnected to anything else in the
piece. Step four then showed attention changing the company a word keeps, and
the two sat beside each other as separate exhibits.

They are the same operation seen from two sides. An attention head does not
look at a word's 960 numbers. It projects them into a 64-dimensional subspace
it learned, and asks which earlier word is close to it IN THERE. So a head is
a choice of directions, and the cloud is what the space looks like along a
choice of directions. Project the cloud through a head's own key projection
and step three stops being a generic tour of the space: it is a picture of
what one head can and cannot tell apart, and step four is that head's reading
being used.

What this writes, per question:

    heads: {views: [{l, h, share, mass, top: [[token, share], ...]}, ...],
            ax:    {word: [x,y,z, x,y,z]}}

Three views, one head from the bottom of the stack, one from the middle and
one from the top, and each word's position in all three. The engine reads
`heads` where it used to read `axes`, and falls back to `axes` for a question
typed in the browser.

How a head gets picked. The prompt is run once and every head's attention row
at the last position is computed, exactly as capture-attn.py does it. Most of
that mass is the attention sink: the first token, which is where a head with
nothing to say puts its softmax. A head is scored on what it puts on the
QUESTION'S OWN words instead, and the best scoring head in each of three
bands of the stack is shown. All three are therefore heads doing demonstrable
work on this sentence rather than heads chosen to make a nice picture.

How a word gets positioned. Every word in the cloud is run through the model
on its own and its key vector at the chosen layer is read straight out of the
KV cache the model hands back, which is the head's own 64-dimensional reading
of that word. Those are decomposed, and then the first direction is THROWN
AWAY before anything is drawn.

That last part is the whole reason this works. In several of these heads one
direction holds 99.8% of the variance: every word in the language has a large
component along it, and it is the machinery of the attention sink, the shared
channel a head pushes its softmax down when it has nothing to say. Draw the
top three components and you get a line, because you are drawing the sink.
Drop it and the structure underneath is immediately legible: in layer 5 head
12, "sky" lands among dust, air, gas and redness; in layer 28 head 8, "bread"
lands among loaf, toast and dough. So the three directions drawn are the
second, third and fourth, `share` is how much of what remains they hold, and
`shared` is how much the dropped one was holding. Both go in the caption,
because the dropped one is the more surprising number.

    --seeds PATH   the recording to add head axes to, rewritten in place
    --model PATH   the model folder, default ./models/smol360 or $SMOL360
    --only TEXT    just the questions whose prompt contains TEXT

Only adds. Replies, fields, neighbourhoods, axes and ctx are untouched, so the
branch files keep lining up with the answers they grew out of.
"""
import json, os, re, sys, time
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
from tokenizers import Tokenizer


def _arg(flag, default):
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
        if a.startswith(flag + "="):
            v = a.split("=", 1)[1]; sys.argv.remove(a); return v
    return default


M = _arg("--model", os.environ.get("SMOL360", "models/smol360"))
SEEDS = _arg("--seeds", "build/into-the-network/seeds.js")
ONLY = _arg("--only", "")
SYSTEM = "You are a helpful assistant."
NH, KVH, HD, SCALE = 15, 5, 64, 0.125        # straight off the op's attributes
NL_TOTAL = 32
# One band per round of the sequence. The model alternates between holding a
# representation and reading across positions thirty-two times; the page shows
# three of those rounds, one from the bottom of the stack, one from the middle
# and one from the top, so what changes between them is depth rather than
# decoration.
BANDS = [range(2, 10), range(12, 20), range(22, 32)]
WORDY = re.compile(r"^[A-Za-z][A-Za-z'-]{1,}$")

if not os.path.isdir(M):
    raise SystemExit("no model folder at %r. Pass --model PATH, or set SMOL360." % M)

tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))
QNAME = "/model/layers.%d/attn/q_rotary/RotaryEmbedding/output_0"
CAND = sorted({L for b in BANDS for L in b})

print("loading the graph and adding %d query tensors as outputs" % len(CAND), flush=True)
m = onnx.load(os.path.join(M, "onnx", "model_q4f16.onnx"))
for L in CAND:
    m.graph.output.append(
        helper.make_tensor_value_info(QNAME % L, TensorProto.FLOAT16, None))
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(m.SerializeToString(), so,
                            providers=["CPUExecutionProvider"])
OUT = [o.name for o in sess.get_outputs()]
NL = sum(1 for i in sess.get_inputs() if i.name.endswith(".key"))


def run(ids):
    past = {f"past_key_values.{i}.{k}": np.zeros((1, KVH, 0, HD), np.float16)
            for i in range(NL) for k in ("key", "value")}
    S = len(ids)
    res = sess.run(None, {"input_ids": np.array([ids], np.int64),
                          "attention_mask": np.ones((1, S), np.int64),
                          "position_ids": np.arange(S, dtype=np.int64)[None],
                          **past})
    return lambda n: res[OUT.index(n)]


def prompt_for(text):
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")


def pick_heads(text):
    """Every candidate head's attention row at the last position, scored on
       how much it puts on the question's own words rather than on the sink."""
    prompt = prompt_for(text)
    ids = tok.encode(prompt, add_special_tokens=False).ids
    S = len(ids)
    a0 = len(tok.encode(prompt[:prompt.index(text)], add_special_tokens=False).ids)
    a1 = len(tok.encode(prompt[:prompt.index(text) + len(text)],
                        add_special_tokens=False).ids)
    toks = [tok.decode([i], skip_special_tokens=False) for i in ids]
    # only the question's own wordy tokens count, so a head scoring well is a
    # head reading the sentence rather than the chat template around it
    content = [j for j in range(a0, a1) if WORDY.match(toks[j].strip())]
    get = run(ids)

    scored = []
    for L in CAND:
        Q = get(QNAME % L).astype(np.float32).reshape(1, S, NH, HD)[0, -1]
        K = get("present.%d.key" % L).astype(np.float32)[0]
        for h in range(NH):
            s = Q[h] @ K[h // (NH // KVH)].T * SCALE
            s -= s.max(); e = np.exp(s); row = e / e.sum()
            mass = float(row[content].sum())
            top = sorted(content, key=lambda j: -row[j])[:3]
            scored.append({"l": L, "h": h, "mass": mass,
                           "top": [[toks[j].strip(), float(row[j])] for j in top
                                   if row[j] > 0.008]})
    return [max((s for s in scored if s["l"] in b), key=lambda s: s["mass"])
            for b in BANDS]


def cloud_words(g):
    """The same set the page builds, in the same order, matching
       capture-axes.py so the two stay interchangeable."""
    out, seen = [], set()
    def take(w, force=False):
        w = (w or "").strip(); k = w.lower()
        if not w or k in seen: return
        if not force and not WORDY.match(w): return
        seen.add(k); out.append(w)
    for d in g["q"]: take(d["w"], True)
    for d in g["q"]:
        for a in d["assoc"]: take(a["w"], True)
    for e in g.get("ctx", {}).get("words", []):
        for w in e["pool"]: take(w, True)
    for w in g.get("emerge", []): take(w)
    for r in g["reply"]:
        for c in r["cands"]: take(c["w"])
    return out


def keys_for(words, layers):
    """Each word run through the model on its own; its key vector at each
       wanted layer read out of the cache the model hands back. At position
       zero the rotary rotation is the identity, so this is the head's reading
       of the word itself and not of where it happens to sit."""
    cache = {L: [] for L in layers}
    keep = []
    t0 = time.time()
    for n, w in enumerate(words):
        ids = tok.encode(" " + w, add_special_tokens=False).ids or \
              tok.encode(w, add_special_tokens=False).ids
        if not ids: continue
        get = run(ids)
        keep.append(w)
        for L in layers:
            cache[L].append(get("present.%d.key" % L).astype(np.float32)[0][:, -1])
        if n and n % 50 == 0:
            print("    %d/%d words  %.0fs" % (n, len(words), time.time() - t0),
                  flush=True)
    return keep, {L: np.stack(v) for L, v in cache.items()}     # (W, KVH, HD)


def project(K, h):
    """Three directions out of the sixty-four, past the one every word shares.
       Normalised on the 96th percentile so one outlier word does not push the
       rest of the cloud into the middle of the box."""
    X = K[:, h // (NH // KVH)]                    # (W, 64)
    X = X - X.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = (S ** 2) / float((S ** 2).sum())
    P = X @ Vt[1:4].T              # components two, three and four
    rest = var[1:] / var[1:].sum()
    s = np.percentile(np.abs(P), 96) or 1.0
    return np.clip(P / s, -1.15, 1.15), float(rest[:3].sum()), float(var[0])


if __name__ == "__main__":
    src = open(SEEDS, encoding="utf-8").read()
    head = src[:src.index("=") + 1]
    seeds = json.loads(src[src.index("=") + 1:].rstrip().rstrip(";"))

    for g in seeds:
        if ONLY and ONLY not in g["prompt"]: continue
        t0 = time.time()
        views = pick_heads(g["prompt"])
        print("%-38s %s" % (g["prompt"][:38],
              " \u00b7 ".join("L%-2d H%-2d %.0f%% %s" % (v["l"], v["h"],
                              v["mass"] * 100,
                              v["top"][0][0] if v["top"] else "(template)")
                          for v in views)), flush=True)

        words = cloud_words(g)
        layers = sorted({v["l"] for v in views})
        keep, K = keys_for(words, layers)
        ax = {w: [] for w in keep}
        for v in views:
            P, share, shared = project(K[v["l"]], v["h"])
            v["share"], v["shared"] = round(share, 4), round(shared, 4)
            for i, w in enumerate(keep):
                ax[w] += [round(float(x), 2) for x in P[i]]
        g["heads"] = {"views": [{"l": v["l"], "h": v["h"],
                                 "share": v["share"], "shared": v["shared"],
                                 "mass": round(v["mass"], 4),
                                 "top": [[t, round(p, 4)] for t, p in v["top"]]}
                                for v in views],
                      "ax": ax}
        print("    %d words · %s   %.0fs"
              % (len(keep),
                 " · ".join("shared direction %.0f%%, next three %.0f%% of the rest"
                            % (v["shared"] * 100, v["share"] * 100) for v in views),
                 time.time() - t0), flush=True)

    with open(SEEDS, "w", encoding="utf-8") as f:
        f.write(head + json.dumps(seeds, separators=(",", ":")) + ";\n")
    print("rewrote %s  (%.0fKB)" % (SEEDS, os.path.getsize(SEEDS) / 1024))
