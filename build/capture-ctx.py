#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Clint Beharry
"""
Record the company a word keeps changing as the layers run.

    python build/capture-ctx.py --seeds build/into-the-network/seeds.js

Step two puts each word of the question inside its neighbourhood: the company
it keeps in the embedding table, which is the company it keeps for everybody,
in every sentence. "things" sits with stuff, anything, matters, everything.

This step is what the next thirty-two layers do to that. By the end "things"
is sitting with food, ice, fresh and contents, because "fridge" and "cold"
are in the sentence with it. The word has not moved. Its company has changed,
and that is what attention is for: the embedding table cannot tell a river
bank from a savings bank, and the layers can.

How it is measured. Each word gets a fixed pool of candidates, half of it the
word's nearest neighbours in the embedding table and half of it the words
that could stand in its place in THIS sentence. The second half is scored by
running the whole sentence with the candidate swapped in and taking the
likelihood of the result, so the words on the right of the slot count as much
as the words on the left: "Why is the ___ blue?" has to see "blue". Then that
one pool is ranked at nine depths, by reading the word's own vector at each
depth through the model's own output layer.

Nothing is interpolated. Every frame is a ranking of the same pool by a
measurement taken at that depth, so a word rising through the pool rose.

    --seeds PATH   the recording to add company to, rewritten in place
    --model PATH   the model folder, default ./models/smol360 or $SMOL360
    --taps L,L     depths to rank at, default 1,5,9,13,17,21,25,28,31
    --pool N       candidates kept per word, default 14

Only adds. Replies, fields, neighbourhoods, axes and attention are untouched,
so the branch files keep lining up with the answers they grew out of.
"""
import json, os, re, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper
from tokenizers import Tokenizer
from wordfreq import top_n_list


def _arg(flag, default):
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
        if a.startswith(flag + "="):
            v = a.split("=", 1)[1]; sys.argv.remove(a); return v
    return default


M = _arg("--model", os.environ.get("SMOL360", "models/smol360"))
SEEDS = _arg("--seeds", "build/into-the-network/seeds.js")
TAPS = [int(x) for x in _arg("--taps", "1,5,9,13,17,21,25,28,31").split(",")]
POOL = int(_arg("--pool", "20"))
HALF = POOL // 2
TRY = 26                      # candidates per half put through substitution
SYSTEM = "You are a helpful assistant."
KVH, HD = 5, 64

if not os.path.isdir(M):
    raise SystemExit("no model folder at %r. Pass --model PATH, or set SMOL360." % M)

tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))
TAP = "/model/layers.%d/input_layernorm/output_3"
m = onnx.load(os.path.join(M, "onnx", "model_q4f16.onnx"))
emb = fnw = None
for init in m.graph.initializer:
    if len(init.dims) == 2 and 40000 < init.dims[0] < 60000:
        emb = numpy_helper.to_array(init).astype(np.float32)
    if len(init.dims) == 1 and init.dims[0] == 960 and "final_norm" in init.name:
        fnw = numpy_helper.to_array(init).astype(np.float32)
if emb is None:
    raise SystemExit("no vocabulary-sized tensor in the graph; wrong model?")
embn = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
for L in TAPS:
    m.graph.output.append(
        helper.make_tensor_value_info(TAP % L, TensorProto.FLOAT16, None))
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(m.SerializeToString(), so,
                            providers=["CPUExecutionProvider"])
OUT = [o.name for o in sess.get_outputs()]
NL = sum(1 for i in sess.get_inputs() if i.name.endswith(".key"))

GM = chr(0x120)
REAL = set(top_n_list("en", 40000))
OKW = re.compile(r"^[a-z][a-z'-]{2,}$")
VOC = tok.get_vocab()
BY = {i: w for w, i in VOC.items()}
WORD_IDS = np.array(sorted(i for w, i in VOC.items()
                           if w.startswith(GM) and OKW.match(w[1:]) and w[1:] in REAL))
WORDS = [BY[int(i)][1:] for i in WORD_IDS]


def fwd(ids):
    S = len(ids)
    past = {f"past_key_values.{i}.{k}": np.zeros((1, KVH, 0, HD), np.float16)
            for i in range(NL) for k in ("key", "value")}
    return sess.run(None, {"input_ids": np.array([ids], np.int64),
                           "attention_mask": np.ones((1, S), np.int64),
                           "position_ids": np.arange(S, dtype=np.int64)[None],
                           **past})


def wrap(text):
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")


def dedupe(ws, seed, n):
    out, seen = [], {seed.lower()}
    for w in ws:
        k = w.lower()
        # a word's own inflections are not company, they are the same word
        if any(k.startswith(t) or t.startswith(k) for t in seen if len(t) > 2):
            continue
        seen.add(k); out.append(w)
        if len(out) >= n:
            break
    return out


def dictionary_company(word, n):
    ids = tok.encode(" " + word, add_special_tokens=False).ids
    if not ids:
        return []
    v = emb[ids].mean(0); v /= max(np.linalg.norm(v), 1e-9)
    s = embn[WORD_IDS] @ v
    return dedupe([WORDS[int(j)] for j in np.argsort(-s)[:140]], word, n)


def sentence_company(ids, pos, word, n):
    """Who else could stand here, judged by the whole sentence rather than by
       what comes before the slot. 'Why is the ___ blue?' has to see blue."""
    # The words the sentence ALREADY leans toward go in first. Filling the
    # shortlist with the word's own embedding neighbours and appending these
    # meant the truncation threw every one of them away, and a pool with no
    # contextual candidates in it can only ever re-rank the dictionary.
    out = fwd(ids)
    z = out[0][0, pos - 1]; z = z - z.max()
    p = np.exp(z); p /= p.sum()
    lead = []
    for j in np.argsort(-p)[:600]:
        w = BY[int(j)]
        if w.startswith(GM) and OKW.match(w[1:]) and w[1:] in REAL:
            lead.append(w[1:])
        if len(lead) >= TRY:
            break
    v = emb[ids[pos]]; v = v / max(np.linalg.norm(v), 1e-9)
    nearby = [WORDS[int(j)] for j in np.argsort(-(embn[WORD_IDS] @ v))[:200]]
    shortlist = dedupe(lead + nearby, word, TRY)

    scored = []
    for w in shortlist:
        cid = tok.encode(" " + w, add_special_tokens=False).ids
        if len(cid) != 1:
            continue
        swap = ids[:pos] + cid + ids[pos + 1:]
        o = fwd(swap)
        lg = o[0][0]
        # P(candidate and everything after it, given everything before):
        # the slot's own token carries the evidence on the left, the rest
        # carries the evidence on the right, and a word has to satisfy both.
        # Scoring only the tail let bland words win by being easy to follow.
        tot = 0.0
        for t in range(pos - 1, len(swap) - 1):
            row = lg[t]; mx = row.max()
            tot += float(row[swap[t + 1]] - mx - np.log(np.exp(row - mx).sum()))
        scored.append((tot / max(1, len(swap) - pos), w))
    scored.sort(reverse=True)
    return [w for _, w in scored[:n]]


def rank(h, ids_):
    x = h / np.sqrt((h * h).mean() + 1e-5)
    if fnw is not None:
        x = x * fnw
    return emb[ids_] @ x


def areas(pid, k=3):
    """Split a word's company into areas of meaning, so the ring can be
       coloured by WHAT a neighbour means rather than only by how close it
       is. Plain k-means on the embeddings: with twenty words and three
       groups there is nothing subtler worth doing, and the groups it finds
       are the obvious ones (temperature words, fridge words, and whatever is
       left over)."""
    X = embn[pid]
    k = min(k, max(1, len(pid) // 3))
    if k < 2:
        return [0] * len(pid), k
    c = X[np.linspace(0, len(X) - 1, k).astype(int)].copy()
    lab = np.zeros(len(X), int)
    for _ in range(24):
        lab = np.argmax(X @ c.T, 1)
        for j in range(k):
            m = X[lab == j]
            if len(m):
                v = m.mean(0); c[j] = v / max(np.linalg.norm(v), 1e-9)
    return [int(v) for v in lab], k


NEUTRAL = [" it", " the", " this"]


def pull(ids, pos, pid, pool, other, H_last_full):
    """Which other word of the sentence is doing this one's disambiguation,
       and which company word it is doing it through.

       The other word is REPLACED, not removed. Removing it was the first
       attempt and it gave the same answer every time: the word before this
       one. Of course it did. Deleting a token shortens the sentence and
       slides every token after it one place to the left, so the measurement
       was dominated by the hole rather than by the meaning, and the result
       was a chain of each word pointing at its neighbour. Swapping in a
       neutral word of the same token length keeps every position where it
       was, and what is left to measure is the word itself. Three different
       neutral words, averaged, so the answer is not about whichever one was
       picked.

       The scores are scaled against the strongest in the whole question
       rather than per word, so they can be compared: a word whose company
       nothing much decides keeps a low number instead of being promoted to
       1.0 for having a strongest influence of its own.

       The second half is what makes the thread drawable rather than merely
       true. The ablation produces a score per candidate; subtracting it from
       the intact one gives a drop per candidate, and the candidate that
       falls the furthest is the bridge: the company word this other word,
       and not the dictionary, is responsible for putting there. "fridge"
       does not influence "cold" in the abstract, it holds "inside" in the
       company of "cold", and taking the fridge out is what shows that. One
       arrow with a word on it beats a mesh of threads."""
    base = rank(H_last_full, pid)
    base = (base - base.mean()) / max(float(base.std()), 1e-6)
    subs = [tok.encode(n, add_special_tokens=False).ids[:1] for n in NEUTRAL]
    subs = [x for x in subs if x]
    out = []
    for (cpos, cw, clen) in other:
        ds, drops = [], []
        for sub in subs:
            alt = ids[:cpos] + sub * clen + ids[cpos + clen:]
            if len(alt) != len(ids):
                continue
            res = fwd(alt)
            h = res[OUT.index(TAP % TAPS[-1])].astype(np.float32)[0][pos]
            v = rank(h, pid)
            v = (v - v.mean()) / max(float(v.std()), 1e-6)
            ds.append(1.0 - float(base @ v) / max(1, len(pid)))
            drops.append(base - v)
        if not ds:
            continue
        drop = np.mean(drops, 0)
        j = int(np.argmax(drop))
        out.append([cw, max(0.0, float(np.mean(ds))), pool[j], float(drop[j])])
    if out:
        mx = max(max(r[1] for r in out), 1e-6)
        dx = max(max(r[3] for r in out), 1e-6)
        out = [[w, round(v / mx, 3), b, round(max(0.0, dr) / dx, 3)]
               for w, v, b, dr in out]
    return out


def trace(text, words):
    ids = tok.encode(wrap(text), add_special_tokens=False).ids
    toks = [tok.decode([i], skip_special_tokens=False) for i in ids]
    res = fwd(ids)
    H = [res[OUT.index(TAP % L)].astype(np.float32)[0] for L in TAPS]

    out = []
    for w in words:
        hit = [i for i, t in enumerate(toks) if t.strip().lower() == w.lower()]
        if not hit:
            continue
        pos = hit[-1]
        A = dictionary_company(w, HALF)
        B = [x for x in sentence_company(ids, pos, w, POOL - len(A)) if x not in A]
        pool = dedupe(A + B, w, POOL)
        if len(pool) < 6:
            continue
        pid = []
        keep = []
        for c in pool:
            cid = tok.encode(" " + c, add_special_tokens=False).ids
            if cid:
                pid.append(cid[0]); keep.append(c)
        pid = np.array(pid)
        # The first frame is the embedding itself, not the stream after one
        # layer. Starting at layer 1 meant the sentence's words were already
        # half-drawn-in before anything had happened, and the step read as the
        # same words pulsing rather than as one set of words replacing
        # another. At layer zero a word IS its embedding, so its company is
        # the company step two showed, and the sentence has not spoken yet.
        e = emb[tok.encode(" " + w, add_special_tokens=False).ids].mean(0)
        e = e / max(float(np.linalg.norm(e)), 1e-9)
        rows = []
        for raw in [embn[pid] @ e] + [rank(H[k][pos], pid) for k in range(len(TAPS))]:
            lo, hi = float(raw.min()), float(raw.max())
            rows.append([round((float(v) - lo) / max(1e-6, hi - lo), 3) for v in raw])
        grp, ng = areas(pid)
        spots = []
        for o in words:
            if o.lower() == w.lower():
                continue
            oh = [i for i, t in enumerate(toks) if t.strip().lower() == o.lower()]
            if oh:
                spots.append((oh[-1], o, 1))
        out.append({"w": w, "pool": keep,
                    "from": [c in A for c in keep],     # dictionary company
                    "grp": grp, "ng": ng,
                    "pull": pull(ids, pos, pid, keep, spots, H[-1][pos]),
                    "at": rows})
    return out


if __name__ == "__main__":
    import time
    src = open(SEEDS, encoding="utf-8").read()
    head = src[:src.index("=") + 1]
    seeds = json.loads(src[src.index("=") + 1:].rstrip().rstrip(";"))
    only = _arg("--only", "")

    for g in seeds:
        if only and only not in g["prompt"]:
            continue
        t0 = time.time()
        g["ctx"] = {"taps": [0] + TAPS,
                    "words": trace(g["prompt"], [d["w"] for d in g["q"]])}
        print("%-40s %4.0fs" % (g["prompt"][:40], time.time() - t0), flush=True)
        for e in g["ctx"]["words"]:
            top = lambda k: ", ".join(
                e["pool"][j] for j in sorted(range(len(e["pool"])),
                                             key=lambda i: -e["at"][k][i])[:4])
            print("   %-10s %-34s ->  %s" % (e["w"], top(0), top(len(TAPS) - 1)))

    with open(SEEDS, "w", encoding="utf-8") as f:
        f.write(head + json.dumps(seeds, separators=(",", ":")) + ";\n")
    print("rewrote %s  (%.0fKB)" % (SEEDS, os.path.getsize(SEEDS) / 1024))
