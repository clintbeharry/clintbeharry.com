#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Clint Beharry
"""
Give every word the branch view can show a real position in the same head
space the cloud is drawn in.

    python capture-branch-hue.py --seeds seeds.js --branches branches

The branch view colours each alternative, and until now the only words with a
measured position were the ones already standing in the attention cloud: the
question's own words, their neighbourhoods, and the candidates the recorded
answer passed through. An alternative the answer did NOT take had no position,
so it would have had to be coloured by a second scheme invented for the
purpose, which is the one thing this piece does not do.

So it is measured, in exactly the space the cloud already uses. The three
heads are not re-picked: they are read back out of the recording, and the
cloud's own words are run again to rebuild each head's basis -- its mean, its
directions and its 96th-percentile scale -- bit for bit as capture-heads.py
built it. The branch words are then projected THROUGH that basis. Nothing
already in the recording moves by a thousandth: an alternative is placed in a
space that was fixed before it arrived, which is the whole claim being made
about it.

Writes branches/h{N}.js beside each branch file, loaded with it:

    window.onBranchHue(N, {word: [x,y,z, x,y,z, x,y,z]})

Three views per word, the same shape as heads.ax, so the page merges one into
the other and the colour rule stays a single rule.

    --seeds PATH      the recording, read only
    --branches DIR    where b0.js..b4.js are, and where h0.js..h4.js go
    --model PATH      the model folder, default ./models/smol360 or $SMOL360
    --only N          just question N
"""
import json, os, re, sys, time
import numpy as np
import onnx, onnxruntime as ort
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
SEEDS = _arg("--seeds", "seeds.js")
BDIR = _arg("--branches", "branches")
ONLY = _arg("--only", "")
NH, KVH, HD = 15, 5, 64
WORDY = re.compile(r"^[A-Za-z][A-Za-z'-]{1,}$")
HASLETTER = re.compile(r"[A-Za-z]")

tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))
print("loading the graph", flush=True)
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(os.path.join(M, "onnx", "model_q4f16.onnx"), so,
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


def cloud_words(g):
    """Kept for reference. NOT used to rebuild the basis: the rule below has
       drifted since the heads were captured (399 words where the recording
       holds 281, because the recording has been re-captured in other ways
       since), and a basis built from a different set of words is a different
       basis. The words the recording actually placed are read back out of it
       instead, in the order it wrote them, which is the one set guaranteed to
       reproduce the frame it was written with."""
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


def branch_words(path, already):
    """Every word the branch view can put on screen: the spine, each fork's
       alternatives, and the candidates recorded along each continuation."""
    s = open(path, encoding="utf-8").read()
    j = json.loads(s[s.index("{", s.index(",")):s.rindex(")")])
    need, seen = [], set(w.lower() for w in already)
    def take(w):
        w = (w or "").strip(); k = w.lower()
        if not w or k in seen or not HASLETTER.search(w): return
        seen.add(k); need.append(w)
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("w", "tok") and isinstance(v, str): take(v)
                else: walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(j)
    return need


def keys_for(words, layers, label=""):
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
        if n and n % 200 == 0:
            print("      %s %d/%d  %.0fs" % (label, n, len(words), time.time() - t0),
                  flush=True)
    return keep, {L: np.stack(v) for L, v in cache.items()}


def basis(K, h):
    """capture-heads.py's project(), stopped one step early: it keeps the
       frame instead of only the points it puts in it."""
    X = K[:, h // (NH // KVH)]
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    D = Vt[1:4]
    s = np.percentile(np.abs(Xc @ D.T), 96) or 1.0
    return mu, D, float(s)


def place(K, h, fr):
    mu, D, s = fr
    return np.clip(((K[:, h // (NH // KVH)] - mu) @ D.T) / s, -1.15, 1.15)


if __name__ == "__main__":
    src = open(SEEDS, encoding="utf-8").read()
    seeds = json.loads(src[src.index("=") + 1:].rstrip().rstrip(";"))

    for N, g in enumerate(seeds):
        if ONLY and str(N) != ONLY: continue
        bpath = os.path.join(BDIR, "b%d.js" % N)
        if not os.path.exists(bpath):
            print("%d  no %s, skipped" % (N, bpath), flush=True); continue
        t0 = time.time()
        views = g["heads"]["views"]
        layers = sorted({v["l"] for v in views})
        print("%d  %-34s heads %s" % (N, g["prompt"][:34],
              " ".join("L%dH%d" % (v["l"], v["h"]) for v in views)), flush=True)

        cw = list(g["heads"]["ax"].keys())
        ck, CK = keys_for(cw, layers, "cloud")
        frames = [basis(CK[v["l"]], v["h"]) for v in views]
        # A principal direction is only defined up to its sign, and which one
        # LAPACK hands back is not a fact about the space. Where the rebuilt
        # frame runs the other way from the one in the recording, the row is
        # turned round rather than the disagreement being accepted: the axis
        # is the same axis either way, and the new words have to lie along it
        # pointing the same way as the old ones.
        for vi, v in enumerate(views):
            mu, D, s = frames[vi]
            P = ((CK[v["l"]][:, v["h"] // (NH // KVH)] - mu) @ D.T) / s
            sign = np.ones(3)
            for d in range(3):
                num = sum(P[i][d] * g["heads"]["ax"][w][vi * 3 + d]
                          for i, w in enumerate(ck) if w in g["heads"]["ax"])
                if num < 0: sign[d] = -1.0
            frames[vi] = (mu, D * sign[:, None], s)

        # the check that matters: the rebuilt frame must reproduce the
        # recording's own numbers, or the new words are in a different space
        worst = 0.0
        for vi, v in enumerate(views):
            P = place(CK[v["l"]], v["h"], frames[vi])
            for i, w in enumerate(ck):
                a = g["heads"]["ax"].get(w)
                if not a: continue
                for d in range(3):
                    worst = max(worst, abs(round(float(P[i][d]), 2) - a[vi * 3 + d]))
        print("      rebuilt basis, worst disagreement with the recording %.3f"
              % worst, flush=True)
        if worst > 0.011:
            print("      TOO FAR. not writing h%d.js" % N, flush=True); continue

        bw = branch_words(bpath, g["heads"]["ax"].keys())
        print("      %d new words to place" % len(bw), flush=True)
        bk, BK = keys_for(bw, layers, "branch")
        ax = {w: [] for w in bk}
        for vi, v in enumerate(views):
            P = place(BK[v["l"]], v["h"], frames[vi])
            for i, w in enumerate(bk):
                ax[w] += [round(float(x), 2) for x in P[i]]
        out = os.path.join(BDIR, "h%d.js" % N)
        with open(out, "w", encoding="utf-8") as f:
            f.write("window.onBranchHue(%d,%s);\n"
                    % (N, json.dumps(ax, separators=(",", ":"))))
        print("      wrote %s  %d words  %.0fKB  %.0fs"
              % (out, len(ax), os.path.getsize(out) / 1024, time.time() - t0),
              flush=True)
