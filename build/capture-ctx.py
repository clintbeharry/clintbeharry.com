#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Clint Beharry
"""
Record each word of a question becoming a different word in that question.

    python build/capture-ctx.py --seeds build/into-the-network/seeds.js

The embedding table gives every "bank" the same vector. What tells a river
bank from a savings bank is what the layers do to it, and that happens in the
residual stream rather than in the attention weights: the weights say where a
position reads FROM, and the meaning changes in what the reading writes INTO.

So this measures the stream. For every word of the question it runs the word
twice, once inside the question and once entirely on its own, and compares
the two vectors at nine depths. They start as the same vector by definition.
What the sentence does to the word is the distance between them afterwards.

The control that makes this mean something, measured on this model:

    river bank vs savings bank   0.995 at layer 8 → 0.620 at layer 32
    river bank vs river bank     1.000 at layer 8 → 0.998 at layer 32
    bat (animal) vs bat (cricket) 0.997 → 0.738
    bat (animal) vs bat (animal)  1.000 → 0.999

Changing the words around a word leaves it where it was. Changing its meaning
moves it, and almost all of the moving happens in the last quarter of the
stack. That is the beat: one word for three quarters of the model, and two
words by the end.

    --seeds PATH   the recording to add readings to, rewritten in place
    --model PATH   the model folder, default ./models/smol360 or $SMOL360
    --taps L,L     which layers to read at, default 1,5,9,13,17,21,25,28,31
    --show N       how many words per reading, default 4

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
SHOW = int(_arg("--show", "4"))
SYSTEM = "You are a helpful assistant."
KVH, HD = 5, 64

if not os.path.isdir(M):
    raise SystemExit("no model folder at %r. Pass --model PATH, or set SMOL360." % M)

tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))

# The running residual comes back as output_3 of each layer's input norm: the
# skip plus whatever the previous layer wrote into it.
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
EMU = emb.mean(0)
for L in TAPS:
    m.graph.output.append(
        helper.make_tensor_value_info(TAP % L, TensorProto.FLOAT16, None))
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(m.SerializeToString(), so,
                            providers=["CPUExecutionProvider"])
OUT = [o.name for o in sess.get_outputs()]
NL = sum(1 for i in sess.get_inputs() if i.name.endswith(".key"))

u = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)


def states(text):
    prompt = ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
              "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(prompt, add_special_tokens=False).ids
    S = len(ids)
    toks = [tok.decode([i], skip_special_tokens=False) for i in ids]
    past = {f"past_key_values.{i}.{k}": np.zeros((1, KVH, 0, HD), np.float16)
            for i in range(NL) for k in ("key", "value")}
    res = sess.run(None, {"input_ids": np.array([ids], np.int64),
                          "attention_mask": np.ones((1, S), np.int64),
                          "position_ids": np.arange(S, dtype=np.int64)[None],
                          **past})
    return toks, [res[OUT.index(TAP % L)].astype(np.float32)[0] for L in TAPS]


def find(toks, w):
    hit = [i for i, t in enumerate(toks) if t.strip().lower() == w.lower()]
    if hit:
        return hit[-1]
    hit = [i for i, t in enumerate(toks)
           if len(t.strip()) > 1 and w.lower().startswith(t.strip().lower())]
    return hit[-1] if hit else None


GMARK = chr(0x120)
STANDALONE = re.compile(r"^[a-z][a-z'-]{2,}$")
REAL = set(top_n_list("en", 40000))
# Words that stand on their own, the same filter the neighbourhoods use. The
# unfiltered reading is largely sub-word debris and punctuation, which is an
# honest answer to "what comes next" and a useless one to "what is this word
# now about".
_V = tok.get_vocab()
LENS_IDS = np.array(sorted(i for w, i in _V.items()
                           if w.startswith(GMARK) and STANDALONE.match(w[1:])
                           and w[1:] in REAL))
_BY = {i: w[1:] for w, i in _V.items()}
LENS_W = [_BY[int(i)] for i in LENS_IDS]


def read(h, mu, skip=()):
    """The model's own output layer, applied at a depth it was not trained for.
       Legible at the ends of the stack and mush in the middle, which is why
       only the ends are recorded."""
    x = h - mu
    x = x / np.sqrt((x * x).mean() + 1e-5)
    if fnw is not None:
        x = x * fnw
    z = (emb @ x)[LENS_IDS]
    out, seen = [], {str(t).lower() for t in skip}
    for j in np.argsort(-z):
        w = LENS_W[int(j)]
        k = w.lower()
        # a word's own inflections say nothing the word does not already say
        if any(k.startswith(t) or t.startswith(k) for t in seen if len(t) > 2):
            continue
        seen.add(k); out.append(w)
        if len(out) >= SHOW:
            break
    return out


def trace(text, words):
    toksA, HA = states(text)
    out = []
    for w in words:
        pa = find(toksA, w)
        if pa is None:
            continue
        toksB, HB = states(w)          # the word with nothing around it
        pb = find(toksB, w)
        if pb is None:
            continue
        far, same = [], []
        for k in range(len(TAPS)):
            a = u(HA[k][pa] - HA[k].mean(0))
            b = u(HB[k][pb] - HB[k].mean(0))
            same.append(round(float(a @ b), 4))
            far.append(round(float(max(0.0, 1.0 - a @ b)), 4))
        out.append({
            "w": w,
            "d": far,                                   # how far this sentence moved it
            "cos": same,
            "alone": read(HB[-1][pb], HB[-1].mean(0), [w]),
            "here": read(HA[-1][pa], HA[-1].mean(0), [w]),
        })
    return out


if __name__ == "__main__":
    src = open(SEEDS, encoding="utf-8").read()
    head = src[:src.index("=") + 1]
    seeds = json.loads(src[src.index("=") + 1:].rstrip().rstrip(";"))

    for g in seeds:
        words = [d["w"] for d in g["q"]]
        g["ctx"] = {"taps": TAPS, "words": trace(g["prompt"], words)}
        print("%-40s" % g["prompt"][:40], flush=True)
        for e in g["ctx"]["words"]:
            print("   %-10s moved %.3f   alone: %-26s here: %s"
                  % (e["w"], e["d"][-1], ", ".join(e["alone"]), ", ".join(e["here"])))

    with open(SEEDS, "w", encoding="utf-8") as f:
        f.write(head + json.dumps(seeds, separators=(",", ":")) + ";\n")
    print("rewrote %s  (%.0fKB)" % (SEEDS, os.path.getsize(SEEDS) / 1024))
