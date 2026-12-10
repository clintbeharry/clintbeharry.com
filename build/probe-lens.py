"""WHAT EACH LAYER WOULD SAY IF YOU STOPPED IT THERE.

The piece explains how the question's meaning gets resolved and then cuts
straight to words coming out, which leaves the part people actually wonder
about unexplained: where the answer comes from. This is a probe for that.

The output head of this model is its embedding matrix, used backwards. So
the same matmul that turns the last layer's state into a distribution over
words can be applied to ANY layer's state, and what comes back is the word
that layer would have committed to. Run it at every layer and you watch the
answer precipitate: function words and noise early, the subject surfacing in
the middle, the actual first word of the reply settling at the end.

Nothing here is simulated. It is the model's own weights read at depth.
"""
import json, os, re, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
from tokenizers import Tokenizer


def _arg(k, d=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


M = _arg("--model", os.environ.get("SMOL360", "models/smol360"))
SYSTEM = "You are a helpful assistant."
KVH, HD = 5, 64
TOPK = int(_arg("--topk", "6"))

tok = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))
m = onnx.load(os.path.join(M, "onnx", "model_q4f16.onnx"))

emb = fnw = None
for init in m.graph.initializer:
    if len(init.dims) == 2 and 40000 < init.dims[0] < 60000:
        emb = numpy_helper.to_array(init).astype(np.float32)
    if len(init.dims) == 1 and init.dims[0] == 960 and "final_norm" in init.name:
        fnw = numpy_helper.to_array(init).astype(np.float32)
if emb is None:
    raise SystemExit("no vocabulary-sized tensor; wrong model?")

# every layer, not the nine the context capture samples
NLAY = 32
TAP = "/model/layers.%d/input_layernorm/output_3"
taps = []
have = {o.name for o in m.graph.output}
for L in range(NLAY):
    name = TAP % L
    if name not in have:
        m.graph.output.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT16, None))
    taps.append(name)

so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(m.SerializeToString(), so,
                            providers=["CPUExecutionProvider"])
OUT = [o.name for o in sess.get_outputs()]
NL = sum(1 for i in sess.get_inputs() if i.name.endswith(".key"))
BY = {i: w for w, i in tok.get_vocab().items()}
GM = chr(0x120)


def fwd(ids):
    S = len(ids)
    past = {f"past_key_values.{i}.{k}": np.zeros((1, KVH, 0, HD), np.float16)
            for i in range(NL) for k in ("key", "value")}
    return sess.run(None, {"input_ids": np.array([ids], np.int64),
                           "attention_mask": np.ones((1, S), np.int64),
                           "position_ids": np.arange(S, dtype=np.int64)[None],
                           **past})


def wrap(t):
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\n" + t + "<|im_end|>\n<|im_start|>assistant\n")


def rms(h):
    """the model's own final norm, which is what the head expects to be fed"""
    return h / np.sqrt((h * h).mean() + 1e-5) * fnw


def say(tid):
    w = BY.get(int(tid), "?")
    return w[1:] if w.startswith(GM) else w


def lens(text, upto=None):
    """top words at every depth, at the position that writes the next word"""
    ids = tok.encode(wrap(text), add_special_tokens=False).ids
    if upto:
        ids = ids + tok.encode(upto, add_special_tokens=False).ids
    outs = fwd(ids)
    got = dict(zip(OUT, outs))
    rows = []
    for L, name in enumerate(taps):
        h = np.asarray(got[name], np.float32)[0, -1]
        z = rms(h) @ emb.T
        z = z - z.max()
        p = np.exp(z); p /= p.sum()
        top = np.argsort(-p)[:TOPK]
        rows.append((L, [(say(t), float(p[t])) for t in top]))
    return rows


QS = ["How does a fridge keep things cold?",
      "Why is the sky blue?",
      "What makes bread rise?"]

for q in QS:
    print("=" * 78)
    print(q)
    print("=" * 78)
    for L, top in lens(q):
        s = "  ".join("%-14s %.2f" % (w, p) for w, p in top[:4])
        print("  layer %2d | %s" % (L, s))
    print()
