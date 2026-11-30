# clintbeharry.com

Personal site, and the home of **Word Network**, an interactive explanation of
how language models generate text.

---

## Word Network

Generative models present finished things. These pieces show the field of
possibilities each finished thing was drawn from, using the model's own
numbers, running in the visitor's own browser. No server, no API key, nothing
sent anywhere.

Both pieces run `SmolLM2-360M-Instruct` as a quantized ONNX export, about
270MB, fetched once and cached by the browser. Suggested questions are
pre-recorded and play immediately with no download at all.

### Episode 1 · What It Almost Said

**[clintbeharry.com/word-network/](https://clintbeharry.com/word-network/)**

A reply is built one word at a time. At each position the field of candidates
opens below the line and the word taken rises out of it. Timing carries
meaning: a word the model was certain of appears instantly, an uncertain one
holds long enough that its alternatives can be read, so the pace of a sentence
becomes a readout of hesitation.

Words the person typed are weighted by removing each one and re-running the
real reply, so the influence shown is causal rather than correlational.

- [`word-network/live.js`](word-network/live.js) · inference and the
  leave-one-out measurement
- [`word-network/index.html`](word-network/index.html) · the page
- `word-network/runs.js` · recorded model output (generated data)

### Episode 2 · Into the Network

**[clintbeharry.com/into-the-network/](https://clintbeharry.com/into-the-network/)**

A six-step sequence taking a question all the way through: the words arrive
and are located in the embedding space, each reaches into its own
neighbourhood, the cloud is re-read along two sets of principal components,
each word is watched becoming a different word, it compresses into a blinking
cursor, and the reply writes itself into the thread with every word still
carrying the field it came from.

The fourth step is the one that measures the mechanism rather than the
result. Step two puts each word inside its neighbourhood: the company it
keeps in the embedding table, which is the company it keeps for everybody, in
every sentence. The fourth step is what the layers do to that. "things"
starts with stuff, matters, anything; it ends with food, ice, contents,
because "fridge" and "cold" are in the sentence with it. The word does not
move. Its company changes.

Each word gets one pool of candidates, half its nearest neighbours in the
embedding table and half the words that could stand in its place in this
sentence, the second half scored by running the whole sentence with the
candidate swapped in so the words to the right of the slot count as much as
the words to the left. That one pool is then ranked at ten depths: first
at the embedding itself, before any layer has run, which is the company step
two showed, and then nine times down the stack by reading the word's own
vector through the model's own output layer. Those ten are
the keyframes of one continuous climb: the depth runs upward without
stopping and the company drifts with it, so what happens between two
measurements is a glide between two readings rather than a reading of its
own.

The company is clustered by its own embeddings into areas of meaning, and
each area gets a hue, so a neighbour reads as part of a family. The word in
the middle takes the mix of whichever families have gathered round it, which
is how you watch it settle: "cold" opens in the temperature family and closes
in the fridge one.

Taking each other word of the sentence out and re-running says which of them
is doing the work. For "How does a fridge keep things cold?", "things" is
pulled by "keep" at 1.00 and "fridge" at 0.86; "cold" by "fridge" at 1.00.
Those are the threads drawn between the sentence's own words near the end of
the step: river is what makes bank about water, and this is the measurement
that says so.

The control behind the claim, measured on this model:

    river bank vs savings bank    0.995 at layer 8  ->  0.620 at layer 32
    river bank vs river bank      1.000 at layer 8  ->  0.998 at layer 32
    bat (animal) vs bat (cricket) 0.997             ->  0.738
    bat (animal) vs bat (animal)  1.000             ->  0.999

Changing the words around a word leaves it where it was. Changing its meaning
moves it, and nearly all the moving happens in the last quarter of the stack.

`capture-attn.py` is still here and still works: it gets the model's real
attention weights out of a graph that fuses them, and finds that most of the
mass in the later layers lands on the first token and on the line breaks of a
chat template nobody sees. That is the attention sink. It is a good finding
and a different argument, so the weights themselves are not in the sequence.

The sink turns up anyway, in the step before. The cloud is laid out along the
directions a real attention head reads with: not the whole 960-dimensional
embedding space, but the 64-dimensional subspace one head projects into
before asking which earlier word is close. Three heads are shown per
question, picked by how much of their attention lands on the question's own
words rather than on the template, and what they read is the arc of the step:

    layer  4 head 10  "How"   38%    layer 15 head 13  "does"  30%    layer 27 head  9  "fridge" 54%
    layer  5 head 12  "Why"   39%    layer 15 head 13  "Why"   59%    layer 23 head  5  "blue"   31%
    layer  4 head 10  "What"  27%    layer 15 head 13  "What"  50%    layer 29 head  8  "prime"  87%

Near the bottom of the stack a head is reading the question WORD. Near the
top it is reading the thing the question is about. The layout follows: by
layer 27, "cold" sits with ice, freezer, frost and chilly, and "keep" sits
with kept, retain and preserve.

Those three are not shown in a row and then explained. They are interleaved
with what they produce, because that is the shape of the thing: a
transformer holds a representation, reads across positions, holds it again,
reads again, thirty-two times. So the piece runs three rounds of the same
loop. The company a word keeps expands into a cloud along one head's
directions, holds, then contracts into rings ranked at the depth that head
works at, and the sentence itself never moves through any of it. Three of
thirty-two rounds, and the caption counts in the model's own numbering:
round 4, round 15, round 27. The other thing being skipped is the MLP after
each attention, which is real work and is not a change of neighbours.

Getting there meant throwing the first direction away. In several of these
heads one direction holds 99.8% of the variance, every word has a large
component along it, and it separates nothing; it is the sink machinery seen
from the other side. Drawn, the cloud is a line. The second, third and fourth
are what the page shows.

The finished answer stays explorable. Dragging along it swells the words back
open around your finger, restoring the alternatives and their percentages.

- [`into-the-network/live.js`](into-the-network/live.js) · a hand-written
  decode loop, because `generate()` does not return logits and the logits are
  the entire piece. One forward pass per word, KV cache threaded by hand, the
  full distribution read at every position before anything is sampled.
- [`build/into-the-network/engine.js`](build/into-the-network/engine.js) · the
  visualization: layout, the five steps, the fold into the cursor
- [`build/into-the-network/app.js`](build/into-the-network/app.js) · the chat
  interface and the word-by-word writer
- [`build/into-the-network/shell.html`](build/into-the-network/shell.html) ·
  page shell and styles
- `build/into-the-network/seeds.js` · recorded questions (generated data)

### What is real, and what is staging

Stated on the pages themselves, because the distinction is the point.

**Real:** the candidate words and their shares, from the model's full
distribution over all 49,152 tokens rather than a shortlist. The neighbourhoods
in recorded questions, which are nearest neighbours in the actual embedding
matrix, sampled one per direction so the whole neighbourhood shows rather than
its densest side. The four sets of axes in step three, which are principal
components 1-3, 4-6, 7-9 and 10-12 of the whole cloud's embeddings, with the
share of the variance each one carries printed in its own caption. The
branches, which are real continuations from a forced token. The surprisal
figures. The leave-one-out word weights.

**Staging:** the box, the collapse into the cursor, the spreading front. These
are devices for legibility and are named as such on the page.

### Building it

```
python build/capture-seeds.py    --model <a local SmolLM2 export> "Your question?"
python build/capture-ctx.py      --model <a local SmolLM2 export>
python build/capture-heads.py    --model <a local SmolLM2 export>
python build/capture-branches.py --model <a local SmolLM2 export>
python build/build-into-the-network.py
```

`capture-seeds.py` records a question offline against a local copy of the
model, reading the ONNX export and the tokenizer from disk so nothing is
downloaded. It pulls the embedding matrix straight out of the ONNX graph as an
initializer, so no PyTorch checkpoint is needed either.
`capture-heads.py` lays the cloud out along two real attention heads, running
every word through the model on its own and reading its key vector at the
chosen layer straight out of the KV cache the model hands back. Order matters:
it reads the pool `capture-ctx.py` writes, so run it after. `capture-axes.py`
came first and decomposes the whole cloud on principal components 1 through
12; the engine still falls back to it, but the published page drops its
hundred kilobytes for any question that has heads.
`capture-attn.py` gets at the attention weights, which this export
fuses into one op per layer: the op takes its post-rotary Q as a named tensor
and hands its K back with the KV cache, so adding the Q tensors as graph
outputs leaves only a matmul and a softmax to do by hand. `capture-branches.py` forces each of the likeliest words the model
did not use into its place and lets the model carry on, which is what makes the
finished answer forkable without a download.
`build-into-the-network.py` inlines the sources into the published page.

### Built with

- [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
  by Hugging Face, Apache-2.0. Fetched by the visitor's browser at runtime; no
  weights are stored in this repository.
- [Transformers.js](https://github.com/huggingface/transformers.js), Apache-2.0,
  loaded from a CDN at runtime.
- [three.js](https://threejs.org), MIT, loaded from a CDN at runtime.

The recorded data files (`runs.js`, `seeds.js`) are output produced by running
SmolLM2 and are included so the pages work without a download.

---

## License

The code in this repository is released under the MIT License (see
[LICENSE](LICENSE)). That covers:

- `into-the-network/`
- `word-network/`
- `build/`

**Not covered:** the personal and portfolio content of the site, which remains
© 2026 Clint Beharry, all rights reserved. That includes
`clintbeharry-resume.pdf`, the written portfolio copy in `data.js`, and the
images and video under `media/`, along with `og-image.png` and
`apple-touch-icon.png`.

Third-party components keep their own licenses, listed under "Built with"
above. None are vendored into this repository; all are fetched at runtime.
