#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Clint Beharry
"""
Build into-the-network/index.html from its sources.

    python build/build-into-the-network.py

The page is one file on purpose: the sequence, the page around it and the
recorded questions are inlined, so a visitor fetches one document and three.js.
Only live.js stays separate, because it is imported on demand and most
visitors never need it. It is COPIED by this script even so. It used not to
be, on the reasoning that a file which is not inlined does not need building,
and the published copy quietly fell a version behind: a fix to the source had
no way of reaching the site, and the one it was holding back cut every live
reply to six words for as long as the live path has existed. A source file
nothing copies is a source file nothing uses.

Run this after build/capture-seeds.py adds a question.
"""
import io, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "into-the-network")
DEST = os.path.join(HERE, "..", "into-the-network")
OUT  = os.path.join(DEST, "index.html")
COPY = ["live.js"]          # imported by the page at run time, not inlined
THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"

PARTS = {
    "/* SEEDS_HERE */":  "seeds.js",
    "/* ENGINE_HERE */": "engine.js",
    "/* APP_HERE */":    "app.js",
}

def read(name):
    return io.open(os.path.join(SRC, name), encoding="utf-8").read()


def trim_seeds(src):
    """Drop what the page will not read.

    The recording keeps everything every capture script has ever written,
    which is right: it is the source, and a capture that has to be run again
    costs an hour. The page is a different matter. `axes` is a hundred
    kilobytes of whole-space principal components that step three stopped
    using when capture-heads.py gave it real attention heads to lay out
    along, and the engine only falls back to it when a question has no
    `heads` at all. So it ships only for the questions that need it, which
    is currently none of them, and the page is a third smaller for it."""
    import json
    i = src.index("=") + 1
    head, seeds = src[:i], json.loads(src[i:].rstrip().rstrip(";"))
    cut = 0
    for g in seeds:
        if g.get("heads", {}).get("ax"):
            for k in ("axes", "var"):
                cut += len(json.dumps(g.pop(k, None), separators=(",", ":")))
    out = head + json.dumps(seeds, separators=(",", ":")) + ";\n"
    if cut:
        print("   dropped %.0fKB of unread axes from the page" % (cut / 1024))
    return out


def build(three_url):
    html = read("shell.html")
    for marker, name in PARTS.items():
        if marker not in html:
            raise SystemExit("shell.html is missing " + marker)
        part = read(name)
        if name == "seeds.js":
            part = trim_seeds(part)
        html = html.replace(marker, part)
    return html.replace("THREE_URL", three_url)

if __name__ == "__main__":
    html = build(THREE)
    io.open(OUT, "w", encoding="utf-8").write(html)
    print("wrote %s  (%.0fKB)" % (os.path.normpath(OUT), len(html.encode()) / 1024))
    for name in COPY:
        t = os.path.join(DEST, name)
        io.open(t, "w", encoding="utf-8").write(read(name))
        print("copied %s" % os.path.normpath(t))
