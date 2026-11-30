import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
shell=io.open('shell.html',encoding='utf-8').read()
parts={'/* SEEDS_HERE */':'seeds.js','/* ENGINE_HERE */':'engine.js','/* APP_HERE */':'app.js'}
import json
def trim(src):
    """the same cut the repo's build makes, so what is tested here is what
       ships: a question that has real attention heads does not also carry
       the whole-space components step three stopped reading"""
    i=src.index('=')+1
    head,seeds=src[:i],json.loads(src[i:].rstrip().rstrip(';'))
    for g in seeds:
        if g.get('heads',{}).get('ax'):
            g.pop('axes',None); g.pop('var',None)
    return head+json.dumps(seeds,separators=(',',':'))+';\n'
def build(three):
    h=shell
    for k,f in parts.items():
        t=io.open(f,encoding='utf-8').read()
        if f=='seeds.js': t=trim(t)
        h=h.replace(k,t)
    return h.replace('THREE_URL', three)
io.open('index.html','w',encoding='utf-8').write(
    build('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js'))
io.open('local.html','w',encoding='utf-8').write(build('/vendor/three.module.js'))
print('built index.html + local.html')
