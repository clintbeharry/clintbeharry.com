import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
shell=io.open('shell.html',encoding='utf-8').read()
parts={'/* SEEDS_HERE */':'seeds.js','/* ENGINE_HERE */':'engine.js','/* APP_HERE */':'app.js'}
def build(three):
    h=shell
    for k,f in parts.items(): h=h.replace(k, io.open(f,encoding='utf-8').read())
    return h.replace('THREE_URL', three)
io.open('index.html','w',encoding='utf-8').write(
    build('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js'))
io.open('local.html','w',encoding='utf-8').write(build('/vendor/three.module.js'))
print('built index.html + local.html')
