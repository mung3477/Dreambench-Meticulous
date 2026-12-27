#!/usr/bin/env python3
"""Serve a local held-out comparison and persist human preferences."""
import argparse
import json
import mimetypes
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# Models/run root: H100 absolute path when present, else the repo-local models/.
ROOT = Path(os.environ.get('DREAMBENCH_MODELS_ROOT', '/dataset/woosung/models'))
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[2] / 'models'
DEFAULT_MANIFEST = ROOT / 'metmag-dpo-pairs_2026-11-18/pairs.jsonl'
DEFAULTS = [ROOT / f'{name}-heldout-generation_2026-11-18/results/images'
            for name in ('base', 'metmag', 'dinov2')]


def load_items(manifest, roots, split='test'):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    items, paths, seen = [], [], set()
    for row in rows:
        if row['split'] != split:
            continue
        identifier = row['id']
        parts = identifier.split('/')
        if len(parts) != 3 or any(not p or p in ('.', '..') or '\\' in p for p in parts) or identifier in seen:
            raise ValueError(f'Invalid or duplicate ID: {identifier}')
        seen.add(identifier)
        category, asin, variation = parts
        relative = Path(f'raw_meta_{category}') / asin / f'{variation}.png'
        paths.append([Path(row['original_reference'])] + [root / relative for root in roots])
        items.append({'id': identifier, 'prompt': row['prompt']})
    if not items:
        raise ValueError(f'No {split} examples found')
    return items, paths


PAGE = '''<!doctype html><html><head><meta charset="utf-8"><title>Held-out comparison</title>
<style>body{font-family:system-ui;margin:24px;background:#f6f7f9}select{max-width:75vw;padding:8px}button{padding:8px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:20px}.card{background:white;padding:10px;border-radius:8px}.image-wrap{position:relative;line-height:0}.card img{width:100%;height:auto}.lens{display:none;position:absolute;pointer-events:none;border:2px solid white;box-shadow:0 2px 8px #0009;border-radius:50%;box-sizing:border-box;background-repeat:no-repeat;background-color:#fff}.missing{padding:4em 0;color:#777;text-align:center;line-height:normal}#prompt{white-space:pre-wrap}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style></head>
<body><h1>Held-out comparison</h1><label id="dataset-control">Train subjects <select id="dataset"><option value="64">64</option><option value="192">192</option><option value="318">318</option></select></label> <label>Checkpoint <select id="step"><option>50</option><option>100</option><option>150</option><option selected>200</option><option>300</option><option>500</option></select></label> <label>Compare MetMag vs <select id="comparison"><option value="dinov2">DINO</option><option value="original">Original</option><option value="imagereward">ImageReward</option></select></label> <span id="pair-counts"></span> <span id="availability"></span><br><button id="prev">← 이전</button> <select id="item"></select> <button id="next">다음 →</button> <span id="count"></span><div class="grid" id="grid"></div><div id="evaluation"><p>MetMag vs <span id="opponent">DINO</span>: <button data-choice="metmag">MetMag is better</button> <button data-choice="opponent">Other is better</button> <button data-choice="tie">TIE</button> <span id="evaluation-status"></span></p></div><h3>Prompt</h3><p id="prompt"></p>
<script>
const labels=['Reference','Original (base)','MetMag DPO','DINO DPO'];let items=[];
function addMagnifier(image,wrap,group){const lens=document.createElement('div');lens.className='lens';wrap.append(lens);group.push({image,lens});function hide(){group.forEach(({lens})=>lens.style.display='none')}wrap.addEventListener('pointermove',e=>{if(!image.complete||!image.naturalWidth||e.pointerType==='touch')return;const r=image.getBoundingClientRect();if(!r.width||!r.height)return;const u=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),v=Math.max(0,Math.min(1,(e.clientY-r.top)/r.height));group.forEach(({image,lens})=>{if(!image.complete||!image.naturalWidth){lens.style.display='none';return}const rect=image.getBoundingClientRect(),x=u*rect.width,y=v*rect.height,size=Math.min(180,rect.width,rect.height),zoom=2.5;if(!size)return;const left=Math.max(0,Math.min(rect.width-size,x-size/2)),top=Math.max(0,Math.min(rect.height-size,y-size/2));Object.assign(lens.style,{display:'block',width:`${size}px`,height:`${size}px`,left:`${left}px`,top:`${top}px`,backgroundImage:`url("${image.src}")`,backgroundSize:`${rect.width*zoom}px ${rect.height*zoom}px`,backgroundPosition:`${size/2-x*zoom}px ${size/2-y*zoom}px`})})});wrap.addEventListener('pointerleave',hide)}
function show(){let n=+document.querySelector('#item').value; document.querySelector('#count').textContent=`${n+1} / ${items.length}`;document.querySelector('#prompt').textContent=items[n].prompt;let grid=document.querySelector('#grid');grid.replaceChildren();const generated=[];const step=document.querySelector('#step').value,select=document.querySelector('#dataset'),dataset=select.parentElement.style.display==='none'?null:select.value,comparison=document.querySelector('#comparison').value;const other={dinov2:'DINO',original:'Original',imagereward:'ImageReward'}[comparison];document.querySelector('#opponent').textContent=other;document.querySelector('[data-choice="opponent"]').textContent=other+' is better';document.querySelector('#availability').textContent=`${dataset?dataset+' subjects · ':''}${step} step`;labels.forEach((label,j)=>{if(j===3&&comparison==='imagereward')label='ImageReward DPO';let card=document.createElement('div');card.className='card';let title=document.createElement('h3');title.textContent=label;card.append(title);let wrap=document.createElement('div');wrap.className='image-wrap';let image=document.createElement('img');image.alt=label;image.onerror=()=>{let msg=document.createElement('div');msg.className='missing';msg.textContent='이미지 없음 / 생성 대기';wrap.replaceChildren(msg)};image.src=`/image/${n}/${j}?${dataset?`dataset=${dataset}&`:''}step=${step}&comparison=${comparison}&t=${Date.now()}`;wrap.append(image);addMagnifier(image,wrap,j===0?[]:generated);card.append(wrap);grid.append(card)});loadEvaluation()}
function context(){const select=document.querySelector('#dataset');return {index:+document.querySelector('#item').value,step:document.querySelector('#step').value,dataset:select.parentElement.style.display==='none'?null:select.value,comparison:document.querySelector('#comparison').value}}
let evalVersion=0;
async function loadEvaluation(){const version=++evalVersion,c=context(),status=document.querySelector('#evaluation-status');status.textContent='불러오는 중';document.querySelectorAll('[data-choice]').forEach(b=>b.disabled=true);try{const q=new URLSearchParams({index:c.index,step:c.step,comparison:c.comparison});if(c.dataset)q.set('dataset',c.dataset);const r=await fetch('/evaluation?'+q);if(!r.ok)throw Error();const v=await r.json();if(version!==evalVersion)return;status.textContent=v.choice?'선택: '+v.choice:'미평가';document.querySelectorAll('[data-choice]').forEach(b=>{b.disabled=!v.available;b.style.fontWeight=(b.dataset.choice===v.choice||(b.dataset.choice==='opponent'&&v.choice===c.comparison))?'bold':''})}catch(e){if(version===evalVersion)status.textContent='평가를 불러올 수 없음'}}
document.querySelectorAll('[data-choice]').forEach(b=>b.onclick=async()=>{const c=context(),version=++evalVersion,status=document.querySelector('#evaluation-status');document.querySelectorAll('[data-choice]').forEach(x=>x.disabled=true);status.textContent='저장 중';try{const r=await fetch('/evaluation',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...c,choice:b.dataset.choice})});if(!r.ok)throw Error();if(version===evalVersion)loadEvaluation()}catch(e){if(version===evalVersion){status.textContent='저장 실패';document.querySelectorAll('[data-choice]').forEach(x=>x.disabled=false)}}});
function showCounts(){const select=document.querySelector('#dataset');if(select.parentElement.style.display==='none')return;fetch('/pair-counts').then(r=>r.ok?r.json():{}).then(counts=>{const c=counts[select.value];document.querySelector('#pair-counts').textContent=c?`학습 pair: MetMag ${c.metmag}, DINO ${c.dinov2}`:'학습 pair: 구축 대기'})}
document.querySelector('#dataset').onchange=()=>{show();showCounts()};document.querySelector('#step').onchange=show;document.querySelector('#comparison').onchange=show;
fetch('/items').then(r=>r.json()).then(data=>{items=data;let sel=document.querySelector('#item');items.forEach((x,i)=>{let o=document.createElement('option');o.value=i;o.textContent=x.id;sel.append(o)});sel.onchange=show;document.querySelector('#prev').onclick=()=>{sel.value=Math.max(0,+sel.value-1);show()};document.querySelector('#next').onclick=()=>{sel.value=Math.min(items.length-1,+sel.value+1);show()};show();showCounts()});
</script></body></html>'''


def make_handler(items, paths, labels=None, variants=None, pair_counts=None, evaluation_db=None):
    if labels is None:
        labels = ['Reference', 'Original (base)', 'MetMag DPO', 'DINO DPO']
    page = PAGE.replace("const labels=['Reference','Original (base)','MetMag DPO','DINO DPO']", f'const labels={json.dumps(labels)}')
    if variants is None or not any(isinstance(key, tuple) for key in variants):
        page = page.replace('id="dataset-control"', 'id="dataset-control" style="display:none"')
    if len(labels) == 2:
        page = page.replace('id="dataset-control"', 'id="dataset-control" style="display:none"')
        page = page.replace('repeat(4,minmax(0,1fr))', 'repeat(2,minmax(0,1fr))')
    elif len(labels) == 3:
        page = page.replace('id="dataset-control"', 'id="dataset-control" style="display:none"')
        page = page.replace('repeat(4,minmax(0,1fr))', 'repeat(3,minmax(0,1fr))')
    def evaluation_context(index, dataset, step, comparison='dinov2'):
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(items):
            raise ValueError('Invalid item')
        if comparison not in ('dinov2', 'original', 'imagereward'):
            raise ValueError('Invalid comparison')
        if variants is None:
            # A fixed-roots viewer has no real checkpoint selector.
            roots = paths[index][-2:]
            dataset, step = None, None
        else:
            key = (dataset, step) if dataset is not None else step
            if key not in variants:
                raise ValueError('Unavailable checkpoint')
            category, asin, variation = items[index]['id'].split('/')
            relative = Path(f'raw_meta_{category}') / asin / f'{variation}.png'
            roots = [root / relative for root in variants[key][-2:]]
        if comparison == 'original':
            if len(paths[index]) < 2:
                raise ValueError('Original image unavailable')
            roots[1] = paths[index][1]
        elif comparison == 'imagereward':
            if dataset != '318' or step not in ('50', '100', '150', '200'):
                raise ValueError('ImageReward checkpoint unavailable')
            category, asin, variation = items[index]['id'].split('/')
            roots[1] = ROOT / 'metmag-dinov2-flow-dpo-scale318_2026-11-18' / f'heldout-test-{step}step_2026-11-18' / 'imagereward/images' / f'raw_meta_{category}' / asin / f'{variation}.png'
        if len(roots) != 2:
            raise ValueError('Comparison images unavailable')
        return {'item_id': items[index]['id'], 'dataset': dataset, 'step': step,
                'metmag_image': str(roots[0].resolve()), 'dinov2_image': str(roots[1].resolve()),
                'available': all(p.is_file() for p in roots)}

    def connect():
        db = sqlite3.connect(str(evaluation_db), timeout=30)
        db.execute('CREATE TABLE IF NOT EXISTS evaluations (id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, item_id TEXT NOT NULL, dataset TEXT, step TEXT, metmag_image TEXT NOT NULL, dinov2_image TEXT NOT NULL, choice TEXT NOT NULL)')
        return db

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/':
                body, content_type = page.encode(), 'text/html; charset=utf-8'
            elif route == '/items':
                body, content_type = json.dumps(items, ensure_ascii=False).encode(), 'application/json; charset=utf-8'
            elif route == '/pair-counts' and pair_counts is not None:
                body, content_type = json.dumps(pair_counts).encode(), 'application/json; charset=utf-8'
            elif route == '/evaluation' and evaluation_db is not None:
                try:
                    q = parse_qs(urlsplit(self.path).query)
                    ctx = evaluation_context(int(q['index'][0]), q.get('dataset', [None])[0], q.get('step', [None])[0], q.get('comparison', ['dinov2'])[0])
                    with closing(connect()) as db:
                        result = db.execute('SELECT choice FROM evaluations WHERE item_id=? AND metmag_image=? AND dinov2_image=? ORDER BY id DESC LIMIT 1', (ctx['item_id'], ctx['metmag_image'], ctx['dinov2_image'])).fetchone()
                    body = json.dumps({'choice': result[0] if result else None, 'available': ctx['available']}).encode()
                    content_type = 'application/json; charset=utf-8'
                except (KeyError, ValueError, OSError, sqlite3.Error):
                    self.send_error(400)
                    return
            elif route.startswith('/image/'):
                try:
                    _, _, index, column = route.split('/')
                    i, j = int(index), int(column)
                    if i < 0 or j < 0 or j >= len(labels):
                        raise ValueError
                    if variants is not None:
                        query = parse_qs(urlsplit(self.path).query)
                        step = query.get('step', ['200'])[0]
                        dataset = query.get('dataset', [None])[0]
                        roots = variants.get((dataset, step)) if dataset is not None else variants.get(step)
                        if roots is None:
                            raise ValueError('Unavailable checkpoint')
                        if dataset is not None and j < 2:
                            path = paths[i][j]
                        elif dataset is not None and j == 3 and query.get('comparison', ['dinov2'])[0] == 'imagereward':
                            path = Path(evaluation_context(i, dataset, step, 'imagereward')['dinov2_image'])
                        elif dataset is not None:
                            category, asin, variation = items[i]['id'].split('/')
                            path = roots[j - 2] / f'raw_meta_{category}' / asin / f'{variation}.png'
                        else:
                            category, asin, variation = items[i]['id'].split('/')
                            path = roots[j] / f'raw_meta_{category}' / asin / f'{variation}.png'
                    else:
                        path = paths[i][j]
                    body = path.read_bytes()
                    content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
                except (ValueError, IndexError, OSError):
                    self.send_error(404)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/evaluation' or evaluation_db is None:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Invalid request')
                data = json.loads(self.rfile.read(length))
                choice = data['choice']
                comparison = data.get('comparison', 'dinov2')
                if choice == 'opponent':
                    choice = comparison
                if choice not in ('metmag', comparison, 'tie'):
                    raise ValueError('Invalid choice')
                ctx = evaluation_context(data['index'], data.get('dataset'), data.get('step'), comparison)
                if not ctx['available']:
                    raise ValueError('Comparison images unavailable')
                with closing(connect()) as db, db:
                    db.execute('INSERT INTO evaluations(timestamp,item_id,dataset,step,metmag_image,dinov2_image,choice) VALUES (?,?,?,?,?,?,?)', (datetime.now(timezone.utc).isoformat(), ctx['item_id'], ctx['dataset'], ctx['step'], ctx['metmag_image'], ctx['dinov2_image'], choice))
            except (KeyError, TypeError, ValueError, OSError, sqlite3.Error, json.JSONDecodeError):
                self.send_error(400)
                return
            body = b'{"saved":true}'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    for name, default in zip(('base', 'metmag', 'dino'), DEFAULTS):
        parser.add_argument(f'--{name}-images', type=Path, default=default)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--validation-checkpoints', action='store_true', help='Show validation images across 50, 200 and 500 updates')
    parser.add_argument('--scale-checkpoints', action='store_true', help='Select dataset size and held-out checkpoint')
    parser.add_argument('--evaluation-db', type=Path, default=ROOT / 'human-evaluation.sqlite3', help='SQLite file for preference history')
    args = parser.parse_args()
    labels = ['MetMag DPO', 'DINO DPO']
    variants = None
    pair_counts = None
    if args.validation_checkpoints:
        variants = {}
        for step in ('50', '200', '500'):
            variants[step] = [ROOT / f'{name}-val-{step}_2026-11-18/results/images'
                              for name in ('metmag', 'dinov2')]
        items, paths = load_items(args.manifest, [], split='val')
    elif args.scale_checkpoints:
        labels = ['Reference', 'Original (base)', 'MetMag DPO', 'DINO DPO']
        variants = {}
        for size in ('64', '192', '318'):
            root = ROOT / f'metmag-dinov2-flow-dpo-scale{size}_2026-11-18'
            steps = ('100', '200', '300') if size in ('64', '192') else ('50', '100', '150', '200')
            for step in steps:
                result = root / f'heldout-test-{step}step_2026-11-18'
                variants[(size, step)] = [result / 'metmag/images', result / 'dinov2/images']
        base_images = ROOT / 'metmag-dinov2-flow-dpo-scale64_2026-11-18/heldout-test-200step_2026-11-18/base/images'
        items, paths = load_items(args.manifest, [base_images], split='test')
        pair_counts = {}
        for size in ('64', '192', '318'):
            audit = ROOT / f'metmag-dinov2-flow-dpo-scale{size}_2026-11-18/pairs/audit.json'
            try:
                data = json.loads(audit.read_text())
                pair_counts[size] = data.get('matched_pairs_per_reward', data.get('pairs', {}))
            except (OSError, ValueError, KeyError):
                pass
    else:
        labels = ['Reference', 'Original (base)', 'MetMag DPO', 'DINO DPO']
        items, paths = load_items(args.manifest, [args.base_images, args.metmag_images, args.dino_images])
    server = ThreadingHTTPServer((args.host, args.port), make_handler(items, paths, labels, variants, pair_counts, args.evaluation_db))
    print(f'Comparison viewer: http://{args.host}:{server.server_port} ({len(items)} items)', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
