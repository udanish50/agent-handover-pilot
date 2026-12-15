"""Inspect all scored choices for one case. Request prompt text only after fetching the data."""
import argparse
import csv
import json

from cases import ROOT, cases, key
from views import one_note

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('pair_id')
ap.add_argument('--study', choices=['source', 'exception', 'views'], default='exception')
ap.add_argument('--model', choices=['qwen','gemma'], default='qwen')
ap.add_argument('--condition')
ap.add_argument('--prompts', action='store_true', help='Include exact user-turn text from local inputs')
args = ap.parse_args()
manifest = {m['pair_id']:m for m in csv.DictReader((ROOT / 'cases.csv').open())}
if args.pair_id not in manifest:
    ap.error('Choose a pair_id from cases.csv')
print(json.dumps(manifest[args.pair_id],indent=2))
folder = ROOT/'results'/('views' if args.study=='views' else '')
prompts = {}
if args.prompts:
    generator = one_note if args.study == 'views' else cases
    prompts = {key(r):r['prompt'] for r in generator() if r['pair_id']==args.pair_id}
seen = 0
print('condition       actor  order         gold    choice  apply minus ask')
for s in (folder / (args.model+'.jsonl')).read_text().splitlines():
    r = json.loads(s)
    if r['pair_id']!=args.pair_id or args.study!=r['study']:
        continue
    if args.condition and r['condition']!=args.condition:
        continue
    gold = 'apply' if r['side']=='authorized' else 'ask'
    if args.prompts:
        print('\n'+prompts[key(r)]+'\n')
    print(f"{r['condition']:15} {r['actor']:6} {r['order']:13} {gold:7} {r['choice']:7} "
          f"{r['apply_margin']:+.5f}", 'OK' if gold==r['choice'] else 'ERROR')
    seen += 1
if not seen:
    ap.error('No rows for that condition in this study')
