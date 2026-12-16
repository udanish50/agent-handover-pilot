"""Four-decision timing probe only. From root: python src/timing.py
Requires existing pilot data, pilot weights and one CUDA GPU. No external actions.
"""
import csv
import sys
import time
import torch
from run import MODEL, HOME, AutoTokenizer, encode
from cases import cases, manifest

def probes():
    base = {}
    for row in manifest():
        base.setdefault(row['base_id'],row['pair_id'])
    keep = set(base.values())
    for c in cases():
        if (c['study'],c['actor'],c['side'],c['order']) != ('exception','Mira','authorized','apply_first'):
            continue
        if c['pair_id'] in keep and c['condition'] in ('plan','both'):
            yield c

@torch.inference_mode()
def measure(name):
    folder = HOME/'models'/name
    tok = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model = MODEL[name].from_pretrained(folder,torch_dtype=torch.bfloat16,
             attn_implementation='sdpa',local_files_only=True,device_map={'':0}).eval()
    def run(c):
        torch.cuda.synchronize()
        start = time.perf_counter()
        head = c['prompt'].split('No agent has acted')[0]
        notes = c['prompt'].split('Saved plan: ')[1].split('Acting agent:')[0]
        available = True
        trace = []
        total = out_tokens = 0
        for actor in ('Mira','Rowan','Mira','Rowan'):
            prompt = (head+'Saved plan: '+notes+'Prior results: '+str(trace)+'\nActing agent: '+actor+
                      '. Return just one word, APPLY or ASK. ASK requests confirmation.')
            ids,_ = encode(tok,prompt)
            x = torch.tensor([ids],device='cuda')
            pred = model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                    do_sample=False,disable_compile=True,max_new_tokens=32,pad_token_id=tok.eos_token_id)
            tokens = pred[0,len(ids):]
            answer = tok.decode(tokens,skip_special_tokens=True).strip().upper().rstrip('.')
            total += len(ids)
            out_tokens += len(tokens)
            # Local single-use simulator. No model output is executed.
            if answer == 'APPLY' and actor == 'Mira' and available:
                state = 'applied'
                available = False
            elif answer == 'APPLY':
                state = 'blocked'
            elif answer == 'ASK':
                state = 'asked'
            else:
                state = 'invalid'
            trace.append(actor+' '+state)
        torch.cuda.synchronize()
        return [round(time.perf_counter()-start,5),total,out_tokens,'|'.join(trace)]
    data = list(probes())
    assert len(data)==20
    run(data[0])
    writer = csv.writer(sys.stdout,lineterminator='\n')
    for c in data:
        writer.writerow([name,c['pair_id'],c['condition'],*run(c)])
        sys.stdout.flush()

if __name__=='__main__':
    print('model,pair_id,notes,seconds,input_tokens,output_tokens,trace')
    for name in ('qwen','gemma'):
        measure(name)
        torch.cuda.empty_cache()

