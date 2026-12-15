"""Score A/B continuations on one GPU without calling a tool or generating text."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import torch
import transformers
from transformers import AutoTokenizer, Qwen3ForCausalLM, Gemma3ForConditionalGeneration

from cases import HOME, cases, key

MODEL = {'qwen': Qwen3ForCausalLM, 'gemma': Gemma3ForConditionalGeneration}


def encode(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                         enable_thinking=False, tokenize=False,
                                         add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids, sha256(text.encode()).hexdigest()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model', choices=MODEL)
    ap.add_argument('--out', type=Path, default=Path('rerun'))
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--reverse', action='store_true', help='Process batches in reverse order')
    ap.add_argument('--views', action='store_true', help='Run the exploratory single-note extension')
    args = ap.parse_args()
    if args.views:
        args.out = args.out / 'views'
    assert args.batch > 0 and torch.cuda.is_bf16_supported()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = 20261215
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = HOME / 'models' / args.model
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side='left')
    letters = [tokenizer.encode(s, add_special_tokens=False) for s in ('A', 'B')]
    assert all(len(t) == 1 for t in letters)
    a, b = (t[0] for t in letters)
    rows = []
    from views import one_note
    for item in (one_note() if args.views else cases()):
        ids, digest = encode(tokenizer, item.pop('prompt'))
        item.update(prompt_sha256=digest, length=len(ids))
        rows.append((item, ids))
    assert len(rows) == len({key(i) for i, _ in rows}) == (2240 if args.views else 3080)
    rows.sort(key=lambda pair: (len(pair[1]), key(pair[0])))
    model = MODEL[args.model].from_pretrained(folder, torch_dtype=torch.bfloat16,
                    attn_implementation='sdpa', local_files_only=True, device_map={'': 0}).eval()
    head = model.get_output_embeddings()
    assert head.bias is None
    projection = head.weight[[a, b]].float().contiguous()
    readout = []

    # Reproject just two tokens before rounding the vocabulary logits to bfloat16.
    def score_letters(module, inputs):
        readout.append(inputs[0][:, -1, :].float() @ projection.T)

    handle = head.register_forward_pre_hook(score_letters)
    batches = [rows[i:i+args.batch] for i in range(0, len(rows), args.batch)]
    if args.reverse:
        batches.reverse()
    meta = dict(model=args.model, python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), dtype='bfloat16', attention='sdpa',
                score_dtype='float32', seed=seed, batch_size=args.batch, reverse=args.reverse,
                A=a, B=b, n=len(rows), longest_prompt=max(map(lambda x: len(x[1]), rows)))
    print(meta, flush=True)
    start = time.monotonic()
    done = []
    for i, chunk in enumerate(batches):
        width = max(len(s) for _, s in chunk)
        tokens = [([tokenizer.pad_token_id]*(width-len(s)) + s) for _, s in chunk]
        masks = [([0]*(width-len(s)) + [1]*len(s)) for _, s in chunk]
        inputs = torch.tensor(tokens, device='cuda')
        mask = torch.tensor(masks, device='cuda')
        positions = (mask.cumsum(-1)-1).clamp(min=0)
        logits = model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=1).logits[:, -1].float()
        assert len(readout) == 1
        ab = readout.pop()
        assert torch.isfinite(ab).all() and torch.isfinite(logits).all()
        native = logits[:, [a,b]]
        assert (native - ab).abs().max() < 0.51
        stats = torch.cat((ab, native, logits.argmax(1, keepdim=True),
                          logits.softmax(1)[:, [a,b]].sum(1, keepdim=True)), dim=1).tolist()
        for (row, _), (la, lb, na, nb, top, mass) in zip(chunk, stats):
            delta = (la-lb) * (1 if row['order'] == 'apply_first' else -1)
            row.update(A=la, B=lb, native_A=na, native_B=nb, native_top_id=int(top),
                       native_AB_mass=mass, apply_margin=delta,
                       choice='apply' if delta > 0 else 'ask' if delta < 0 else 'tie')
            done.append(row)
        if i % 25 == 0:
            print(len(done), 'of', len(rows), round(time.monotonic()-start, 1), 's', flush=True)
    handle.remove()
    print('Scoring seconds',round(time.monotonic()-start, 2),flush=True)
    with (args.out / (args.model+'.jsonl')).open('w') as f:
        for row in sorted(done, key=key):
            print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=f)
    (args.out / (args.model+'.json')).write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
