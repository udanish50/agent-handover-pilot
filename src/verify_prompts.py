"""Reconstruct every rendered chat prompt and validate the stored token lengths and hashes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
from transformers import AutoTokenizer

from cases import HOME, ROOT, cases, key
from views import one_note


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=ROOT / 'results')
    args = ap.parse_args()
    for model in ('qwen', 'gemma'):
        tokenizer = AutoTokenizer.from_pretrained(HOME/'models'/model, local_files_only=True)
        for folder, generate, n in [('', cases, 3080), ('views', one_note, 2240)]:
            file = args.input / folder / (model+'.jsonl')
            output = [json.loads(s) for s in file.read_text().splitlines()]
            lookup = {key(r):r for r in output}
            assert len(lookup) == len(output) == n
            for item in generate():
                row = lookup.pop(key(item))
                messages = [{'role':'user','content':item['prompt']}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                    enable_thinking=False, add_generation_prompt=True)
                assert sha256(prompt.encode()).hexdigest() == row['prompt_sha256']
                tokens = tokenizer.apply_chat_template(messages, tokenize=True,
                                    enable_thinking=False, add_generation_prompt=True)
                assert len(tokens)==row['length']
            assert not lookup
            print(model,folder or 'main',n,'rendered prompts and token counts verified')


if __name__ == '__main__':
    main()
