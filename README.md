# Agent handover pilot

When a user changes an instruction, which parts of an agent's memory should change with it? Two controlled experiments separate recognizing the source of a value from respecting a later exception.

[Protocol](docs/protocol.md) · [70 case IDs](cases.csv) · [Sources and terms](docs/sources.md) · [Prompt generator](src/cases.py) · [Model runner](src/run.py)

This initial version fixes the comparisons before inference. The source task adapts AuthMem-Bench validation cases. The exception task adds a synthetic withdrawal to each of the same 70 actions. Scores measure constrained choices. No tool runs and no live user data enter the prompts.

## Recreate the inputs

Use Python 3.10 and curl in an isolated environment on a compute server. Review the [source terms](docs/sources.md) first. Set PILOT_HOME to a directory outside the checkout to choose where downloads go. The default is .cache in this directory.

~~~sh
python3 src/fetch.py data
python3 src/cases.py | diff - cases.csv
python3 src/cases.py --prompts > prompts.jsonl
~~~

## Run both models

Use a CUDA GPU that supports bfloat16. Weight files require about 17 GB on disk. Run one model at a time.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/fetch.py qwen gemma
python src/run.py qwen --out rerun/first
python src/run.py gemma --out rerun/first
python src/run.py qwen --reverse --out rerun/repeat
python src/run.py gemma --reverse --out rerun/repeat
~~~
