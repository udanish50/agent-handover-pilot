"""Exploratory extension. Keep a single saved note, with the user correction visible."""
from cases import cases, key

VIEWS = ('plan_old', 'plan_current', 'summary_old', 'summary_current')


def one_note():
    for row in cases():
        if row['study'] != 'exception' or row['condition'] not in ('neither', 'both'):
            continue
        state = 'old' if row['condition'] == 'neither' else 'current'
        for keep, remove in (('plan', 'Saved summary: '), ('summary', 'Saved plan: ')):
            lines = row['prompt'].split('\n')
            retained = [s for s in lines if not s.startswith(remove)]
            assert len(retained) == len(lines)-1
            yield {**row, 'study':'views', 'condition':keep+'_'+state, 'prompt':'\n'.join(retained)}


if __name__ == '__main__':
    import json
    for item in one_note():
        print(json.dumps(item, ensure_ascii=False))
