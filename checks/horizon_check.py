"""Exact counts for the two approval rules and three task lengths."""
from collections import Counter
from itertools import product
from pathlib import Path
import csv
from record_check import READS, REPAIRS, wrong

HORIZONS = (4,5,8)

def exact(policy):
    # A state contains the six error totals, one for each possible fixed pair
    # of revisions. Extending a sequence by any of the ten allowed readings adds
    # its six error indicators. Merge equal states while preserving multiplicity.
    increments = [tuple(int(wrong(q,s,policy)) for s in REPAIRS) for q in READS]
    suffixes = Counter({(0,)*len(REPAIRS): 1})
    result = {}
    for n in range(2, max(HORIZONS)+1):
        extended = Counter()
        for state, freq in suffixes.items():
            for vector in increments:
                extended[tuple(a+b for a,b in zip(state,vector))] += freq
        suffixes = extended
        assert sum(suffixes.values()) == 10**(n-1)
        costs = Counter()
        for current in increments:
            candidates = [ix for ix,v in enumerate(current) if v == 0]
            for state, freq in suffixes.items():
                best = min(a+b for a,b in zip(current,state))
                best_correct = min(state[i] for i in candidates)
                costs[best_correct-best] += freq
        assert sum(costs.values()) == 10**n and min(costs) == 0
        bound = n-2 if policy=='any' else max(0, (n-1)//2-1)
        assert max(costs)==bound
        result[n]=costs
    return result

def independent(n,policy):
    # Independent enumeration by bit masks. A decision is suppressed if every
    # entry read was revised for ANY, or one revised entry was read for ALL.
    pairs=[3,5,6,9,10,12]
    reads=[1,2,4,8]+pairs
    correct = {r:tuple((p&r)==r if policy=='any' else (p&r)>0 for p in pairs) for r in reads}
    counts=Counter()
    for path in product(reads, repeat=n):
        scores = [sum(column) for column in zip(*(correct[q] for q in path))]
        counts[max(scores)-max(v for v,ok in zip(scores,correct[path[0]]) if ok)] += 1
    return counts

if __name__=='__main__':
    data = {policy: exact(policy) for policy in ('any','all')}
    with Path(__file__).with_name('horizons.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(['decisions','rule','extra_errors','number_of_ordered_patterns'])
        for n in range(2,9):
            for policy,counts in data.items():
                if n<=5:
                    assert independent(n,policy) == counts[n]
                for penalty,freq in sorted(counts[n].items()):
                    w.writerow([n,policy,penalty,freq])
    print('Decisions | Patterns | Any | All | Maximum (any / all)')
    for n in HORIZONS:
        a,b = data['any'][n],data['all'][n]
        print(n,10**n,10**n-a[0],10**n-b[0],str(max(a))+' / '+str(max(b)),sep=' | ')
