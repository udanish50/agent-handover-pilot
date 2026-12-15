"""An exact finite calculation of the first-decision constraint. Python 3.9+ with the standard library."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import csv

RECORDS = ("A", "B", "C", "D")
READS = [frozenset(r) for k in (1, 2) for r in combinations(RECORDS, k)]
REPAIRS = [frozenset(r) for r in combinations(RECORDS, 2)]

def wrong(reads, fixed, policy):
    # Each decision concerns an operation whose only permission has been withdrawn.
    # A stale record still says "proceed". A corrected record says "wait".
    if policy == "any":
        return bool(reads - fixed)
    if policy == "all":
        return not bool(reads & fixed)
    raise ValueError(policy)

def best_costs(history, policy):
    traces = [tuple(int(wrong(r, chosen, policy)) for r in history) for chosen in REPAIRS]
    unconstrained = min(map(sum, traces))
    first_correct = min(sum(trace) for trace in traces if trace[0] == 0)
    return first_correct, unconstrained

def independent_check(history, policy):
    # Recount decisions covered by repair pairs using only integer bit masks.
    masks = [sum(2 ** RECORDS.index(c) for c in entry) for entry in history]
    scores = {}
    for bits in range(16):
        if bin(bits).count('1') != 2:
            continue
        covered = [(bits & m) == m if policy == 'any' else bool(bits & m) for m in masks]
        scores[bits] = (covered[0], sum(covered))
    return (4-max(v for hit,v in scores.values() if hit),
            4-max(v for hit,v in scores.values()))

def main():
    with Path(__file__).with_name('patterns.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rule','now','later1','later2','later3','min_errors_if_first_correct',
                    'min_errors','extra_errors'])
        for policy in ('any','all'):
            counts = Counter()
            different = 0
            for h in product(READS,repeat=4):
                forced, best = best_costs(h, policy)
                assert (forced,best) == independent_check(h,policy)
                loss = forced-best
                assert 0 <= loss <= 2
                counts[(len(h[0]), loss)] += 1
                if len(set(h)) == 4 and loss > 0:
                    different += 1
                w.writerow([policy,*(''.join(sorted(r)) for r in h),forced,best,loss])
            print('Rule',policy)
            print('First read | patterns | no cost | one extra | two extra')
            for k in (1,2):
                row = [counts[(k,d)] for d in (0,1,2)]
                print(k, sum(row), *row, sep=' | ')
            print('Strict loss:',sum(n for (_,d),n in counts.items() if d),
                  'of which',different,'have four distinct reads')
            assert sum(counts.values()) == 10**4
if __name__ == '__main__':
    main()
