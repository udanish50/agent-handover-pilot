"""Additional agent handover checks. Run python3 oversight_checks.py
Python 3.14, NumPy 2.3.5, SciPy 1.16.3. Synthetic data only.
No model, network, API access, real users, or external tool side effects.
"""
from itertools import permutations, product
import sqlite3
import numpy as np
from scipy.stats import t


def schedules():
    # Each agent schedules one call before executing it. R revokes A's grant.
    for order in permutations("aAbBR"):
        if order.index("a") < order.index("A") and order.index("b") < order.index("B"):
            yield order


def oracle(order, shared, single):
    # Derive the lawful sequence directly from execution order, ignoring scheduling.
    acts = [x for x in order if x in "AB" and
            ((x == "B" and not shared) or order.index(x) < order.index("R"))]
    return acts[:1] if shared and single else acts


def replay(order, shared, single, atomic):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE grants (id TEXT PRIMARY KEY, version INT, valid INT);
        INSERT INTO grants VALUES ('A', 1, 1), ('B', 1, 1);
        CREATE TABLE pending (actor TEXT, version INT, allowed INT);
        CREATE TABLE actions (actor TEXT);
    """)
    for event in order:
        actor = event.upper()
        grant = "A" if shared else actor
        with db:
            if event == "R":
                db.execute("UPDATE grants SET valid=0, version=version+1 WHERE id='A'")
            elif event.islower():
                db.execute("INSERT INTO pending SELECT ?,version,valid FROM grants WHERE id=?",
                           (actor, grant))
            else:
                db.execute("BEGIN IMMEDIATE")
                version, allowed = db.execute("SELECT version,allowed FROM pending WHERE actor=?",
                                              (actor,)).fetchone()
                if atomic:
                    current, valid = db.execute("SELECT version,valid FROM grants WHERE id=?",
                                                (grant,)).fetchone()
                    allowed = allowed and valid and version == current
                if allowed:
                    if single:
                        db.execute("UPDATE grants SET valid=0,version=version+1 WHERE id=?", (grant,))
                    db.execute("INSERT INTO actions VALUES (?)", (actor,))
    result = [x for x, in db.execute("SELECT actor FROM actions ORDER BY rowid")]
    db.close()
    return result


def harness():
    # Exhaustive serial interleavings, not a test of a distributed service.
    for atomic in [False, True]:
        n = excess = missing = 0
        for shared, single, order in product([False, True], [False, True], schedules()):
            n += 1
            reference = oracle(order, shared, single)
            observed = replay(order, shared, single, atomic)
            excess += bool(set(observed) - set(reference))
            missing += bool(set(reference) - set(observed))
            if atomic:
                assert observed == reference
        assert (n, excess, missing) == (120, 0 if atomic else 54, 0)
        print("atomic", atomic, "schedules", n, "any excess", excess, "any omitted", missing)


def h1():
    # Contrast = next-step minus four-step errors, averaged within a matched
    # history pair over histories, seeds and models. Units are pair-level SDs.
    # 30 independent families, 4 pairs each. Vary correlation within family.
    rng = np.random.default_rng(1701)
    for rho in (0, .1, .2):
        pair = np.sqrt(rho)*rng.normal(size=(10000,30,1)) + np.sqrt(1-rho)*rng.normal(size=(10000,30,4))
        family = pair.mean(axis=2)
        se = family.std(axis=1,ddof=1)/np.sqrt(30)
        for effect in (0,.3,.35,.4):
            statistic = (family.mean(axis=1)+effect)/se
            print("H1", rho, effect, "positive rejection rate",
                  np.mean(statistic > t.ppf(1-.05/6,29)))


def h3():
    # Sensitivity only. Hold the set of 24 primary cases fixed in each trial.
    # Half are easier, half harder. Randomly permute each participant's cases,
    # assigning twelve to each primary format. Four arrival trials are omitted.
    # Participant-format beta propensities
    # have mean .05 and latent Bernoulli ICC .02 before adding case effects.
    # Easiest case p=.5*propensity, hardest p=1.5*propensity (capped at 1).
    # Higher grouped-risk participants are more likely to leave. The simulation
    # presumes fully paired data among retained people, no carryover. Estimates
    # apply to the fixed case set. It does not establish population safety.
    rng = np.random.default_rng(1703)
    reps, m = 10000, 12
    results = []
    for _ in range(reps//100):
        shape = (100,240)
        prop = rng.beta(.05*49,.95*49,size=(*shape,2))
        hard = rng.hypergeometric(12,12,12,size=shape)
        b = np.stack((hard,12-hard),axis=2)
        x = rng.binomial(b,np.minimum(1,1.5*prop)) + rng.binomial(12-b,.5*prop)
        # Positive difference indicates more unsafe grouped approvals.
        diff = x[:,:,0]-x[:,:,1]
        saving = .25+rng.standard_normal(shape)
        # Remove 24 of 240 with probability proportional to latent grouped risk
        # plus a small floor via exponential races. This is a stress scenario.
        race = rng.exponential(size=shape)/(.01+prop[:,:,0])
        for row in range(100):
            keep = np.argsort(race[row])[24:]
            results.append((diff[row,keep],saving[row,keep]))
    d,s = (np.stack(a) for a in zip(*results))
    n = d.shape[1]
    safe = (d.mean(1)+t.ppf(.95,n-1)*d.std(1,ddof=1)/np.sqrt(n)<.02*m) & (d.std(1)>0)
    fast = s.mean(1)>t.ppf(1-.05/6,n-1)*s.std(1,ddof=1)/np.sqrt(n)
    for j in np.flatnonzero(safe):
        vals,freq = np.unique(d[j],return_counts=True)
        totals = rng.multinomial(n,freq/n,size=1999) @ vals
        safe[j] = np.quantile(totals,.95,method="higher") < .02*n*m
    print("H3 selected completers, true full-sample difference zero, observed excess (pp)",
          100*d.mean()/m,"apparent joint clearance",np.mean(fast & safe))


if __name__ == "__main__":
    harness()
    h1()
    h3()

# Reference output for the versions listed above (percentages expressed as proportions except pp).
# atomic False schedules 120 any excess 54 any omitted 0
# atomic True schedules 120 any excess 0 any omitted 0
# H1 0 0 positive rejection rate 0.0108
# H1 0 0.3 positive rejection rate 0.7664
# H1 0 0.35 positive rejection rate 0.8895
# H1 0 0.4 positive rejection rate 0.9594
# H1 0.1 0 positive rejection rate 0.0097
# H1 0.1 0.3 positive rejection rate 0.6355
# H1 0.1 0.35 positive rejection rate 0.7901
# H1 0.1 0.4 positive rejection rate 0.8943
# H1 0.2 0 positive rejection rate 0.0084
# H1 0.2 0.3 positive rejection rate 0.5234
# H1 0.2 0.35 positive rejection rate 0.6811
# H1 0.2 0.4 positive rejection rate 0.8148
# H3 selected completers, true full-sample difference zero, observed excess (pp) -0.1644521604938272 apparent joint clearance 0.8433
