"""H2 prediction study, revised design. NumPy only. All observations are simulated."""
import numpy as np

N_SIM = 10000
N_RANDOMIZATIONS = 1999
N_PARTICIPANTS = 216
N_ITEMS = 24
N_BLOCKS = N_PARTICIPANTS // 3
ALPHA = 0.05 / 3
BATCH = 100
assert N_PARTICIPANTS % 3 == N_ITEMS % 3 == 0

def simulate(gain, seed):
    rng = np.random.default_rng(seed)
    ix = np.arange(N_PARTICIPANTS)[:,None]
    jx = np.arange(N_ITEMS)[None,:]
    # In each block of three people, each of the 24 cases occurs under each
    # display once. 0 denotes history only, +1 and -1 the two replay displays.
    # Each block independently swaps the identities of the replay displays.
    base = np.array([0, 1, -1])[(ix+jx) % 3]
    def signs(shape):
        return rng.integers(0, 2, size=shape, dtype=np.int16)*2-1
    results = []
    for offset in range(0,N_SIM,BATCH):
        n = min(BATCH,N_SIM-offset)
        persons = (n,N_PARTICIPANTS,1)
        cases = (n,1,N_ITEMS)
        display = base[None,:,:] * signs((n,N_BLOCKS,1)).repeat(3,axis=1)
        # The reference probability varies by person and case. Under each
        # alternative we also vary the treatment effect by person and case.
        p = .65 + .08*signs(persons) + .06*signs(cases)
        if gain:
            effect = gain + .04*signs(persons) + .04*signs(cases)
            p += (display==1)*effect
        assert p.min() >= 0 and p.max() <= 1
        correct = (rng.random(size=p.shape) < p)
        score = (correct * display).reshape(n,N_BLOCKS,-1).sum(axis=2,dtype=np.int16)
        observed = abs(score.sum(axis=1))
        # Monte Carlo version of the two-sided randomization test.
        permutations = signs((n,N_RANDOMIZATIONS,N_BLOCKS))
        random_sums = np.einsum('bsk,bk->bs',permutations,score)
        pvalue = (1+(np.abs(random_sums)>=observed[:,None]).sum(axis=1))/(N_RANDOMIZATIONS+1)
        results.extend((pvalue <= ALPHA).tolist())
    return sum(results)/N_SIM

if __name__ == '__main__':
    print('H2 sample size projection. NumPy',np.__version__)
    print('Complete participants:',N_PARTICIPANTS,'Cases:',N_ITEMS,'Simulations per setting:',N_SIM)
    for serial,gain in enumerate([0, .06, .10, .05]):
        rate=simulate(gain,241215+serial)
        print('Mean absolute gain %.2f, detection rate %.4f, Monte Carlo SE %.4f' %
              (gain,rate,(rate*(1-rate)/N_SIM)**.5))
