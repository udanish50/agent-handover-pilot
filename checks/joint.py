"""Joint H3 planning under explicit sensitivity assumptions, no human data.
Run with Python 3.12 and NumPy 2.3.5: python joint.py > joint.csv
"""
from statistics import NormalDist
import numpy as np

def critical(n, alpha):
    z = NormalDist().inv_cdf(1-alpha)
    df = n-1
    return z+(z**3+z)/(4*df)+(5*z**5+16*z**3+3*z)/(96*df**2)

def plan(rho=.02, p=.05, delta=0., margin=.02, n=216, seed=163000):
    reps, m, boot = 10000, 12, 1999
    # Match robustness.py's original risks and bootstrap streams exactly.
    rng = np.random.default_rng(seed)
    def counts(rate):
        k = 1/rho-1
        return rng.binomial(m,rng.beta(rate*k,(1-rate)*k,size=(reps,n)))
    d = counts(p+delta)-counts(p)
    upper = (d.mean(1)+critical(n,.05)*d.std(1,ddof=1)/np.sqrt(n))/m
    safe = (upper < margin) & (d.std(1)>0)
    for j in np.flatnonzero(safe):
        # Multinomial resampling of participant-level paired differences.
        x,f = np.unique(d[j], return_counts=True)
        totals = rng.multinomial(n,f/n,size=boot) @ x
        safe[j] = np.quantile(totals,.95,method='higher')/(n*m) < margin
    # Standardized individual-minus-group mean capped time, paired by person.
    # Couple faster review to higher (+) or lower (-) excess unsafe fraction.
    variance = m*(1+(m-1)*rho)*((p+delta)*(1-p-delta)+p*(1-p))
    excess = (d-m*delta)/np.sqrt(variance)
    noise = np.random.default_rng(seed+500000).standard_normal(d.shape)
    for corr,effect in [(0,.25),(-.3,.25),(.3,.25),(0,.20),(0,0.)]:
        saving = effect+corr*excess+np.sqrt(1-corr**2)*noise
        t = saving.mean(1)*np.sqrt(n)/saving.std(1,ddof=1)
        fast = t > critical(n,.05/6) # faster, two-sided .05/3
        jointly = (fast & safe).mean()
        assert max(0,fast.mean()+safe.mean()-1)-1e-12 <= jointly <= min(fast.mean(),safe.mean())
        pct = [100*fast.mean(),100*safe.mean(),100*jointly,100*np.sqrt(jointly*(1-jointly)/reps)]
        print(n,p,delta,rho,margin,effect,corr,seed,reps,*[f"{q:.3f}" for q in pct],sep=',')
    return int(safe.sum())

if __name__ == '__main__':
    print("n,base_risk,excess_risk,within_corr,margin,time_effect,time_risk_corr,seed,reps,fast_pct,safe_pct,joint_pct,joint_mcse_pp")
    for index,params in enumerate([{},dict(rho=.05),dict(delta=.02),dict(p=.10),
                                   dict(delta=.005),dict(margin=.01),dict(n=192),
                                   dict(rho=.10),dict(p=.02)]):
        count = plan(seed=163000+index,**params)
        if index < 3:
            assert count == [9043,8313,445][index], count
