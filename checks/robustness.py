"""Independent confirmation using individual participant data generated in memory.
Requires NumPy and precision.py. All outcomes are simulated.
"""
import numpy as np
from precision import t95
from statistics import NormalDist

def confidence_check(rho,delta,seed,n=216,m=12,reps=10000,boot=1999):
    rng=np.random.default_rng(seed)
    # Each subject has a separate risk in each format. All within-subject data stay together.
    def draw(p):
        k=1/rho-1
        return rng.binomial(m,rng.beta(p*k,(1-p)*k,size=(reps,n)))
    d=draw(.05+delta)-draw(.05)
    u=(d.mean(1)+t95(n)*d.std(1,ddof=1)/np.sqrt(n))/m
    passed=(u<.02)&(d.std(1)>0)
    agree=0
    for j,row in enumerate(d):
        if not passed[j]:
            continue
        # A multinomial draw over observed participant differences is identical in law
        # to resampling the n participants with replacement and then taking their mean.
        x,counts=np.unique(row,return_counts=True)
        draws=rng.multinomial(n,counts/n,size=boot)@x
        q=np.quantile(draws,.95,method='higher')/(n*m)
        agree+=int(q<.02)
    print(f"rho={rho:.2f} delta={delta:.2f} paired={passed.mean():.4f} both={agree/reps:.4f}")

def time_check(n=216,trials=100000):
    # Distribution of a paired t statistic if standardized participant mean time savings are normal.
    # Two-sided first Holm step, alpha=.05/3, requiring faster grouped review.
    df=n-1
    z=NormalDist().inv_cdf(1-.05/6)
    critical=z+(z**3+z)/(4*df)+(5*z**5+16*z**3+3*z)/(96*df**2)
    rng=np.random.default_rng(162016)
    for effect in (0,.2,.25,.3):
        t=(rng.standard_normal(trials)+effect*np.sqrt(n))/np.sqrt(rng.chisquare(df,trials)/df)
        print(f"paired time saving d={effect:.2f} detected={np.mean(t>critical):.4f}")

if __name__=="__main__":
    time_check()
    for k,(r,d) in enumerate([(.02,0),(.05,0),(.02,.02)]):
        confidence_check(r,d,163000+k)
