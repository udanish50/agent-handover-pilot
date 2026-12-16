"""Reproducible H3 planning calculations. Synthetic data only. Requires Python 3.10+ and NumPy.
Run python precision.py > precision.csv. Unit = one adult with m reviews per primary format.
The simulated endpoint is clearance of the upper safety bound, not a joint time and safety claim.
"""
import math, csv, sys
from functools import lru_cache
import numpy as np

MARGIN = .02  # Probability scale. Review time is a distinct endpoint.
BASE = 20261216
SIZES = (72,96,120,144,156,168,180,192,204,216,228,240,252,264,288,312,336,360,384,408,432)
TRIALS = (4,8,12,16,20,24)
# Independent participant-by-format risks: no beneficial covariance between formats.
def counts(m,p,rho):
    if rho==0:
        return np.array([math.comb(m,j)*p**j*(1-p)**(m-j) for j in range(m+1)])
    a=p*(1/rho-1); b=(1-p)*(1/rho-1)
    f=math.lgamma
    def lb(x,y): return f(x)+f(y)-f(x+y)
    q=np.array([math.comb(m,j)*math.exp(lb(a+j,b+m-j)-lb(a,b)) for j in range(m+1)])
    return q/q.sum()

@lru_cache(None)
def t95(n):
    # Integrate Student's t density, df=n-1. No SciPy required.
    d=n-1
    c=math.exp(math.lgamma((d+1)/2)-math.lgamma(d/2))/math.sqrt(d*math.pi)
    lo,hi=0.,4.
    for _ in range(42):
        z=(lo+hi)/2
        x=np.linspace(0,z,1025)
        y=c*(1+x*x/d)**(-(d+1)/2)
        area=z*(y[0]+y[-1]+4*y[1::2].sum()+2*y[2:-1:2].sum())/(3*1024)
        if area<.45: lo=z
        else: hi=z
    return z

def simulate(n,m,p,rho,delta,rep,seed):
    rng=np.random.default_rng(seed)
    # Difference of two independent beta-binomial counts for each participant.
    q=np.convolve(counts(m,p+delta,rho), counts(m,p,rho)[::-1])
    d=np.arange(-m,m+1)/m
    freq=rng.multinomial(n,q/q.sum(),size=rep)
    mean=(freq*d).sum(1)/n
    ss=(freq*d**2).sum(1)-n*mean**2
    u=mean+t95(n)*np.sqrt(np.maximum(ss,0)/(n*(n-1)))
    ok=(u<MARGIN)&(ss>1e-12)
    prob=ok.mean()
    return round(100*prob,3),round(100*u.mean(),4),round(100*math.sqrt(prob*(1-prob)/rep),4)

def main():
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['run','n','reviews_per_primary_format','risk_individual','within_format_icc','risk_difference','replicates','seed','pass_pct','mean_upper_pp','mcse_pp'])
    for n in SIZES:
        for m in TRIALS:
            for k,rho in enumerate((0,.02,.05)):
                seed=BASE+1000*n+m*10+k
                writer.writerow(['grid',n,m,.05,rho,0,10000,seed,*simulate(n,m,.05,rho,0,10000,seed)])

    # Independent seeds for the selected plan, alternatives and adverse scenarios.
    validate=[(72,4,.05,0,0),(72,4,.05,.02,0),(204,12,.05,.02,0),
              (168,16,.05,.02,0),(312,8,.05,.02,0),(144,20,.05,.02,0)]
    validate.extend((216,12,p,rho,delta) for p,rho,delta in [
        (.05,0,0),(.05,.02,0),(.05,.05,0),(.05,.10,0),(.10,.02,0),
        (.02,.02,0),(.05,.02,.005),(.05,.02,.01),(.05,.02,.02),
        (.05,.05,.02),(.10,.02,.02),(.05,.02,.03)])
    for i,(n,m,p,rho,delta) in enumerate(validate):
        seed=BASE+900000+i
        writer.writerow(['validation',n,m,p,rho,delta,100000,seed,*simulate(n,m,p,rho,delta,100000,seed)])
if __name__=='__main__': main()
