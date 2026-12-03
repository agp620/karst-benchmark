"""Four inherited sampling controls for an edge crossing the same horizon twice."""
import numpy as np
import pandas as pd
from routing.intersections import segments


def sampling():
    # Two crossings of the same horizon inside an edge whose endpoints have the same label.
    class Fold:
        analytic=True
        thresholds=np.array([2.5,-2.5])
        def __call__(self,x):
            return (x[:,0]-49.37)**2/40-5.,np.ones(len(x))
    field=Fold()
    a=np.array([[0.,0,0]]); b=np.array([[100.,0,0]])
    truth=2*(np.sqrt(300.)-10.)
    rows=[]
    for spacing in [10,5,2,1]:
        n=int(100/spacing)
        _,_,w,u,labels,_=segments(field,a,b,n)
        midpoint=field(a+(b-a)*((np.arange(n)+.5)/n)[:,None])[0]
        fixed=spacing*(np.abs(midpoint)<2.5).sum()
        assert labels[0,0]==labels[0,-1]
        rows.append(dict(spacing_m=spacing,oracle_m=truth,fixed_m=fixed,intersection_m=100*w[u==2].sum()))
    assert abs(rows[-1]["intersection_m"]-truth)<.03
    return pd.DataFrame(rows)
