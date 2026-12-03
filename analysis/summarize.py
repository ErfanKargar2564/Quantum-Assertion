from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from scipy.stats import rankdata

out = Path('analysis')
d = pd.concat([pd.read_csv(f) for f in sorted(Path('results').glob('*.csv'))],ignore_index=True)
bad = d.query("fault != 'clean'").copy()
clean = d.query("fault == 'clean'")
groups = ['noise','method']
summary = bad.groupby(groups).agg(detected=('valid_hit','sum'),trials=('alarm','size'),
    detection=('valid_hit','mean'),median_distance=('distance','median'),
    bracket_coverage=('bracket_contains','mean'),extra_H=('extra_H','mean'),
    prefix_work=('prefix_gate_applications','mean'),shots=('shots','mean'))
summary['FPR'] = clean.groupby(groups).alarm.mean()
summary.to_csv(out/'summary.csv')
bad.groupby(['noise','method','fault']).valid_hit.mean().to_csv(out/'fault_types.csv')
bad.groupby(['noise','method','family']).valid_hit.mean().to_csv(out/'families.csv')
rng=np.random.default_rng(905)
pairs=[]
for noise,sub in bad.groupby('noise'):
    tab=sub.groupby(['circuit','method']).valid_hit.mean().unstack()
    a,b=tab.proposed.to_numpy(),tab.final_Z.to_numpy()
    diff=a-b
    low,high=np.quantile(rng.choice(diff,(10000,len(diff))).mean(axis=1),[.025,.975])
    ranks=rankdata(np.r_[a,b])[:len(a)]
    effect=(ranks.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
    pairs.append(dict(noise=noise,delta=diff.mean(),low=low,high=high,
        p=wilcoxon(diff,method='auto').pvalue,A12=effect))
stats=pd.DataFrame(pairs)
order=np.argsort(stats.p.to_numpy())
stats.loc[order,'holm']=np.minimum(1,np.maximum.accumulate(stats.p.to_numpy()[order]*np.arange(len(order),0,-1)))
stats.to_csv(out/'paired.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
for ax,col,title in zip(axes,['detection','FPR'],['Fault detection','False alarms on clean circuits']):
    for k,style in [('final_Z','o--'),('uniform_XZ','s:'),('proposed','^-')]:
        s=summary.xs(k,level='method')[col]
        ax.plot(100*s.index,100*s,style,label=k)
    ax.set(xlabel='Readout bit-flip probability (%)',ylabel='Runs (%)',title=title,xticks=[0,2,5])
    ax.grid(alpha=.25)
axes[0].legend(fontsize=8)
fig.savefig(out/'noise.png',dpi=175)
