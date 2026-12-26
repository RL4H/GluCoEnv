"""Independent reconstruction. Run from any directory, no external archive needed."""
import math, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
folder = Path(__file__).resolve().parent
data = folder/'data'
out = folder/'checks'
out.mkdir(exist_ok=True)
def read(n): return pd.read_csv(data/(n+'.csv'),float_precision='round_trip',low_memory=False)
def check(x,y): np.testing.assert_allclose(x,y,atol=2e-7,rtol=2e-8)
def summarize(x):
    mu=x.mean()
    s=x.std(ddof=1)
    r=t.ppf(.975,len(x)-1)*s/math.sqrt(len(x))
    return [mu,s,mu-r,mu+r]
keys=['phase','cohort','method','seed']
controls=['ppo-feedforward','sac','td3']
eff=['tir_pct','reward']
risk=['tbr70_pct','tbr54_pct','tar180_pct','low40_per_100_days','resets_per_100_days']
metrics=eff+risk+['tar250_pct','low54_per_100_days']
short=read('I-seeds')
I=read('I-summary')
ii=read('II-seeds')
iii=read('III-seeds')
def delta(d,h,c,m,p):
    g=d[(d.phase==h)&(d.cohort==c)].set_index(['method','seed'])[metrics]
    return (g.loc[m]-g.loc[p]).sort_index()
def verify():
    sources=json.loads((data/'source-hashes.json').read_text())
    assert next(v for k,v in sources.items() if k.endswith('selection-lock.json')).startswith('2fe122329cae')
    akeys=['study','cohort','algorithm','phase','split','checkpoint_rule']
    complete=pd.concat([short,read('I-followup')],ignore_index=True)
    agg=complete.groupby(akeys)
    assert len(agg)==len(I)==119
    for r in I.itertuples():
        group=agg.get_group(tuple(getattr(r,k) for k in akeys))
        assert len(group)==r.n_seeds
        for f in metrics:
            check([group[f].mean(),group[f].std()],[getattr(r,f+'_mean'),getattr(r,f+'_sd')])
    print('I |',len(complete),'seed records,',len(agg),'summaries including both checkpoint rules')
    for name,d,n,nset in [('II',ii,302,108),('III',iii,242,32)]:
        cfg=json.loads((data/(name+'-settings.json')).read_text())
        assert len(cfg)==nset
        assert {(r['cohort'],r['method']) for r in cfg}==set(d[['cohort','method']].itertuples(index=False,name=None))
        assert d.phase.isin(['dev','confirm']).sum()==n and not d.duplicated(keys).any()
        assert d.groupby(['phase','cohort']).bank_sha256.nunique().max()==1
        assert d[d.phase!='dev'].groupby(keys[1:]).checkpoint_sha256.nunique().max()==1
        assert (d.tir_minutes+d.tbr70_minutes+d.tar180_minutes==d.scored_minutes).all()
        for col in ['tir','tbr70','tbr54','tar180','tar250']:
            check(d[col+'_pct'],100*d[col+'_minutes']/d.scored_minutes)
        for col in ['low40','resets','low54']:
            check(d[col+'_per_100_days'],144000*d[col+'_count']/d.scored_minutes)
        ref=read(name+'-summary')
        for r in ref.itertuples():
            ph={'screen':'dev','extension':'dev','dev3':'dev','dev5':'dev','tracking':'confirm'}.get(r.scope,r.scope)
            u=d[(d.phase==ph)&(d.cohort==r.cohort)&(d.method==r.method)].sort_values('seed').head(r.n)
            assert len(u)==r.n
            for f in metrics:
                check([u[f].mean(),u[f].std()],[getattr(r,f+('_mean' if name=='II' else '')),getattr(r,f+'_sd')])
        contrasts=read(name+'-contrasts')
        count=0
        for (h,c,m,p),sub in contrasts.groupby(['scope','cohort','method','reference']):
            x=delta(d,h,c,m,p)
            r=sub.iloc[0]
            assert len(x)==r.n
            for f in metrics:
                cols=['mean','sd','lower95','upper95']
                z=(sub[sub.metric==f].iloc[0][cols] if name=='II' else r[[f+'_'+k for k in cols]])
                check(summarize(x[f]),z.to_numpy(float))
            if name=='III':
                assert ((x.tir_pct>0)&(x.reward>0)).sum()==r.joint_wins
            count+=1
        for h in ['test','stress']:
            q=d[d.phase==h]
            assert q.burnin_minutes.eq(1440).all() and q.score_minutes.eq(2880 if h=='test' else 10080).all()
            assert q.groupby(['cohort','method']).seed.nunique().eq(5 if name=='II' else 10).all()
            for cohort,g in d[d.phase==h].groupby('cohort'):
                best=g[g.method.isin(controls)].groupby('method')[eff].mean().idxmax()
                assert (best=='ppo-feedforward').all(), (h,cohort,best)
        print(name,'|',n,'fits,',len(ref),'summary rows,',count,'direct comparisons for',len(metrics),'metrics')
    draws=read('III-draws')
    g=draws.groupby(keys)
    assert len(draws)==27280 and len(g)==462
    assert g.patient.nunique().eq(10).all() and draws.groupby(keys+['patient']).size().groupby(level=[0,1,2,3]).nunique().eq(1).all()
    assert (draws.tir+draws.tbr70+draws.tar180==draws.minutes).all()
    q=iii.set_index(keys).sort_index()
    for h,n,replicas in [('dev',2,2),('confirm',2,2),('test',3,4),('stress',1,4)]:
        rows=draws[draws.phase==h]
        assert rows.groupby(keys+['patient']).scenario.nunique().eq(n).all()
        assert rows.groupby(keys+['patient','scenario']).replica.nunique().eq(replicas).all()
    means=draws.groupby(keys+['patient']).reward.mean().groupby(level=[0,1,2,3]).mean()
    check(q.reward,means.reindex(q.index))
    for f in ['tir','tar180','tar250','tbr70','tbr54','low40','low54','high600','resets']:
        check(q[f+('_count' if f in ['low40','low54','high600','resets'] else '_minutes')],g[f].sum().reindex(q.index))
    curves=read('III-series')
    assert len(curves)==1672 and curves.groupby(keys).size().loc[['dev','confirm']].eq(6).all()
    last=curves.sort_values('interactions').groupby(keys).tail(1).set_index(keys)
    check(last.reindex(q.index)[metrics],q[metrics])
    print('III |',len(draws),'draws,',len(curves),'score records, all final endpoints verified')
def effects():
    estimates=[]
    for tag,dd in [('II',ii),('III',iii)]:
        for (h,c),g in dd[dd.phase.isin(['test','stress'])].groupby(['phase','cohort']):
            refs=['ppo-feedforward']+(['ppo-c-15'] if c=='adult' else ['ppo-refine-01'])
            for p in refs:
                for m in sorted(set(g.method)-{p}):
                    x=delta(dd,h,c,m,p)
                    yes=(x[eff]>0).all(axis=1)
                    failed=[k for k in risk if x[k].mean()>(1 if k=='tar180_pct' else 0)+1e-12]
                    r=dict(study=tag,phase=h,cohort=c,method=m,reference=p,n=len(x),joint=int(yes.sum()),
                           fail=','.join(failed),passed=not failed and yes.all())
                    for k in metrics:
                        for field,u in zip(['mean','sd','lo','hi'],summarize(x[k])):r[k+'_'+field]=u
                        omit=(x[k].sum()-x[k])/(len(x)-1)
                        r[k+'_omit_min']=omit.min()
                        r[k+'_omit_max']=omit.max()
                    estimates.append(r)
    frame=pd.DataFrame(estimates)
    frame.to_csv(out/'effects.csv',index=False)
    assert not frame[frame.reference=='ppo-feedforward'].passed.any()
    return frame
if __name__=='__main__':
    verify()
    effects()
    print('Passed all checks.')
