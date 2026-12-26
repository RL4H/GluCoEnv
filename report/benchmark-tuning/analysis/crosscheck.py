"""Cross-check additional claims against original exported jobs and raw study tables."""
import json
import numpy as np
import pandas as pd
from scipy.stats import qmc
from verify import data, out, read, check, iii, ii, controls, keys, eff, risk, delta, summarize
def js(name):
    return json.loads((data/(name+'.json')).read_text())
def rates():
    for tag,n,sec,interactions in [('II',404,50379.32,2473984000),('III',462,30533.02,1982464000)]:
        t=read(tag+'-time')
        q=js(tag+'-selection')
        epoch=pd.Timestamp(q.get('utc',q.get('created_utc')))
        assert pd.to_datetime(t.loc[t.phase!='dev','first'],utc=True,format='mixed').min()>epoch
        assert pd.to_datetime(t.loc[t.phase=='dev','last'],utc=True,format='mixed').max() < epoch
        assert t.attempts.sum()==n and t.interactions.sum()==interactions
        for c,w in t[t.phase=='confirm'].groupby('cohort'):
            assert set(w.method)==set(q['cohorts'][c]['recipes'])
        assert abs(t.allocated_device_s.sum()-sec)<.01
        print(tag,'lock predates fresh fits, settings agree,',n,'attempts,',interactions,'transitions,',
              round(t.allocated_device_s.sum()/3600,5),'allocated device hours')
    q=read('III-jobs')
    assert set(q[q.phase=='confirm'].revision)=={'974e1824361728ed477b9d8042b02c381935ab33'}
    w=read('II-model-index')
    assert set(w[w.phase=='confirm'].revision)=={'8ac6cb9b2fde5c0f828113bd3fe13b5c2fc0cdf6'}
def recipes():
    dims=['lr','clip','epochs','entropy_coef','gamma','gae_lambda']
    def row(n):
        return [n[key] for key in dims]
    for tag,key in [('II','agent_config'),('III','agent')]:
        cfg={(r['cohort'],r['method']):r[key] for r in js(tag+'-settings')}
        check(row(cfg['adult','ppo-c-15']),[.0002372824171268572,.1,10,.001,.995,.95])
        check(row(cfg['adolescent','ppo-refine-01']),[.0002211466152677713,.2,10,.001,.995,.9])
        for c,base in [('adult','ppo-c-15'),('adolescent','ppo-feedforward')]:
            check(row(cfg[c,'ppo-feedforward']),[.0003,.2,5,.001,.99,.95])
            if tag=='II':
                assert sum(k==c and m.startswith('ppo-') for k,m in cfg)==45
                for j,z in enumerate(qmc.Sobol(6,scramble=True,seed=63019).random_base2(4)[:12],1):
                    levels=[[.1,.2,.3],[3,5,10],[0.,.0001,.001,.01],[.98,.99,.995,.999],[.90,.95,.97,.99]]
                    check(row(cfg[c,'ppo-sobol-%02d'%j]),[.00009*10**z[0]]+[v[int(a*len(v))] for a,v in zip(z[1:],levels)])
            else:
                for j,z in enumerate(qmc.Sobol(6,scramble=True,seed=12700019).random_base2(6)[:7],1):
                    x=cfg[c,'sobol-%02d-ppo'%j]
                    check(row(x),[cfg[c,base]['lr']*2**(2*z[0]-1),.1+.2*z[1],[3,5,10][int(3*z[2])],.01*z[3],
                         .98+.019*z[4],.9+.09*z[5]])
    print('Sobol designs, inherited hyperparameters and search levels verified')
def factorial():
    fac=read('III-factorial')
    base=iii[iii.phase=='dev'].set_index(['cohort','method','seed']).sort_index()
    for r in fac.itertuples():
        vals=sum(term['weight'] * base.loc[(r.cohort,term['name']),eff+risk].sort_index().head(r.n)
                 for term in json.loads(r.terms))
        assert len(vals)==r.n and np.isfinite(vals.values).all()
        for f in eff+risk:
            check(summarize(vals[f]),[getattr(r,f+'_'+k) for k in ['mean','sd','lower95','upper95']])
        assert int((vals[eff]>0).all(axis=1).sum())==r.joint_positive
    print(len(fac),'factorial and matched contrasts reconstructed on the designated seed subsets')

def artifacts():
    p=out.parent.parent/'settings'
    p.mkdir(exist_ok=True)
    by_key=lambda tag:{(r['cohort'],r['method']):r for r in js(tag+'-settings')}
    a=by_key('II')
    b=by_key('III')
    for c,key,stem in [('adult','ppo-c-15','adult-tuned-ppo'),('adolescent','ppo-refine-01','adolescent-search-ppo'),
                       ('adult','ppo-feedforward','adult-baseline-ppo'),('adolescent','ppo-feedforward','adolescent-baseline-ppo')]:
        v=a[c,key]
        u=b[c,key]
        assert v['agent_config']==u['agent']
        assert v['optimizer_groups']==u['optimizer']
        for k in ['lr','clip','epochs','gamma','gae_lambda','entropy_coef','n_envs','total_transitions',
                  'horizon','hidden','max_grad_norm','minibatch_size','max_insulin','solver','substeps','target_kl']:
            assert v['training_config'][k]==u['training'][k]
        blob=dict(name=stem,cohort=c,agent=u['agent'],optimizer=u['optimizer'],
                  training=u['training'],training_seeds=[int(x) for x in sorted(iii.loc[
                    (iii.cohort==c)&(iii.phase=='confirm')&(iii.method==key),'seed'].unique())],
                  checkpoint='final',evaluation='Deterministic latent mean. See Appendix A for draws and windows.')
        (p/(stem+'.json')).write_text(json.dumps(blob,indent=2,sort_keys=True)+'\n')
    for c,m in [('adult','spo-parent'),('adolescent','spo-refine'),('adolescent','spo-parent')]:
        assert b[c,m]['resolved_method']=={'epsilon':.3,'kind':'spo'}
    cur=read('III-jobs')
    cur=cur[cur.phase=='confirm'][keys+['revision','actor_sha256','checkpoint_sha256']].copy()
    merged=cur.merge(iii.loc[iii.phase=='confirm',keys+['checkpoint_sha256']],on=keys,validate='one_to_one')
    assert len(merged)==110 and (merged.checkpoint_sha256_x==merged.checkpoint_sha256_y).all()
    cur.to_csv(out/'fresh-models.csv',index=False)
    print('PPO settings agree across studies. Checked 110 replication checkpoints and the three SPO configurations.')
def breakdown():
    d=read('III-draws').query("phase=='test'")
    for c,m,p,n_person,n_total in [('adult','ppo-feedforward','adult#009',8,13),
              ('adult','ppo-c-15','adult#009',9,9),('adolescent','spo-refine','adolescent#003',14,18)]:
        rows=d[(d.cohort==c)&(d.method==m)]
        assert rows.low40.sum()==n_total and rows[rows.patient==p].low40.sum()==n_person
    print('Subject-level replication event counts verified.')
if __name__=='__main__':
    rates()
    recipes()
    factorial()
    artifacts()
    breakdown()
