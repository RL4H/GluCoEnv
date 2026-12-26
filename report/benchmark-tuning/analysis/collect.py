"""Export tables from the completed local studies. No environment or policy execution."""
from pathlib import Path
import os, hashlib, json
import pandas as pd
base = Path(__file__).resolve().parent
data = base / 'data'
data.mkdir(exist_ok=True)
root = Path(os.environ["GLUCO_ARCHIVE"])
i, ii, iii = [root/('glucose-rl-'+r)/'reports/final-01' for r in
              ('campaign-20261217','tuning-20261218','methods-20261219')]
sources = {}
def src(p):
    sources[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def export(df, name):
    for col in df.select_dtypes('object'):
        if df[col].astype(str).str.contains('/data/|/home/', regex=True).any():
            df = df.drop(columns=col)
    df.to_csv(data/name,index=False)
def get(p):
    return pd.read_csv(src(p),float_precision="round_trip",low_memory=False)
def dump(x,name):
    s=json.dumps(x,indent=2,sort_keys=True)+'\n'
    assert '/data/' not in s and '/home/' not in s
    (data/name).write_text(s)
export(get(i/'endpoint-summary.csv'),'I-summary.csv')
a=[]
for kind, path in [
 ('short','/reports/crossq-donor-01'), ('long','-depth/reports/confirmation-01'),
 ('checkpoint','-checkpoint-replication/checkpoint-report'),
 ('hard-stress','-depth-stress/stress-report')]:
    df=get(root/('glucose-rl-campaign-20261217'+path)/'endpoints-by-seed.csv')
    df['study']=kind
    df['checkpoint_rule']=df['rule'] if 'rule' in df else 'final'
    a.append(df)
export(pd.concat(a,ignore_index=True),'I-seeds.csv')
followup=[]
for study in ['attenuation','cost-rerank','online-cost']:
    anchor=root/('glucose-rl-campaign-20261217-'+study)
    online=study=='online-cost'
    pattern='screen/*/*/seed-*/attempt-0001/train/evaluations/eval-000006/metrics.json' if online else '*/*/*/seed-*/metrics.json'
    for p in sorted(anchor.glob(pattern)):
        phase,c,m,seed=p.relative_to(anchor).parts[:4]
        if online:phase='development'
        z=json.loads(src(p).read_text())
        v=z['equal_patient_weighted']['interstitial_glucose']
        a=v['time_fractions']
        coverage=z['coverage']
        per=100.0/coverage['total_scored_patient_days']
        groups=[r for r in z['summary']['groups'] if r['glucose_source']=='interstitial_glucose']
        assert groups and v['patients']==10
        followup.append(dict(study=study,cohort=c,phase=phase,split='validation' if phase=='development' else 'test',
            algorithm=m,seed=int(seed.split('-')[-1]),checkpoint_rule='final' if online else 'frozen source',
            bank_sha256=z['bank_sha256'],score_minutes=coverage['scored_minutes_per_replica'],
            burnin_minutes=coverage['total_minutes_per_replica']-coverage['scored_minutes_per_replica'],
            tir_pct=100*a['tir_70_180'],reward=v['mean_scored_undiscounted_return'],
            tbr70_pct=100*a['tbr_below_70'],tbr54_pct=100*a['tbr_below_54'],
            tar180_pct=100*a['tar_above_180'],tar250_pct=100*a['tar_above_250'],
            low40_per_100_days=per*sum(r['excursion_counts']['low40'] for r in groups),
            low54_per_100_days=per*sum(r['excursion_counts']['low54'] for r in groups),
            resets_per_100_days=per*sum(r['scored'] for r in z['terminal_counts'])))
assert len(followup)==59
export(pd.DataFrame(followup),'I-followup.csv')
export(get(ii/'endpoints-by-seed.csv'),'II-seeds.csv')
export(get(ii/'endpoint-summary.csv'),'II-summary.csv')
export(get(ii/'costs.csv'),'II-costs.csv')
export(get(ii/'timing/by-job.csv'),'II-time.csv')
export(get(ii/'reuse/model-index.csv'),'II-model-index.csv')
code=iii.parents[1]/'snapshots/study-03/code'
for rel in ['glucoenv/learning/'+name+'.py' for name in ('ppo','train','evaluation','task')]+[
           'glucoenv/env/env.py','glucoenv/env/reward.py','glucoenv/env/params/sensor_params.csv',
           'research/campaign_20261217/methods.md','research/tuning_20261218/methods.md',
           'research/methods_20261219/search.py','research/methods_20261219/learn.py']:
    src(code/rel)
for name in ['easy','moderate','hard']:
    p=src(code/'glucoenv/settings/scenarios'/(name+'.yaml'))
    (data/p.name).write_bytes(p.read_bytes())
for p in [iii/'registered/11-search.json',iii/'registered/12-promote.json',ii.parents[1]/'efficiency/throughput-summary.md']:
    src(p)
q=get(ii/'paired-intervals.csv')
export(q[q.scope.isin(['test','stress'])],'II-contrasts.csv')
settings = {}
for p in sorted((ii/'reuse/fits/dev').rglob('*.json')):
    r=json.loads(src(p).read_text())
    k=(r['cohort'],r['method'])
    s={key:r[key] for key in ['cohort','method','algorithm','agent_config','training_config','optimizer_groups']}
    s['recipe']=(r['campaign_variant'] or {}).get('recipe')
    s['training_config'].pop('seed',None)
    if k in settings:
        assert s['agent_config']==settings[k]['agent_config'] and s['recipe']==settings[k]['recipe']
    else: settings[k]=s
assert len(settings)==108
dump(list(settings.values()),'II-settings.json')
for p in [i/'research-report.md',ii/'research-report.md',ii/'computational-costs.md',
          ii.parents[1]/'extra-protocol.md',ii.parents[1]/'cspo-protocol.md',
          i.parents[1]/'protocol.json',ii.parents[1]/'protocol.json',
          root/'glucose-rl-campaign-20261217-depth/protocol.json']:
    src(p)
for tag,d in [('I-short',i.parents[1]), ('I-long',root/'glucose-rl-campaign-20261217-depth'),
              ('II',ii.parents[1])]:
    (data/(tag+'-protocol.json')).write_bytes(src(d/'protocol.json').read_bytes())
    if tag=='II':
        lock=json.loads(src(d/'selection-lock.json').read_text())
        dump({k:v for k,v in lock.items() if not ('/data/' in str(v) or '/home/' in str(v))},tag+'-selection.json')

# Restrict the replication analysis to established policies, without filtering on score.
standard={'ppo-feedforward','ppo-refine-01','ppo-c-15','sac','td3','spo-parent','spo-refine',
          'wide-ppo','skip-ppo','c15-clip-1-e5','c15-clip-2-e5','c15-clip-2-e10'}
standard.update('sobol-%02d-ppo'%j for j in range(1,8))
for f,name in [('metrics/endpoints','seeds'),('metrics/draws','draws'),('metrics/series','series'),
               ('timing/by-job','time'),('reuse/jobs','jobs'),('learning/by-fit','learn'),
               ('metrics/rankings','summary'),('metrics/paired-intervals','contrasts')]:
    d=get(iii/(f+'.csv'))
    d=d[d.method.isin(standard)]
    if name=='summary':
        d=d[['scope','cohort','method','n']+ [x+y for x in ['tir_pct','reward','tbr70_pct','tbr54_pct',
          'low40_per_100_days','resets_per_100_days','tar180_pct','tar250_pct','low54_per_100_days'] for y in ('','_sd')]]
    elif name=='contrasts':
        d=d[d.reference.isin(standard)&d.scope.isin(['test','stress'])]
    elif name=='learn':
        d=d[['phase','cohort','method','seed','steps','critic_steps','updates','actor_completion',
              'stop_fraction','actor_grad_norm','critic_grad_norm','explained_variance','signal_analytic_kl','entropy']]
    export(d,'III-'+name+'.csv')
settings3=[r for r in json.loads(src(iii/'reuse/settings.json').read_text()) if r['method'] in standard]
dump(settings3,'III-settings.json')
z=get(iii/'metrics/factorial.csv')
export(z[z.block=='clip and training epochs'],'III-factorial.csv')
lock=json.loads(src(iii/'selection-lock.json').read_text())
digest=sources[str((iii/'selection-lock.json').relative_to(root))]
dump(dict(utc=lock['utc'],source_sha256=digest,
    cohorts={c:{'recipes':sorted(set(v['recipes'])&standard)} for c,v in lock['cohorts'].items()}),'III-selection.json')
dump(sources,'source-hashes.json')
print(len(sources),'source files,',len(list(data.iterdir())),'exported files')
