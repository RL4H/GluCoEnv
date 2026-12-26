"""Regenerate the booktabs fragments from matched seed records."""
from verify import read, folder, short, ii, iii, summarize, delta
path=folder.parent/'tables'
path.mkdir(exist_ok=True)
def save(name,rows):
    n=len(next(r for r in rows if type(r)==list))
    cols='l'*(3 if name in ['timing','safety'] else 2 if name in ['budget','pairs','replicate5','replicate10','subject','scenarios','exposure','development','safety','costs'] else 1)
    cols+='r'*(n-len(cols))
    with (path/(name+'.tex')).open('w') as f:
        print(r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',file=f)
        for row in rows:
            print(row if isinstance(row,str) else ' & '.join(map(str,row))+r' \\',file=f)
        print(r'\bottomrule\end{tabular*}',file=f)
def sub(n,s):return r'\multicolumn{'+str(n)+r'}{@{}l}{\textbf{'+s+r'}}\\'
mid=r'\midrule'
a,y='adult','adolescent'
cohorts=[a,y]
orig='ppo-feedforward'
ctls=[orig,'sac','td3']
par=['ppo-c-15',orig]
nm={orig:'Baseline PPO','sac':'SAC','td3':'TD3','sac-crossq':'CrossQ variant','ppo-c-15':'Tuned PPO',
    'ppo-refine-01':'PPO (search)','spo-refine':'SPO','spo-3':'SPO','crossq-base-100':'CrossQ variant',
    'ppo-predictive-lstm':'Predictive PPO',
    'ppo-delayed-credit':'PPO longer trace','ppo-windowed-lstm':'Window LSTM',
    'iql':'IQL','fql':'FQL','iql-model':'IQL + model','sac-simba':'SimBa variant','sac-tqc':'TQC variant',
    'sac-utd16':'SAC, 1 per 16','sac-width174':'SAC width 174','iql-crossq-data':'IQL, CrossQ data',
    'fql-crossq-data':'FQL, CrossQ data','spo-parent':'SPO'}
def label(m,c):
    if m=='spo-parent':return 'SPO' if c==a else 'SPO (baseline)'
    return nm[m]
def sd(x):return f'{x.mean():.2f} ({x.std():.2f})'
def rounded(v):
    # Remove floating-point summation residue before ties-to-even rounding.
    from decimal import Decimal, ROUND_HALF_EVEN
    return str(Decimal(f'{v:.11f}').quantize(Decimal('0.01'),rounding=ROUND_HALF_EVEN))
def mean(x):return rounded(x.mean())
def s(v):return '$%+.2f$'%v
def wins(x):return '%d/%d'%(((x.tir_pct>0)&(x.reward>0)).sum(),len(x))
def ci(x):
    mu,_,lo,hi=summarize(x)
    return s(mu)+' [$%.2f, %.2f$]'%(lo,hi)
def leader(value,maximum):
    s=f'{value:.2f}'
    return r'\textcolor{SymTeal}{\textbf{'+s+'}}' if abs(value-maximum)<1e-10 else s

order={a:[orig,par[0],'spo-parent'],y:[orig,'ppo-refine-01','spo-refine']}
def one():
    t=[r'&&\multicolumn{3}{c}{819,200 decisions}&\multicolumn{3}{c}{8,192,000 decisions}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
       ['Cohort','Method']+['TIR (SD)','Reward','Low']*2,mid]
    for j,c in enumerate(cohorts):
        if j:t.append(mid)
        for k,m in enumerate(ctls+['sac-crossq']+(['ppo-predictive-lstm'] if j else [])):
            row=[['Adults','Adolescents'][j] if k==0 else '',label(m,c)]
            for b in ['short','long']:
                x=short[(short.study==b)&(short.split=='test')&(short.algorithm==m)&(short.cohort==c)]
                row.extend([sd(x.tir_pct),mean(x.reward),mean(x.tbr70_pct)] if len(x) else ['--']*3)
            t.append(row)
    save('budget',t)
    for b in ['short','long']:
        t=[r'&\multicolumn{5}{c}{Adults}&\multicolumn{5}{c}{Adolescents}\\\cmidrule(lr){2-6}\cmidrule(lr){7-11}',
           ['Method']+['TIR','Return','Low','High','Sec.']*2,mid]
        methods=ctls+['sac-crossq','sac-simba','ppo-windowed-lstm','ppo-predictive-lstm']+(
             ['iql','iql-model','fql','iql-crossq-data','fql-crossq-data'] if b=='short' else
             ['ppo-delayed-credit','sac-tqc','sac-width174','sac-utd16'])
        for j,m in enumerate(methods):
            if j in (3,7):t.append(mid)
            row=[nm[m]]
            for c in cohorts:
                g=short[(short.study==b)&(short.phase=='development')&(short.algorithm==m)&(short.cohort==c)]
                row.extend([f'{g[k].mean():.1f}' for k in ['tir_pct','reward','tbr70_pct','tar180_pct']]+
                           [f'{g.fully_charged_wall_s.mean():.0f}'] if len(g) else ['--']*5)
            t.append(row)
        save(b,t)
def full():
    t=[['Setting','TIR (SD)','Return (SD)','Low','V. low','High','V. high','E40','Reset'],mid]
    def row(x,m,c):
        assert len(x) in (5,10)
        return [label(m,c),sd(x.tir_pct),sd(x.reward)]+[mean(x[k]) for k in
                ['tbr70_pct','tbr54_pct','tar180_pct','tar250_pct','low40_per_100_days','resets_per_100_days']]
    for b,rule,c,title in [('checkpoint','final',a,'Adult replication, final'),
          ('checkpoint','best-validation',a,'Adult replication, best validation TIR'),
          ('hard-stress','final',a,'Adult long-budget stress'),('hard-stress','final',y,'Adolescent long-budget stress')]:
        t.append(sub(9,title))
        for m in ctls+['sac-crossq' if c==a else 'ppo-predictive-lstm']:
            g=short[(short.study==b)&(short.cohort==c)&(short.algorithm==m)&(short.checkpoint_rule==rule)]
            t.append(row(g,m,c))
        t.append(mid)
    save('replicate',t[:-1])
    for study,d in [('II',ii),('III',iii)]:
        for h in ['test','stress']:
            t=t[:2]
            for i,c in enumerate(cohorts):
                if i:t.append(mid)
                t.append(sub(9,['Adults','Adolescents'][i]))
                g=d[(d.phase==h)&(d.cohort==c)]
                for m in g.groupby('method').tir_pct.mean().sort_values(ascending=False).index:
                    t.append(row(g[g.method==m],m,c))
            save(study+'-'+h,t)
def timing():
    t=[['Study','Cohort','Method','Fits','Elapsed min (SD)','Share, s','Actor steps'],mid]
    for tag in ['II','III']:
        q=read(tag+'-time')
        for c in cohorts:
            g=q[(q.phase=='confirm')&(q.cohort==c)]
            for j,(m,x) in enumerate(g.groupby('method',sort=False)):
                t.append([tag if not j else '', ('Adult' if c==a else 'Adolescent') if not j else '',label(m,c),
                          len(x),sd(x.job_process_s/60),mean(x.allocated_device_s),f'{x.actor_updates.mean():,.0f}'])
            t.append(mid)
    save('timing',t[:-1])
def fresh():
    import pandas as pd
    safety=[['Cohort','Days','Method','Below 70','Below 54','Above 180','E40','Reset','Wins'],mid]
    exp=['tbr70_pct','tbr54_pct','tar180_pct','low40_per_100_days','resets_per_100_days']
    pairs=[['Cohort','Method','Days','TIR, pp [95\\% CI]','Reward [95\\% CI]','Wins'],mid]
    for tag,dd,n in [('II',ii,5),('III',iii,10)]:
        rows=[r'&&\multicolumn{2}{c}{Two days, mixed meals}&\multicolumn{2}{c}{Seven days, hard meals}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
          ['Cohort','Method','TIR (\\%)','Reward','TIR (\\%)','Reward'],mid]
        pairs.append(sub(6,'Study '+tag+', '+str(n)+' fresh seeds'))
        for c in cohorts:
            co='Adults' if c==a else 'Adolescents'
            methods=order[c].copy()
            if tag=='II':
                methods[-1]='spo-3' if c==y else 'crossq-base-100'
            elif c==y:methods.append('spo-parent')
            phases=['test','stress']
            v={}
            for h in phases:
                z=dd[(dd.phase==h)&(dd.cohort==c)].groupby('method')
                assert set(z.groups)==set(methods+['td3','sac']) and z.size().eq(n).all()
                v[h]=z[['tir_pct','reward']+exp].mean()
            for j,m in enumerate(methods+['td3','sac']):
                rows.append([co if not j else '',label(m,c)]+[leader(v[h].loc[m,k],v[h][k].max())
                    for h in phases for k in ['tir_pct','reward']])
                if j and m in methods:
                    for h in phases:
                        x=delta(dd,h,c,m,orig)
                        pairs.append([co if j==1 and h=='test' else '',label(m,c) if h=='test' else '',2 if h=='test' else 7,
                               ci(x.tir_pct),ci(x.reward),wins(x)])
                    pairs.append(r'\addlinespace[2pt]')
            if c==a:rows.append(mid)
            if n==10:
                for h in phases:
                    for j,m in enumerate(methods):
                        safety.append([co if not j and h=='test' else '',(2 if h=='test' else 7) if not j else '',
                          label(m,c)]+[rounded(v[h].loc[m,k]) for k in exp]+[wins(delta(dd,h,c,m,orig)) if j else '--'])
                    safety.append(r'\addlinespace[3pt]' if h=='test' else mid)
        pairs.append(mid)
        save('replicate'+str(n),rows)
    save('pairs',pairs[:-1])
    save('safety',safety[:-1])
    z=read('II-summary')
    z=z[z.scope=='extension'].set_index(['cohort','method'])
    rows=[['Cohort','Method','TIR (\\%)','Reward','Below 70','Above 180','Decision'],mid]
    for c in cohorts:
        if c==y:rows.append(mid)
        for j,m in enumerate(([orig,'ppo-c-15','ppo-b-04','crossq-base-100'] if c==a else [orig,'ppo-refine-01','ppo-refine-03','spo-3'])):
            l={'ppo-b-04':'PPO, single change','ppo-refine-03':'PPO, other local'}.get(m,nm.get(m))
            x=z.loc[(c,m)]
            rows.append([('Adults' if c==a else 'Adolescents') if not j else '',l]+[
                '%.2f'%x[k+'_mean'] for k in ['tir_pct','reward','tbr70_pct','tar180_pct']]+[
                {'pass':'Pass','exploratory':'Exploratory','original control':'Reference'}[x.comparison_status]])
    save('development',rows)

def breakdown():
    from verify import out,check
    z=read('III-draws')
    frames={}
    for variable in ['patient','scenario']:
        u=z[z.phase=='test'].groupby(['cohort','method','seed',variable])
        assert u.size().eq(12 if variable=='patient' else 40).all()
        x=u[['minutes','tir','tbr70','tar180','tbr54','tar250','low40','resets']].sum()
        df=u[['reward']].mean()
        for col in ['tir','tbr70','tar180','tbr54','tar250']:
            df[col+'_pct']=100*x[col]/x.minutes
        for col in ['low40','resets']:df[col+'_per_100_days']=144000*x[col]/x.minutes
        q=iii[iii.phase=='test'].set_index(['cohort','method','seed']).sort_index()
        check(df.groupby(level=[0,1,2]).mean(),q[df.columns])
        df.to_csv(out/(variable+'-by-seed.csv'))
        g=df.groupby(level=[0,1,3]).mean()
        g.to_csv(out/(variable+'-means.csv'))
        frames[variable]=g
    rows=[['Cohort','Method','Easy','Moderate','Hard','Mixed'],mid]
    for c in cohorts:
        if c==y:rows.append(mid)
        for j,m in enumerate(order[c]):
            v=frames['scenario'].loc[(c,m),'tir_pct']
            rows.append([('Adults' if c==a else 'Adolescents') if j==0 else '',label(m,c)]+
                 ['%.2f'%v[k] for k in ['easy','moderate','hard']]+['%.2f'%v.mean()])
    save('scenarios',rows)
    for c,m,total in [(a,par[0],5),(y,'spo-refine',7)]:
        diff=frames['patient'].loc[(c,m)]-frames['patient'].loc[(c,orig)]
        assert int((diff.tir_pct>0).sum())==total
        if c==a:
            assert (diff.tar180_pct>0).all()
        print(c,total,'of 10 subjects gained TIR, two largest increases',diff.tir_pct.nlargest(2).round(3).to_dict())

def factors():
    x=iii[(iii.cohort==a)&(iii.phase=='dev')]
    d=read('III-learn').query("cohort=='adult' and phase=='dev'")
    rows=[['Clip','Epochs','Updates','KL','TIR (\\%)','Reward','Below 70','Above 180'],mid]
    for m,eps,k in [('c15-clip-1-e5',.1,5),('c15-clip-2-e5',.2,5),('ppo-c-15',.1,10),('c15-clip-2-e10',.2,10)]:
        g=x[x.method==m];q=d[d.method==m]
        assert len(g)==len(q)==5
        rows.append([eps,k,f'{q.steps.mean():,.0f}',f'{q.signal_analytic_kl.mean():.6f}']+
                    [mean(g[j]) for j in ['tir_pct','reward','tbr70_pct','tar180_pct']])
    save('factor',rows)
    rows=[['Network or setting','Seeds','Adult TIR','Reward','Adolescent TIR','Reward'],mid]
    for m,l in [(None,'Starting PPO')]+[('sobol-%02d-ppo'%j,'Sobol %d'%j) for j in range(1,8)]+[
         ('wide-ppo','Width 128'),('skip-ppo','Residual, width 64')]:
        row=[l,3 if l.startswith('Sobol') else 5]
        for j,c in enumerate(cohorts):
            q=iii[(iii.phase=='dev')&(iii.cohort==c)&(iii.method==(m or par[j]))]
            assert len(q)==row[1]
            row.extend([mean(q.tir_pct),mean(q.reward)])
        rows.append(row)
    save('extra',rows)

if __name__=='__main__':
    one()
    full()
    timing()
    fresh()
    breakdown()
    factors()
