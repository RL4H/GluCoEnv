"""Vector plots for the typeset report. Use the same matched units as verify.py."""
from verify import read, iii, delta, eff, folder
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tables import a as adult, y as teen, orig, order, label, par
from verify import short, out
figdir = folder.parent/'figures'
figdir.mkdir(exist_ok=True)
ink,slate,rule='#182524','#475569','#cddbd4'
teal,clay,blue,purple='#006c67','#a64832','#2359a6','#67479b'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
    'xtick.color':slate,'ytick.color':slate,'axes.edgecolor':rule,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.major.size':0,
    'ytick.major.size':0,'pdf.fonttype':42,'axes.titlesize':9.5,'axes.titleweight':'bold',
    'axes.titlepad':7,'axes.labelsize':9,'xtick.labelsize':8.4,'ytick.labelsize':8.4,
    'legend.fontsize':8.5,'legend.frameon':False,'lines.solid_capstyle':'round'})
def save(f,name):
    f.savefig(figdir/(name+'.pdf'),metadata=dict(CreationDate=None,Creator='Matplotlib'))
    plt.close(f)
def overview():
    """Three named policies per cohort from exactly the same held-out two-day test."""
    from matplotlib.patches import Rectangle
    import pandas as pd
    selections=[(c,order[c],[label(m,c) for m in order[c]]) for c in [adult,teen]]
    fig=plt.figure(figsize=(6.44,2.27))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.set_axis_off()
    def txt(x,y,s,ha='left',color=ink,bold=False,size=9.3):
        return ax.text(x,y,s,ha=ha,va='center',weight='bold' if bold else 'normal',color=color,fontsize=size)
    def line(y,col=rule): ax.plot([0,100],[y,y],color=col,lw=.7)
    txt(.5,95,'Controller',bold=True)
    txt(39.5,95,'TIR',ha='right',bold=True)
    txt(53,95,'Reward',ha='right',bold=True)
    txt(77.6,95,'Time by glucose range',ha='center',bold=True,size=8.8)
    line(89,ink)
    cols=[clay,teal,'#7796B6']
    records=[]
    for i,(c,methods,labels) in enumerate(selections):
        yy=83.7-39*i
        txt(.5,yy,['Adults','Adolescents'][i],color=teal,bold=True,size=9.4)
        data=iii[(iii.cohort==c)&(iii.phase=='test')]
        group=data.groupby('method')
        assert group.size().eq(10).all() and data.score_minutes.eq(2880).all() and data.burnin_minutes.eq(1440).all()
        means=group[['tir_pct','reward','tbr70_pct','tar180_pct']].mean()
        for j,(m,lbl) in enumerate(zip(methods,labels)):
            y=yy-9.4*(j+1)
            x=means.loc[m]
            records.append(dict(cohort=c,controller=lbl,method=m,seeds=10,**x.to_dict()))
            txt(.6,y,lbl,size=9.1)
            for col,u,suffix in [('tir_pct',39.5,'%'),('reward',53,'')]:
                win=x[col]==means[col].max()
                txt(u,y,f'{x[col]:.2f}'+suffix,ha='right',bold=win,color=teal if win else ink,size=9.3)
            left=55.5
            for key,color in zip(['tbr70_pct','tir_pct','tar180_pct'],cols):
                dx=x[key]*.444
                ax.add_patch(Rectangle((left,y-2.45),dx,4.9,facecolor=color,lw=0))
                left+=dx
            assert abs(left-99.9)<1e-5
        line(yy-33.8)
    for u,color,t in zip([8.2,35.1,67.5],cols,['Below 70 mg/dL','70–180 mg/dL (TIR)','Above 180 mg/dL']):
        ax.add_patch(Rectangle((u,2.7),1.52,3.95,facecolor=color,lw=0))
        txt(u+2.55,4.65,t,color=slate,size=8.4)
    pd.DataFrame(records).to_csv(folder/'checks'/'overview.csv',index=False)
    save(fig,'overview')

def screen():
    d=read('II-summary')
    f,axs=plt.subplots(1,2,figsize=(6.44,2.36))
    f.subplots_adjust(left=.103,right=.976,top=.84,bottom=.305,wspace=.23)
    for j,(ax,c) in enumerate(zip(axs,[adult,teen])):
        g=d[(d.scope=='screen')&(d.cohort==c)&d.method.str.startswith('ppo')].set_index('method')
        assert len(g)==45
        x=g[['tir_pct_mean','reward_mean']]
        ax.grid(color=rule,lw=.55)
        winner=[par[0],'ppo-refine-01'][j]
        for i,(q,col,m,s,name) in enumerate([(g.comparison_status=='exploratory',slate,'o',15,'Other settings'),
                  (g.comparison_status=='pass',teal,'^',37,'Passed screen'),
                  (g.index==orig,blue,'s',32,'Baseline PPO'),
                  (g.index==winner,clay,'D',36,'Selected PPO')]):
            if i<2:q=q&(g.index!=winner)
            xy=x.loc[q]
            ax.scatter(xy.iloc[:,0],xy.iloc[:,1],c=col,marker=m,s=s,edgecolor='white',linewidth=.5,
                       alpha=.74 if i==0 else 1,zorder=3+i,label=name)
        ax.set_title(['Adults','Adolescents'][j],pad=4)
        ax.set_xlim(45,80)
        ax.set_xticks([45,50,55,60,65,70,75,80])
        ax.set_ylim(230,278)
        ax.set_yticks([230,240,250,260,270])
    axs[0].set_ylabel('One-day reward')
    f.text(.54,.119,'Time in range (%)',ha='center')
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,columnspacing=1.1,handletextpad=.28,borderaxespad=0)
    save(f,'search')

def paired(by_subject=False):
    """Absolute scores for matched training seeds or for individual subjects."""
    import pandas as pd
    f,axes=plt.subplots(1,2,figsize=(6.44,3.15 if by_subject else 2.12))
    f.subplots_adjust(left=.082,right=.983,top=.885 if by_subject else .835,
                      bottom=.255 if by_subject else .35,wspace=.23)
    if by_subject:
        data=pd.read_csv(out/'patient-means.csv')
    for ax,c in zip(axes,[adult,teen]):
        if by_subject:
            x=data[data.cohort==c].pivot(index='patient',columns='method',values='tir_pct')
            new=par[0] if c==adult else 'spo-refine'
            limits=(28,102)
        else:
            q=short[(short.study=='long')&(short.cohort==c)&(short.split=='test')]
            x=q.pivot(index='seed',columns='algorithm',values='tir_pct')
            new='sac-crossq' if c==adult else 'ppo-predictive-lstm'
            limits=(28,84)
        x=x.sort_index()
        assert len(x)==(10 if by_subject else 5)
        ys=np.arange(len(x))
        ax.hlines(ys,x[orig],x[new],color='#869C9D',lw=1.6,zorder=1)
        ax.plot(x[orig],ys,'s',markerfacecolor='white',mec=blue,ms=5,mew=1.25,label='Baseline PPO')
        col=teal if c==adult else clay
        ax.plot(x[new],ys,'o',color=col,ms=4.7,label=label(new,c))
        ax.set(yticks=ys,yticklabels=[str(v)[-3 if by_subject else -2:] for v in x.index],
               xlim=limits,ylim=(len(x)-.55,-.45))
        ax.set_xticks(range(30,limits[1],10))
        ax.grid(axis='x',color=rule,lw=.55)
        ax.set_title('Adults' if c==adult else 'Adolescents',pad=6)
    axes[0].set_ylabel('Virtual subject' if by_subject else 'Training seed')
    f.text(.527,.094 if by_subject else .133,'Time in range (%)',ha='center')
    h,l=axes[0].get_legend_handles_labels()
    hb,lb=axes[1].get_legend_handles_labels()
    f.legend(h+hb[1:],l+lb[1:],loc='lower center',ncol=3,handletextpad=.27,columnspacing=1.7,borderaxespad=0)
    save(f,'subjects' if by_subject else 'budget')
def curves():
    df=read('III-series')
    f,axes=plt.subplots(1,2,figsize=(6.44,2.35))
    f.subplots_adjust(left=.092,right=.98,top=.838,bottom=.270,wspace=.21)
    for ax,c in zip(axes,[adult,teen]):
        for k,m in enumerate(order[c]):
            g=df[(df.phase=='confirm')&(df.method==m)&(df.cohort==c)].groupby('interactions').tir_pct
            assert len(g)==6 and g.size().eq(10).all()
            t=g.mean().index.to_numpy()/1e6
            r=g.mean().to_numpy()
            ax.plot(t,r,color=[blue,teal,clay][k],lw=1.28,marker=['s','o','^'][k],markersize=3.7,
                    linestyle=['--','-',':'][k],label=label(m,c))
        ax.grid(color=rule,lw=.55)
        ax.set_title('Adults' if c==adult else 'Adolescents',pad=5)
        ax.set(ylim=(24,81),xlim=(-.2,8.4),yticks=[30,40,50,60,70,80],xticks=[0,2,4,6,8])
        ax.legend(loc='lower right',fontsize=8.0,labelspacing=.27,handlelength=1.65,handletextpad=.42,
                  frameon=True,edgecolor='none',borderaxespad=.03,framealpha=.92)
    axes[0].set_ylabel('Time in range (%)')
    f.text(.534,.040,'Training decisions per policy (millions)',ha='center')
    save(f,'curves')
if __name__=='__main__':
    overview()
    paired()
    screen()
    paired(True)
    curves()
