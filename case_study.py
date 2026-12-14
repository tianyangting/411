"""Run the whole exploratory study on the authorised local course copy."""
import argparse
import json
from pathlib import Path
import run_experiment as pca
import run_autoencoder as ae
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NAVY, TEAL, RED, GREY = '#203955', '#007566', '#B14A22', '#63758C'


def audit(path, out):
    """Validate onset against labels, independently of the model input."""
    labels = pd.read_csv(path.parent / 'labels.csv')
    expected = {f'd{n:02d}_{s}.csv' for n in [0]+pca.FAULTS for s in ('train','test')}
    if set(labels.file) != expected or {f.name for f in path.glob('*.csv')} != expected:
        raise ValueError('Use the 12-file features folder and its adjacent labels.csv')
    for name, part in labels.groupby('file'):
        n = len(pd.read_csv(path / name))
        start = n if name.startswith('d00') else (160 if 'test' in name else 0)
        if not np.array_equal(part.sample_index, np.arange(1, n+1)) or not np.array_equal(
                part.is_fault, (np.arange(n) >= start).astype(int)):
            raise ValueError('Inconsistent labels for ' + name)
    train = pd.read_csv(path/'d00_train.csv').to_numpy(float)
    sd = train.std(0)
    if not np.isfinite(train).all() or sd.min() <= 0:
        raise ValueError('Invalid training variance or non-finite values')
    z = (train-train.mean(0))/sd
    check = dict(rows=len(labels), faulty=int(labels.is_fault.sum()),
                 normal=int((labels.is_fault == 0).sum()), min_sd=float(sd.min()),
                 max_sd=float(sd.max()), tail_cells=int((abs(z)>3).sum()),
                 tail_rows=int((abs(z)>3).any(1).sum()))
    print(check)
    (out/'audit.json').write_text(json.dumps(check,indent=2),encoding='utf8')


def make_figures(path, out):
    """Build every report plot from the new run. Keep all outputs local."""
    sub = out/'autoencoder'
    primary = pd.read_csv(sub/'per_fault.csv').query('fault==5').set_index('model')
    matched = pd.read_csv(sub/'retrospective.csv').query('fault==5').set_index('model')
    scores = pd.read_csv(sub/'idv5_scores.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':GREY,'text.color':NAVY})
    def canvas(h=1.88):
        return plt.subplots(figsize=(3.43,h),layout='constrained')
    def save(fig, name):
        fig.savefig(out/(name+'.png'),dpi=330)
        plt.close(fig)
    def get(name):
        return pd.read_csv(path/(name+'.csv')).to_numpy(float)
    train, normal, fault = get('d00_train'), get('d00_test'), get('d05_test')
    m = pca.Monitor().fit(train,normal[:480])
    stats = m.raw(fault)[0]/m.reference/m.threshold
    # Each value is divided by its equivalent raw threshold. Either can trigger.
    print('Original marginal limits',np.quantile(m.raw(normal)[0],.99,axis=0))
    print('First faulty T2 and Q ratios',stats[160])
    fig, ax = canvas()
    for i, label in enumerate(['T²','Q']):
        ax.plot(np.arange(1,961), stats[:,i], lw=.65,color=[NAVY,RED][i],label=label)
    ax.axhline(1,color='black',lw=.8,ls='--')
    ax.axvline(161,color=TEAL,ls=':',lw=1.2)
    ax.set(yscale='log',ylabel='Statistic / limit',xlabel='Sample (onset at 161)',xlim=(1,960))
    ax.legend(frameon=False,ncol=2,loc='upper right')
    save(fig,'fig1_pca')
    fig, ax = canvas()
    hourly = {}
    for name, color, style in [('AE10',TEAL,'-'),('DPCA_EWMA',RED,'--'),('PCA',NAVY,'-')]:
        data = scores.loc[(scores.model==name)&(scores['sample']>160),'ratio'].values
        hits = (data>1).reshape(40,20).sum(1)
        hourly[name] = hits
        ax.plot(np.arange(1,41),hits,ls=style,lw=1.25,color=color,label=name.replace('_',' + '))
    pd.DataFrame(hourly,index=np.arange(1,41)).to_csv(out/'hourly.csv',index_label='hour')
    ax.set(xlabel='Hour after onset',ylabel='Flags per 20 readings',yticks=[0,5,10,15,20],
           ylim=(-1,22),xlim=(1,40),xticks=[1,10,20,30,40])
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.28),ncol=3,fontsize=7)
    save(fig,'fig2_hours')
    fig, ax = canvas(1.83)
    models = ['PCA','DPCA_EWMA','Mean10','AE10']
    pos = np.arange(4)
    for step, col, title, color in [(-.18,'late_fdr','Late detection',TEAL),(.18,'holdout_far','False flags',RED)]:
        bars = ax.barh(pos+step,primary.loc[models,col]*100,.34,color=color,label=title)
        ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
    ax.set(yticks=pos,yticklabels=['PCA','DPCA +\nEWMA','Mean10','AE10'],xlim=(0,124),
           xticks=[0,25,50,75,100],xlabel='Share of readings (%)')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.4,1.30),ncol=2,fontsize=7)
    ax.invert_yaxis()
    save(fig,'fig3_tradeoff')
    fig, ax = canvas()
    widths = ['AE1','AE5','AE10','AE20']
    for col,label,colr in [('fdr','Detection',TEAL),('holdout_far','False flags',RED)]:
        y = primary.loc[widths,col].values*100
        ax.plot(range(4),y,marker='o',color=colr,label=label)
        for i,v in enumerate(y):
            ax.text(i,v+(5 if col=='holdout_far' else -15),f'{v:.1f}',ha='center',fontsize=7)
    ax.set(ylim=(0,108),xlim=(-.25,3.25),xticks=range(4),xticklabels=[1,5,10,20],
           xlabel='Window length (readings)',ylabel='Flagged (%)')
    ax.legend(loc='center',ncol=2,frameon=False,fontsize=7)
    save(fig,'fig4_window')
    fig, ax = canvas(1.69)
    for i, (df,label,c) in enumerate([(primary,'Original',NAVY),(matched,'Retrospective',TEAL)]):
        vals = df.loc[models,'detected'].values
        ax.scatter(vals,pos+i*.18,marker=['o','s'][i],s=19,color=c,label=label)
        for k,v in enumerate(vals):
            ax.text(v+25,k+i*.18+(-.12 if not i else .12),str(v),va='center',fontsize=7)
    ax.set(yticks=pos+.09,yticklabels=['PCA','DPCA +\nEWMA','Mean10','AE10'],ylim=(-.45,3.58),
           xlim=(0,960),xticks=[0,200,400,600,800],xlabel='IDV(5) detections out of 800')
    ax.invert_yaxis()
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.39,1.39),ncol=2,fontsize=7)
    save(fig,'fig5_matched')
    fig, ax = canvas(1.58)
    ranks = pd.read_csv(sub/'variables.csv').query('fault==5 and rank<=2')
    bars = ax.barh(pos,ranks.mean_abs_z,color=[NAVY,NAVY,TEAL,TEAL],height=.62)
    ax.bar_label(bars,fmt='%.2f',fontsize=7,padding=2)
    ax.set(yticks=pos,yticklabels=[('Early   ' if i<2 else 'Late    ')+v for i,v in enumerate(ranks.variable)],
           xlim=(0,15.5),xlabel='Mean absolute standardised residual')
    ax.invert_yaxis()
    save(fig,'fig6_channels')
    print(primary[['detected','normal_runs','longest_run','holdout_alarms']])
    print(matched[['detected','delay_minutes','holdout_alarms']])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        audit(data,out)
        pca.run(data,out)
        ae.run(data,out/'autoencoder')
        make_figures(data,out)
