"""Reproducible normal-only PCA/DPCA monitoring study for MFE411TC.

Run: python run_experiment.py --data-dir PATH_TO_FEATURES --output-dir results
Data are intentionally excluded. Only normal runs determine fitted parameters
and primary limits. The study is exploratory. Code developed with AI assistance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mplcache'))
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FAULTS = [1, 4, 5, 6, 7]
WARMUP = 20


def embed(x, lag):
    """Stack current and past samples only; return original zero-based indices."""
    idx = np.arange(lag, len(x))
    return np.concatenate([x[idx-k] for k in range(lag+1)], axis=1), idx


def smooth(x, alpha):
    """Causal EWMA, initialized at the first score of each independent run."""
    out = x.copy()
    for i in range(1, len(out)):
        out[i] = alpha*x[i] + (1-alpha)*out[i-1]
    return out


class Monitor:
    """Normal-only standardization, SVD PCA, and joint normal calibration."""
    def __init__(self, lag=0, alpha=1.0, variance=.95):
        self.lag, self.alpha, self.variance = lag, alpha, variance

    def raw(self, x):
        x, idx = embed(self.scaler.transform(x), self.lag)
        t = self.pca.transform(x)
        residual = x-self.pca.inverse_transform(t)
        stats = np.column_stack(((t*t/np.maximum(self.pca.explained_variance_, 1e-12)).sum(1), (residual*residual).sum(1)))
        return stats, residual, idx

    def score(self, x):
        stats, residual, idx = self.raw(x)
        values = smooth(stats/self.reference, self.alpha).max(axis=1)
        return values, residual, idx

    def fit(self, train, calibration):
        self.scaler = StandardScaler().fit(train)
        x, _ = embed(self.scaler.transform(train), self.lag)
        self.pca = PCA(n_components=self.variance, svd_solver='full').fit(x)
        stats, _, _ = self.raw(train)
        self.reference = np.maximum(np.median(stats, axis=0), 1e-12)
        s, _, idx = self.score(calibration)
        self.threshold = float(np.quantile(s[idx >= WARMUP], .99))
        return self


def metrics(score, idx, threshold, onset=160):
    """Use zero-based elapsed delay: alarm at sample 161 has delay zero."""
    alarm = score > threshold
    pre = (idx >= WARMUP) & (idx < onset)
    post = idx >= onset
    hit = idx[post & alarm]
    return {'far': float(alarm[pre].mean()), 'fdr': float(alarm[post].mean()),
            'delay_samples': int(hit[0]-onset) if len(hit) else None,
            'delay_minutes': int(hit[0]-onset)*3 if len(hit) else None,
            'normal_n': int(pre.sum()), 'fault_n': int(post.sum())}


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    frames = {p.stem: pd.read_csv(p) for p in sorted(data_dir.glob('*.csv'))}
    train = frames['d00_train'].to_numpy()
    normal = frames['d00_test'].to_numpy()
    assert train.shape == (500, 52) and normal.shape == (960, 52)
    audit = []
    for name, df in frames.items():
        assert df.columns.tolist() == frames['d00_train'].columns.tolist()
        assert np.isfinite(df.to_numpy()).all(), name
        audit.append({'file': name, 'rows':len(df), 'columns':len(df.columns),
                      'missing':int(df.isna().sum().sum()),'duplicates':int(df.duplicated().sum()),
                      'sha256':hashlib.sha256((data_dir/(name+'.csv')).read_bytes()).hexdigest()})
    # Use the same PCA settings across fault types.
    configs = [('PCA',0,1.), ('DPCA',1,1.), ('PCA_EWMA',0,.2), ('DPCA_EWMA',1,.2),
               ('DPCA_lag2',2,1.), ('DPCA_lag3',3,1.), ('DPCA_lag5',5,1.)]
    rows, normal_rows, traces, fitted = [], [], {}, {}
    for name, lag, alpha in configs:
        model = Monitor(lag,alpha).fit(train, normal[:480])
        fitted[name] = model
        s, _, idx = model.score(normal[480:])
        normal_rows.append({'model': name, 'heldout_far':float((s[idx>=WARMUP]>model.threshold).mean()),
                            'normal_n':int((idx>=WARMUP).sum()),'components':int(model.pca.n_components_),
                            'threshold': model.threshold, 'lag':lag,'alpha':alpha})
        for fault in FAULTS:
            x = frames[f'd{fault:02d}_test'].to_numpy()
            score, residual, idx = model.score(x)
            rows.append({'model':name,'fault':fault,**metrics(score,idx,model.threshold)})
            traces[name,fault] = (idx,score/model.threshold)
            if name in ['PCA','DPCA']:
                hit = np.flatnonzero((idx>=160)&(score>model.threshold))
                if len(hit):
                    first = hit[0]
                    # First alarm plus nine subsequent points, restricted to available data.
                    c = (residual[first:first+10]**2).reshape(-1,lag+1,52).sum(axis=1).mean(axis=0)
                    order = np.argsort(c)[::-1][:10]
                    pd.DataFrame({'variable':frames['d00_train'].columns[order],
                                  'q_contribution':c[order], 'share_total_q':c[order]/c.sum(),
                                  'first_alarm_sample':int(idx[first]+1)}).to_csv(output/f'contributions_{name}_fault{fault}.csv',index=False)
    results = pd.DataFrame(rows)
    results.to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(normal_rows).to_csv(output/'normal_holdout.csv',index=False)
    # Fixed-seed measurement-noise stress test; thresholds remain unchanged.
    noise_rows = []
    rng = np.random.default_rng(20261209)
    noise = {f:rng.normal(size=(960,52))*.1*train.std(axis=0) for f in FAULTS}
    for name in ['PCA','DPCA']:
        for f in FAULTS:
            m = fitted[name]
            s,_,idx=m.score(frames[f'd{f:02d}_test'].to_numpy()+noise[f])
            noise_rows.append({'model':name,'fault':f,**metrics(s,idx,m.threshold)})
    pd.DataFrame(noise_rows).to_csv(output/'noise_stress.csv',index=False)
    # Reproduce the supplied marginal-threshold protocol separately.
    ref=Monitor().fit(train,normal)
    cal,_,_=ref.raw(normal)
    limits=np.quantile(cal,.99,axis=0)
    teacher=[]
    for f in FAULTS:
        stats,_,idx=ref.raw(frames[f'd{f:02d}_test'].to_numpy())
        alarm=(stats>limits).any(axis=1)
        hit=idx[(idx>=160)&alarm]
        teacher.append({'fault':f,'far':float(alarm[:160].mean()),'fdr':float(alarm[160:].mean()),
                        'teacher_delay_samples':int(hit[0]-159) if len(hit) else None})
    pd.DataFrame(teacher).to_csv(output/'teacher_reproduction.csv',index=False)
    metadata={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
              'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__,'seed':20261209,
              'training':'d00_train all 500','calibration':'d00_test rows 1-480',
              'normal_holdout':'d00_test rows 481-960, reset state, discard first 20',
              'faults':FAULTS,'fault_onset_one_based':161,'sample_minutes':3,
              'evaluation_warmup':20,'quantile':.99,'variance_retained':.95,
              'delay_convention':'0 samples means first faulty sample, teacher uses 1',
              'configurations':configs,'audit':audit}
    (output/'run_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for j,name in enumerate(['PCA','DPCA','PCA_EWMA','DPCA_EWMA']):
        sub=results[results.model==name]
        axes[0].bar(np.arange(5)+(j-1.5)*.19,sub.fdr*100,.19,label=name.replace('_',' + '))
    axes[0].set(xticks=np.arange(5),xticklabels=[str(f) for f in FAULTS],xlabel='Fault ID',ylabel='FDR (%)',ylim=(0,105))
    axes[0].legend(fontsize=8)
    axes[1].bar([x['model'].replace('_',' + ') for x in normal_rows[:4]],[100*x['heldout_far'] for x in normal_rows[:4]],color=['#245780','#dc7e38','#49998a','#99548c'])
    axes[1].tick_params(axis='x',labelrotation=20)
    axes[1].set(ylabel='Held-out normal FAR (%)')
    fig.savefig(output/'comparison.png',dpi=220); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True,layout='constrained')
    for ax,f in zip(axes,[4,5]):
        for name in ['PCA','DPCA']:
            idx,s=traces[name,f]; ax.plot(idx+1,s,label=name,lw=.9)
        ax.axhline(1,color='black',ls='--',lw=.8); ax.axvline(161,color='#ad3e36',ls=':')
        ax.set(ylabel='Score / threshold',title=f'Fault {f}',yscale='log'); ax.legend()
    axes[-1].set_xlabel('Sample index (fault begins at 161)')
    fig.savefig(output/'fault_timelines.png',dpi=220);plt.close(fig)
    print(results.to_string(index=False));print(pd.DataFrame(normal_rows).to_string(index=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    args=parser.parse_args()
    run(args.data_dir,args.output_dir)
