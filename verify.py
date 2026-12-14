"""Independent checks on the generated local evidence. No input files required."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd


def check(condition, description):
    """Raise even under Python optimisation, so checks are never silently skipped."""
    if not condition:
        raise ValueError('Check failed: '+description)


def verify(root):
    """Check invariants first, then compare the run to the report's headline counts."""
    sub = root/'autoencoder'
    audit = json.loads((root/'audit.json').read_text(encoding='utf8'))
    check((audit['normal'], audit['faulty'], audit['tail_cells']) == (2260,6400,54),'data audit')
    demo = pd.read_csv(root/'teacher_reproduction.csv')
    check((demo.fdr*800).round().tolist() == [798,799,221,800,800], 'course reproduction')
    df = pd.read_csv(sub/'per_fault.csv').set_index(['model','fault'])
    check(len(df)==45 and df.index.is_unique,'nine methods and five faults')
    check((df.normal_n==140).all() and (df.fault_n==800).all(),'sample boundaries')
    check(np.allclose(df.fdr, df.detected/800),'detection rates')
    check(np.allclose(df.holdout_far, df.holdout_alarms/460),'normal rates')
    check(np.allclose(df.delay_minutes,3*df.delay_samples),'time units')
    check((df.normal_runs<=df.holdout_alarms).all(),'run counts')
    for model, counts in {'PCA':[799,798,210,800,799],'AE10':[796,800,799,800,799]}.items():
        check(df.loc[model].sort_index().detected.tolist()==counts,model+' Table I')
    timeline = pd.read_csv(sub/'idv5_scores.csv')
    hourly = pd.read_csv(root/'hourly.csv')
    for key, expected in {'PCA':(210,14,14,9,3,0),'AE10':(799,400,62,5,24,3),
                          'Mean10':(795,396,39,12,6,3),'DPCA_EWMA':(410,137,5,4,2,6)}.items():
        row = df.loc[(key,5)]
        got = (row.detected,round(400*row.late_fdr),row.holdout_alarms,
               row.normal_runs,row.longest_run,row.delay_minutes)
        check(got==expected,f'{key} report comparison {got}')
        if key in hourly.columns:
            # Recount alarms directly from the score-to-limit ratio.
            s=timeline.loc[(timeline.model==key)&(timeline['sample']>=161),'ratio']
            flags=(s.to_numpy()>1)
            check(flags.sum()==row.detected,key+' strict threshold')
            check(np.array_equal(flags.reshape(40,20).sum(1),hourly[key]),key+' hourly plot')
    other = pd.read_csv(sub/'retrospective.csv')
    check((other.holdout_alarms==5).all(),'retrospective design')
    m=other.query('fault==5').set_index('model')
    check(m.loc['AE10','detected']==798 and m.loc['Mean10','detected']==772,'matched comparison')
    check(len(list(root.glob('fig[1-6]_*.png')))==6,'report plots')
    print('PASS: audit, reproduction, denominators, rates, delays, both tables, hourly chart and sensitivity check.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    verify(parser.parse_args().output_dir)
