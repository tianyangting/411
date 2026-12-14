"""Normal-only autoencoder with causal residual pooling for the TE course subset.

Run from the project root with --data-dir PATH_TO_FEATURES.
The five seeds form one ensemble. No individual seed is selected by fault FDR.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_experiment import FAULTS, WARMUP, Monitor, metrics

SEEDS = (11, 23, 37, 53, 71)
WIDTHS = (1, 5, 10, 20)
PRIMARY = 10
ONSET = 160


def rolling(x, width):
    """Causal trailing means. Unavailable initial windows retain NaNs."""
    sums = np.vstack((np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)))
    out = np.full_like(x, np.nan)
    out[width - 1:] = (sums[width:] - sums[:-width]) / width
    return out


def pool(residuals, width):
    """Standardize each signed window mean against normal training windows."""
    windows = {key: rolling(x, width) for key, x in residuals.items()}
    scaler = StandardScaler().fit(windows['train'][width - 1:])
    return {key: np.abs(scaler.transform(win)) for key, win in windows.items()}


def evaluate(name, scores, records, matched=None, limit=None):
    if limit is None:
        limit = float(np.quantile(scores['cal'][WARMUP:], .99))
    if matched is not None:
        # Retrospective comparison only. This threshold reuses the holdout.
        equal_limit = float(np.sort(scores['hold'][WARMUP:])[-6])
        evaluate(name, scores, matched, limit=equal_limit)
    alarms = {key: s > limit for key, s in scores.items()}
    # Consecutive exceedances form one run. This is a descriptive grouping,
    # not a claim about how an operator would acknowledge an incident.
    hold = alarms['hold'][WARMUP:]
    edges = np.diff(np.r_[0, hold.astype(int), 0])
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    for f in FAULTS:
        s = scores[f]
        a = alarms[f]
        records.append(dict(model=name, fault=f, threshold=limit,
                            normal_runs=len(lengths), longest_run=int(lengths.max(initial=0)),
                            **metrics(s, np.arange(len(s)), limit),
                            holdout_alarms=int(alarms['hold'][WARMUP:].sum()),
                            holdout_far=alarms['hold'][WARMUP:].mean(),
                            detected=int(a[ONSET:].sum()), late_fdr=a[-400:].mean(),
                            extra_fdr=alarms['extra'+str(f)][WARMUP:].mean()))
    return limit


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    columns = [f'XMEAS_{j}' for j in range(1, 42)] + [f'XMV_{j}' for j in range(1, 12)]
    hashes = {}

    def load(name, rows):
        file = data / (name + '.csv')
        df = pd.read_csv(file)
        if list(df) != columns or len(df) != rows or not np.isfinite(df.values).all():
            raise ValueError(f'Unexpected shape, columns or values in {name}')
        hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
        return df.to_numpy(dtype=float)

    train, normal = load('d00_train', 500), load('d00_test', 960)
    scaler = StandardScaler().fit(train)
    z = scaler.transform(train)
    nets = []
    for seed in SEEDS:
        net = MLPRegressor(hidden_layer_sizes=(12,), activation='tanh', solver='adam',
                           batch_size=64, max_iter=500, learning_rate_init=.003,
                           alpha=.01, tol=.0001, n_iter_no_change=12, random_state=seed)
        nets.append(net.fit(z, z))

    # Split before scoring so no temporal state crosses a boundary.
    runs = {'train': train, 'cal': normal[:480], 'hold': normal[480:]}
    for f in FAULTS:
        runs[f] = load(f'd{f:02d}_test', 960)
        # Fault-only training files are reserved exclusively for a second evaluation.
        runs['extra'+str(f)] = load(f'd{f:02d}_train', 480)
    standardized = {k: scaler.transform(x) for k, x in runs.items()}
    records, seed_rows, variables, timelines, matched = [], [], [], [], []
    for name, lag, alpha in [('PCA', 0, 1.), ('DPCA', 1, 1.), ('PCA_EWMA', 0, .2),
                             ('DPCA_EWMA', 1, .2)]:
        monitor = Monitor(lag, alpha).fit(train, runs['cal'])
        scores = {}
        for k, x in runs.items():
            s, _, idx = monitor.score(x)
            scores[k] = np.full(len(x), np.nan)
            scores[k][idx] = s
        limit = evaluate(name, scores, records, matched)
        timelines.append(pd.DataFrame(dict(model=name, sample=np.arange(1,961),
                                           ratio=scores[5]/limit)))

    # An identical detector without reconstruction isolates the effect of pooling.
    control = pool(standardized, PRIMARY)
    evaluate('Mean10', {k: x.max(axis=1) for k, x in control.items()}, records, matched)
    residuals = [{k: x - net.predict(x) for k, x in standardized.items()} for net in nets]
    for w in WIDTHS:
        by_seed = [pool(r, w) for r in residuals]
        # Use a robust consensus for each channel before taking the maximum.
        channel = {k: np.median([v[k] for v in by_seed], axis=0) for k in runs}
        scores = {k: x.max(axis=1) for k, x in channel.items()}
        name = f'AE{w}'
        limit = evaluate(name, scores, records, matched)
        if w != PRIMARY:
            continue
        for seed, v in zip(SEEDS, by_seed):
            evaluate(f'seed_{seed}', {k: x.max(axis=1) for k, x in v.items()}, seed_rows)
        timelines.append(pd.DataFrame(dict(model=name, sample=np.arange(1,961),
                                           ratio=scores[5]/limit)))
        for f in FAULTS:
            hits = np.flatnonzero((np.arange(len(scores[f])) >= ONSET) & (scores[f] > limit))
            if not hits.size:
                continue
            h = int(hits[0])
            for phase, mat in [('first_alarm', channel[f][h:h+10]), ('last_400', channel[f][-400:])]:
                strength = mat.mean(axis=0)
                for rank, j in enumerate(np.argsort(-strength)[:5], 1):
                    variables.append(dict(fault=f, phase=phase, first_alarm=h+1, rank=rank,
                                          variable=columns[j], mean_abs_z=strength[j]))
    df = pd.DataFrame(records)
    df.to_csv(output/'per_fault.csv', index=False)
    pd.DataFrame(matched).to_csv(output/'retrospective.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(output/'seeds.csv', index=False)
    pd.DataFrame(variables).to_csv(output/'variables.csv', index=False)
    pd.concat(timelines).to_csv(output/'idv5_scores.csv', index=False)
    summary = df.groupby('model', sort=False).agg(
        macro_fdr=('fdr','mean'), holdout_far=('holdout_far','first'),
        holdout_alarms=('holdout_alarms','first'), extra_macro_fdr=('extra_fdr','mean'))
    summary = summary.join(df[df.fault == 5].set_index('model')[['fdr','delay_minutes','late_fdr','extra_fdr']].add_prefix('idv5_'))
    summary.to_csv(output/'summary.csv')
    meta = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, sha256=hashes,
                shared_4_5_prefix=bool(np.array_equal(runs[4][:160], runs[5][:160])),
                model='52-12-52 tanh, linear output', seeds=SEEDS,
                epochs=[int(n.n_iter_) for n in nets], widths=WIDTHS, primary=PRIMARY,
                normal_fit='d00_train', normal_calibration='d00_test 21-480',
                holdout='d00_test 501-960', quantile=.99, warmup=WARMUP,
                preamble='21-160', fault='161-960', late='561-960',
                extra='fault train files, 21-480 only, evaluation only', minutes_per_sample=3)
    (output/'protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(summary.round(5).to_string())
    print('Retrospective comparison only. Holdout used to set limits.')
    print(pd.DataFrame(matched).query('fault == 5').round(5).to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('results/autoencoder'))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.data_dir, args.output_dir)
