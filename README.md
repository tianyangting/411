# Sustained fault detection with PCA and an autoencoder

MFE411TC Case 4 · Route B · Tennessee Eastman monitoring

Can a shift engineer rely on a quiet display after a cooling disturbance? This experiment checks early warning, late coverage and normal alarm burden separately. It reproduces the course PCA demonstration, applies common normal calibration, then evaluates a five-network autoencoder with causal residual averaging (AE10). A direct moving mean (Mean10) isolates what averaging achieves without a network.

## Reproduce the analysis

Use an authorised local copy of the five-fault course subset. Keep the data **outside** this repository. The features folder must contain train and test CSVs for d00, d01, d04, d05, d06 and d07. Its parent must contain labels.csv. Pass the features folder itself to the script. File order and column order matter.

The tested environment used CPython 3.14.6 on Windows. The requirements file records the exact analysis versions. Use an isolated environment. From the repository root on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe case_study.py --data-dir "PATH_TO_FEATURES"
.\.venv\Scripts\python.exe verify.py
```

With the dependencies already installed, the cross-platform entry point is

```bash
python case_study.py --data-dir "/path/to/subset_5faults/features"
python verify.py
```

Replace the example path with your own local folder. Default output is results. Set --output-dir on both commands to use a different destination. The verification command checks key counts, threshold logic and reported results. Numeric optimisation may differ across systems. If checks fail, first compare input hashes, package versions and the recorded epochs. Do not change test expectations to fit the run.

## Experimental controls

1. Fit the standardiser and models on 500 d00_train readings. The lecture reproduction uses separate T² and Q limits from the entire normal test file. Its first-alarm count starts at one.
2. Use a separate study protocol for fair comparisons. Divide each PCA statistic by its training median and take the maximum. DPCA uses the previous reading as well. When enabled, EWMA uses weight 0.2 on each new statistic before the maximum.
3. Reconstruct individual rows with 52–12–52 networks. Seeds are 11, 23, 37, 53 and 71. For each channel, average signed errors over a trailing window, standardise against training windows and take the absolute value. Take the median across seeds per channel, then the maximum across channels. Test window lengths 1, 5, 10 and 20. Mean10 bypasses reconstruction.
4. Reset each block and exclude its first 20 readings. Use each method’s original 99th percentile on d00_test rows 21–480 and check normal flags on rows 501–960. Use rows 21–160 and 161–960 of each fault test for preamble FAR and fault detection. Delay is zero for a flag at row 161. Evaluate fault-only training files separately on rows 21–480.
5. Count uninterrupted sequences of normal flags, including any run starting at the first scored row. These groups do not correspond to verified incidents. The retrospective check sets each limit to the sixth largest normal holdout score. It cannot provide an independent estimate of future false alarms.

## Main results and evidence

| Method | IDV(5) flags / 800 | Late / 400 | Normal / 460 | Runs | Longest run | Delay in minutes |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 210 | 14 | 14 | 9 | 3 | 0 |
| DPCA + EWMA | 410 | 137 | 5 | 4 | 2 | 6 |
| Mean10 | 795 | 396 | 39 | 12 | 6 | 3 |
| AE10 | 799 | 400 | 62 | 5 | 24 | 3 |

AE10 improved late coverage, but the four extra IDV(5) detections over Mean10 coincided with 23 more normal flags. These observations have different denominators. This is an exploratory comparison motivated by prior inspection of the same trajectories. The fourth and fifth fault files share a preamble. Adjacent normal blocks and overlapping windows limit independence.

| Local file under results | Use |
|---|---|
| audit.json, run_manifest.json | Data checks, hashes and software versions |
| teacher_reproduction.csv | Course baseline replication |
| fig1_pca.png through fig6_channels.png | Report figures in order |
| hourly.csv | Hourly counts for the presentation |
| autoencoder/per_fault.csv, summary.csv | Primary counts, delays, Table I and Table II |
| autoencoder/variables.csv, seeds.csv | Channel rankings and seed sensitivity |
| autoencoder/retrospective.csv | Post hoc comparison using holdout information |
| autoencoder/protocol.json | Network settings, epochs, split and input hashes |

**Code map.** case_study.py audits the data and orchestrates the full run. run_experiment.py implements PCA, the demonstration, dynamic controls, noise tests and metrics. run_autoencoder.py implements reconstruction, pooling, benchmarking and attribution. verify.py checks the generated evidence.

**Data handling.** Keep all outputs, especially per-reading scores, on approved local storage. Do not commit datasets, course materials, access links, private paths, logs, model files or results directories. Only share approved code and non-identifying summaries.

**Attribution.** Course sources are the MFE411TC Case 4 TE_project five-fault subset and PCA demonstration. Background includes Downs and Vogel (1993), doi:10.1016/0098-1354(93)80018-I, Hinton and Salakhutdinov (2006), doi:10.1126/science.1127647 and Vanhatalo et al. (2017), doi:10.1016/j.chemolab.2017.05.016. The implementation uses NumPy, pandas, scikit-learn, Matplotlib and threadpoolctl. OpenAI ChatGPT (Codex) assisted with implementation, comparisons, interpretation and documentation.
