# QENet executed experiments

This package contains the recovered original experiment and the additional runs used in Tables 20–28 and Figures 41–45. All scheduling, runtime and energy outcomes are simulations. The new timing measurements are local CPU wall-clock measurements of the Python simulator loop. Neither cohort is a physical cloud deployment.

## Run the checks

Use Python 3.12 on Linux, from the extracted QENet_Execution directory. The fitting scripts use Linux process forking for independent workers. Install the pinned dependencies:

```sh
python -m pip install -r work/package/QENet_Study/requirements.txt
python work/package/QENet_Study/verify_experiment.py
python work/extension/run_extension.py
python work/extension/weight_sweep.py
python work/extension/additional_sweeps.py
python work/extension/verify_online.py
python work/extension/analyze_extension.py
```

The included fit checkpoints and completed CSVs are reused. The two verification scripts still check accounting, shared workloads and online trajectories. The final command recalculates statistics and plots from the included raw records. Host-specific training and timing durations can change across executions. Exact estimator versions are pinned because pickle model loading depends on the software version. Load pickle files only from a trusted copy.

For a fresh extension run, use a separate copy with an empty work/extension/results directory, retaining the original work/package/QENet_Study/results directory and previous_model.pkl. Run the five extension scripts above in order. run_extension.py refits missing models and runs missing simulation cohorts; weight_sweep.py evaluates validation settings; additional_sweeps.py adds optimizer and resource conditions; verify_online.py checks lazy prediction; analyze_extension.py calculates tables and plots. Allow substantial CPU time for fresh fitting. Do not replace the preserved records when comparing a fresh execution.

## Cohorts and interpretation

- Original principal records: seeds 31–40, 18 configurations per seed and 14 implementations/variants, 2,520 runs. Original CSVs, figures and model files are retained under work/package/QENet_Study. Tables 7–14 remain historical ten-seed results. Other original cohorts include stress, public-request-conditioned arrivals, larger VM pools and retraining.
- Extended principal records: seeds 31–50 with the same 18 configurations (4/8/16 VMs, pressure 0.5/1/1.5, mixed/memory task families). The 14 archived implementations are extended to 20 seeds, and Direct157Joint adds 360 runs. The combined record has 5,400 runs, including 2,880 new runs. Seven declared implementations form the main rank comparison; internal ablations and the historical normalization anchor remain separately identifiable.
- Matched prediction: seeds 17–36, two 157-parameter, 5–12–6–1 tanh networks. Inputs, data, Adam settings, validation stopping rule and capacity are shared; targets and analytical reconstruction differ. Five archived residual checkpoints are reused. Training size and width each use five common seeds 17–21; optimizer alternatives add 20 fresh fits. Across the extension there are 80 unique fit configurations/checkpoints, of which 75 are newly fitted and five archived.
- Isolated service noise: seeds 301–310, two arrival families, four log-noise SDs and seven methods: 560 runs. Tasks, resources and standardized noise draws match within a seed/family.
- Runtime coefficient and power sensitivity: seeds 401–410, 13 conditions and seven methods: 910 runs. Three observed-resource conditions add 210 runs. These are analytical sensitivity experiments, not measured interference, thermal or power-state calibration.
- Per-arrival timing: seeds 501–505, 8/16/32/64 candidate VMs, four methods: 80 timing runs of 300 tasks. The lazy neural estimator evaluates the current task only. Timing includes inference, placement, Python reservation/event work and metric accumulation; it excludes provisioning, network/control latency and physical task execution. All 60 neural cases have identical VM assignment sequences and matching execution trajectories against precomputed predictions.
- Expanded validation: 80 weight combinations, each on the original 36 selection scenarios, giving 2,880 validation-only runs. Original settings are reproduced; the expanded minimum is NOT substituted into the test comparisons. The original (1.5, 0.5, 0.5) weights remain frozen.

There are 7,520 newly executed scheduling/validation/timing runs, excluding auxiliary verification executions. Counts of scenarios, tasks, candidate pairs and fits are not interchangeable independent sample sizes. The principal inferential sample is 20 workload-seed averages; prediction fitting has 20 paired initializations on fixed datasets.

## Statistical records

paired_20_seed_statistics.csv contains QENet-minus-comparator differences across 20 complete seed aggregates, two-sided t and Wilcoxon tests, effect sizes, 50,000-resample seed bootstrap intervals and leave-one-seed-out means. Holm correction covers 14 outcome/comparator pairs separately for the t and Wilcoxon families. The intervals are pointwise, not simultaneous confidence bands.

summary.json and nemenyi.csv contain seven-method Friedman tests with a separate two-outcome Holm family, and Nemenyi simultaneous comparisons over all 21 pairs per outcome. The matched predictor MAPE tests have a separate two-split Holm family. The initialization standard-deviation ratios have paired bootstrap intervals; the test-split interval includes one. A normal paired-difference t-design calculation reports minimum standardized effects for 80% power at alpha 0.05 and 0.05/14; it is not retrospective observed power. Sensitivity intervals are exploratory and separate from primary multiplicity control.

The statistical RNG seed is 7342026. Main data seeds are 11 (training), 12 (validation), 13 (test) and 14 (shifted descriptors). All data-size comparisons use prefixes of the fixed training stream, with scaling fitted only to that fitting subset. No held-out outcome selects a new policy or architecture.

QENet's mean test MAPE is 0.3758% versus 0.7903% for the equal-capacity direct predictor. Its mean scheduling-response difference against that predictor is approximately 0.0182 s; the simultaneous rank analysis does not establish that small margin as a significant advantage. Prediction approximation and scheduling value must be interpreted separately.

## Files and provenance

- work/package/QENet_Study: original numerical code, raw records, model checkpoints, figures and public Azure request subsets, with source hashes and original CC BY license in data/. Those traces condition arrivals/descriptors; they are not measured VM runtime or energy observations. The original source's PreviousQENet identifier is an internal direct MLP anchor, not a published prior method. DirectMLPJoint is the same 737-parameter direct predictor with QENet's full placement objective.
- work/extension: executed code, raw and derived CSVs, all fitted models/checkpoints, plots (PNG and SVG), logs, host environment, hashes and trajectory checks. summary.json records the exact comparison families and cohort inventory.
- SHA256SUMS.json: SHA-256 digest of every included file except this manifest.

The historical inference_ms_task metadata in original scheduling CSVs is retained for archival continuity and is not used as verified per-arrival timing for overridden estimators. That field is omitted from extension run CSVs. Use online_timing.csv and online_timing_summary.csv for the new measured simulator-loop costs. Original warmed batch timing is a separate measurement.

Public search records document attempts to locate verified author implementations of EETS, EcoTaskSched, RL-MOTS and predictive graph scheduling. They do not prove that no implementation exists. No generic surrogate is relabeled as one of these recent methods. Matched external-method execution, a physical cloud testbed and cross-hardware validation remain outside this package. The authors will enter their public availability statement/repository URL and ORCID identifiers manually in the submission documents.
