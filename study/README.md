# Chronological EEG recalibration on two Graz cohorts

The selected classical decoder beat the adaptive four-qubit projected circuit on participant-average calibration AUC for all nine participants in each cohort. The study covered all 45 planned transitions. The comparison concerns offline left versus right motor-imagery decoding from a returning participant. Each new session starts with the same historical recording.

| Development cohort | People | Transitions | Projected AUC | Classical AUC | Mean paired difference (95% paired t interval) | Median paired difference |
|---|---:|---:|---:|---:|---|---:|
| IV-2a | 9 | 9 | 0.6115 | 0.8018 | −0.1903 (−0.2370 to −0.1436) | −0.1946 |
| IV-2b | 9 | 36 | 0.5495 | 0.7387 | −0.1892 (−0.2554 to −0.1229) | −0.2008 |

Both upper confidence limits fall below zero and the prespecified +0.03 threshold. A tangent-space RBF SVM on the full covariance features won selection in every IV-2a fold. Filter-bank CSP with shrinkage LDA won every IV-2b fold. Each choice, including its settings, used only the other eight people in the same dataset. No observation from OpenBMI entered the experiment. The development outcome ended escalation to finite-shot tests and independent confirmation under the study decision rule.

### Early calibration and sustained attainment

| Cohort and target | Balanced accuracy at 4 labels, projected / classical | At 8 labels | At 32 labels |
|---|---:|---:|---:|
| IV-2a | 61.1% / 78.8% | 62.0% / 79.0% | 61.3% / 81.2% |
| IV-2b, all four sessions | 53.5% / 72.3% | 53.9% / 74.1% | 56.5% / 74.4% |
| IV-2b, screening session 2 | 52.9% / 65.9% | 52.4% / 68.1% | 54.1% / 68.5% |
| IV-2b, feedback sessions 3 to 5 | 53.7% / 74.5% | 54.4% / 76.1% | 57.3% / 76.3% |

Attainment requires balanced accuracy of at least 75% at the given budget and every larger tested budget. Positive label savings favor the projected circuit. Non-attainment is recorded as `>32`.

| Unit | Both attain | Projected only | Classical only | Neither | Savings among joint attainers |
|---|---:|---:|---:|---:|---|
| IV-2a, returning sessions or people | 2 | 0 | 3 | 4 | 0 and −4 labels |
| IV-2b, returning sessions | 1 | 0 | 21 | 14 | −32 labels |
| IV-2b, participant-average curves | 0 | 0 | 4 | 5 | No joint attainers |

![Mean balanced accuracy across the five tested budgets](development/calibration-curves.png)

![Individual and mean paired effects in AUC percentage points](development/participant-effects.png)

The dotted curve reference marks 75%. The paired-effect diamonds show the mean with its 95% participant t interval. The solid vertical line marks zero, and the dashed vertical line marks +3 percentage points. Each feedback curve gives equal weight to each person after averaging that person's three feedback sessions. Session counts describe repeated opportunities for calibration. Statistical intervals use nine people per dataset.

### What explains the gap?

The adaptive RBF using exactly the same four compressed inputs outperformed the projected model by 0.1249 AUC on IV-2a and 0.1294 on IV-2b when each family was tuned independently. These deficits account descriptively for about 66% and 68% of the 0.19 gap to the best classical decoder. At the projected model's own bandwidth multiplier, classifier penalty and target weight, RBF still led by 0.1222 and 0.1054. Compression alone therefore cannot explain the loss.

Holding classifier settings fixed, updating the circuit added just 0.0057 and 0.0030 AUC over a classifier refit, and 0.0103 and 0.0112 over a frozen source model. With other settings held fixed, entanglers changed AUC by −0.0014 and −0.0195. The product-state calculation and the explicitly simulated no-entangler circuit agreed on all 946,080 paired decisions. Real-data observable and kernel errors were below 3 × 10⁻¹⁵. Individual mechanism contrasts and their unadjusted descriptive intervals are in the controls table.

The earlier environment chose different signs for some PCA axes. A source-only reconstruction of its sign rule reduced disagreements with archived default projected predictions from 6,437 to 1 out of 26,280. As an exploratory sensitivity check, we retuned the projected circuit under those signs on all folds and all three seeds, keeping the primary selected classical comparators fixed. Its paired deficits were 0.2024 AUC on IV-2a and 0.1898 on IV-2b. Classical won all nine comparisons in each cohort under both conventions. This is evidence about the tested circuit and optimizer on these recordings.

### Data audit

The input was the previously downloaded Graz BNCI MATLAB release. SHA-256 values for all 36 raw recordings matched the previous run manifests. The installed MOABB loader read the same files through its native dataset entry points, substituting only the cache path. Every retained epoch, channel, event sample and class matched the direct native export. MATLAB trial positions are one-based starts. The IV-2a cue follows at +2 seconds. Both IV-2b screening and feedback use +3 seconds, as shown separately in Figure 3 of the original IV-2b protocol. Filtering starts at the cue. Covariances use [0.5, 3.5) seconds after it. All three EOG channels and the stimulus channel were excluded.

Native `data.y` codes 1 and 2 correspond to left and right. We independently downloaded the organizers' competition answer archives and matched every evaluation-file label in order before hand selection, including all 2,592 IV-2a codes and 2,840 IV-2b codes. All finite native task trials were retained, including flagged trials. Four IV-2b session counts depart from the nominal design. B04 and B05 each have 140 trials in session 2, B08 has 160 in session 1, and B02 has 120 in session 4. Counts, timestamps and immutable suffix IDs for each session are in the audits. The released prediction files contain class decisions and identifiers. Raw EEG remains with the data provider.

Data credit goes to the Graz University of Technology BCI group and the investigators named in the original protocols, including C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl and G. Pfurtscheller. See the [IV-2a protocol](https://www.bbci.de/competition/iv/desc_2a.pdf), [IV-2b protocol](https://www.bbci.de/competition/iv/desc_2b.pdf), [BNCI data release](https://bnci-horizon-2020.eu/database/data-sets) and [organizer answer archives](https://www.bbci.de/competition/iv/results/#labels).

Original recording studies include M. Naeem et al., “Seperability of four-class motor imagery data using independent components,” Journal of Neural Engineering 3, 208–216 (2006), and R. Leeb et al., “Brain-computer communication: motivation, aim, and impact of exploring a virtual apartment,” IEEE Transactions on Neural Systems and Rehabilitation Engineering 15, 473–482 (2007).

### Design and computational record

The grid and participant-one checkpoint were archived before the expanded benchmark. Each budget starts from the same source parameters, uses exactly the first 0, 4, 8, 16 or 32 target labels, and tests on trial 33 onward. Kernel adaptation uses a balanced 32-trial source replay subset for its objective and all source trials for its weighted classifier fit. When the prefix contains fewer than two examples of either class, the representation stays frozen and the classifier still receives the observed prefix. Prefix-derived alignment and domain weights use only permitted observations. The hidden-label challenge inverts every unavailable label at each budget and compares predictions and fitted-parameter hashes.

Kernel families had 12 settings each except the frozen model, which had four distinct settings. The full tangent classifier and published centering method had 12 each. Shrinkage alignment had 24. FBCSP had 12 on IV-2a and six distinct settings on the three-channel IV-2b. All configurations were evaluated on all participants. Source preprocessing was cached per person, domain alignment per prefix, and identical source representation fits across transitions and target weights. Seeds 0, 1 and 2 were run separately for stochastic models. Deterministic classical fits share the same result for all three seed slots. Exact kernel representations are shared across the two SVM penalties. The 5,724 primary jobs completed with zero recorded failures. Job-level resource records store seconds, optimizer calls, class counts and update reasons.

The published alignment comparator used pyRiemann 0.12's `TLCenter(metric="riemann")` per band. It fits the source-domain center on source trials, and the target-domain center on the permitted prefix. At zero labels it applies the source center. Source tangent scaling stays frozen. The installed module's hash matched its distribution RECORD. See [Zanini et al.](https://doi.org/10.1109/TBME.2017.2742541) and [implementation documentation](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.transfer.TLCenter.html).

Seed means are taken within transitions, then transitions are averaged within each participant. AUC is the trapezoidal integral over linear label budgets divided by 32. We report a two-sided paired t interval, a 10,000-resample participant bootstrap, and leave-one-person-out sensitivity. Each participant has one paired effect per dataset. These intervals describe the nine development participants under the fitted selection rule. The outer folds use overlapping training cohorts. Independent confirmation would require a new cohort.

### Reproduction

From the repository root, with the packages in `study/environment.txt` installed, rebuild the tables and figures from the published predictions using one command.

```sh
PYTHONPATH=src python scripts/study/rebuild.py
```

The experiment used Python 3.11.18 on macOS arm64. For a raw-data reproduction in a clean checkout, run the following commands. `prepare.py` retrieves missing native MATLAB files from the BNCI release. Use a clean output cache when changing code, configuration, raw data or numerical environment.

```sh
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/study/prepare.py --raw data/raw --workers 3
python scripts/study/benchmark.py --workers 8
python scripts/study/benchmark.py --challenge
python scripts/study/pack.py
python scripts/study/numerics.py
python scripts/study/report.py
python scripts/study/sign_sensitivity.py --fit --workers 8
python scripts/study/rebuild.py
```

To regenerate archive-specific comparison counts, pass the optional `--prior-archives` directory to `pack.py` and `numerics.py`. The full primary fit and report work without the historical archives. To independently fetch and compare the organizer keys with native recordings, run `python scripts/study/release_check.py --raw data/raw`.

The base commits `9d111d1` on GitHub and `898af24` in the historical local checkout have the identical Git tree `75471872f516d9daf14d734a6d9841a2d6f97a57`. We used the historical source-only feature-cache change. We independently reconstructed all 4,500 scores from the clean seed-0 archives and checked their IDs and labels against native files. For matching settings in the new study, 964 archived budget prediction vectors were identical and reused. New computations supply the other 1,061 overlapping vectors. Historical runs with a dirty code provenance were excluded from the primary estimates. Earlier exploratory shot outputs were outside the continuation gate.

### Inspect the evidence

- [Participant-level paired effects](development/tables/participant_effects.csv), [per-budget scores](development/tables/budget_pairs.csv), [sustained budgets for individual sessions and people](development/tables/attainment.csv)
- [Fold membership and selected settings](development/tables/folds.csv), [all candidate validation scores](development/tables/inner_scores.csv), [ablation contrasts](development/tables/controls.csv), [all selected families by transition](development/tables/method_transitions.csv)
- [Summary and robustness intervals](development/tables/summary.json), [PCA sensitivity](development/tables/legacy_sign_summary.json), [compute totals](development/tables/compute.csv)
- [Checkpoint](checkpoint/verification.json), [raw and timing audits](development/audits), [evaluation label cross-check](development/release_verification.json), [circuit and implementation checks](development/numerics.json), [hidden-label challenge](isolation.json)
- [Packed predictions for every candidate](development/predictions), [hash manifest](development/prediction_manifest.json), [archived-run verification](development/archive_verification.json)

Each compressed JSONL file covers one target session. Each budget stores a hex-encoded, big-endian bit-packed decision vector followed by a fitted-state hash. Read the first `n` bits in the order of the corresponding audit's `trial_ids[32:]`. The report checks SHA-256, length, padding, seed and grid coverage, then independently recomputes the two class recalls and their mean.
