# nfsim evaluation

Config digest `c801d88031bd`. Population prior trained on 30 subjects disjoint from both test cohorts. Wall time 3.3 min.

### Standard subjects (model family the optimizer was designed for)

60 subjects (46 learners), seeds [0, 1, 2]; mean with 95% subject-cluster bootstrap CI.

| policy | transfer gain (z, higher better) | true band distance (z, lower better) | probe band distance (z) | regret vs oracle (z) | regret, learners only (z) | fatigue-minutes | artifact rate | true shortcut fraction |
|---|---|---|---|---|---|---|---|---|
| fixed | 0.05 [0.01, 0.10] | 0.96 [0.91, 1.01] | 0.97 [0.92, 1.04] | 0.51 [0.42, 0.58] | 0.66 [0.61, 0.71] | 41.7 [39.5, 43.9] | 0.058 [0.053, 0.063] | 0.013 [0.008, 0.018] |
| auto70 | 0.13 [0.09, 0.17] | 0.83 [0.78, 0.90] | 0.86 [0.80, 0.92] | 0.38 [0.31, 0.45] | 0.50 [0.45, 0.55] | 39.7 [37.6, 41.9] | 0.058 [0.053, 0.064] | 0.015 [0.009, 0.021] |
| random | 0.30 [0.24, 0.36] | 0.62 [0.54, 0.71] | 0.65 [0.57, 0.74] | 0.17 [0.13, 0.21] | 0.22 [0.18, 0.27] | 30.2 [28.5, 32.0] | 0.060 [0.055, 0.065] | 0.023 [0.014, 0.032] |
| bo_flat | 0.28 [0.22, 0.34] | 0.66 [0.57, 0.75] | 0.69 [0.61, 0.79] | 0.21 [0.16, 0.25] | 0.27 [0.23, 0.31] | 28.6 [27.0, 30.4] | 0.061 [0.055, 0.067] | 0.021 [0.014, 0.030] |
| bo | 0.31 [0.24, 0.37] | 0.54 [0.45, 0.63] | 0.57 [0.49, 0.67] | 0.09 [0.06, 0.11] | 0.11 [0.09, 0.14] | 26.4 [24.9, 28.0] | 0.061 [0.055, 0.066] | 0.027 [0.017, 0.037] |
| oracle | 0.32 [0.25, 0.38] | 0.45 [0.36, 0.56] | 0.50 [0.41, 0.60] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 30.1 [28.2, 32.1] | 0.060 [0.055, 0.065] | 0.022 [0.014, 0.030] |

Paired reduction in true band distance (z); positive means the row policy ends closer to the band than the comparator:

| policy | vs auto70 | vs random |
|---|---|---|
| fixed | -0.12 [-0.15, -0.10] | -0.33 [-0.40, -0.27] |
| auto70 | n/a | -0.21 [-0.26, -0.16] |
| random | 0.21 [0.16, 0.26] | n/a |
| bo_flat | 0.17 [0.12, 0.23] | -0.04 [-0.08, 0.01] |
| bo | 0.29 [0.24, 0.35] | 0.08 [0.05, 0.12] |
| oracle | 0.38 [0.31, 0.45] | 0.17 [0.13, 0.21] |

### Robustness: structurally different subjects (`alt`), same optimizer and prior

30 subjects (23 learners), seeds [0, 1, 2]; mean with 95% subject-cluster bootstrap CI.

| policy | transfer gain (z, higher better) | true band distance (z, lower better) | probe band distance (z) | regret vs oracle (z) | regret, learners only (z) | fatigue-minutes | artifact rate | true shortcut fraction |
|---|---|---|---|---|---|---|---|---|
| fixed | 0.10 [0.03, 0.17] | 1.09 [1.01, 1.18] | 0.99 [0.92, 1.07] | 0.56 [0.43, 0.67] | 0.73 [0.67, 0.78] | 44.1 [41.2, 47.0] | 0.062 [0.057, 0.068] | 0.019 [0.012, 0.028] |
| auto70 | 0.21 [0.14, 0.29] | 0.93 [0.85, 1.03] | 0.85 [0.77, 0.94] | 0.40 [0.31, 0.48] | 0.52 [0.46, 0.58] | 41.0 [38.2, 43.7] | 0.063 [0.058, 0.069] | 0.026 [0.017, 0.037] |
| random | 0.34 [0.25, 0.43] | 0.73 [0.60, 0.87] | 0.67 [0.55, 0.81] | 0.20 [0.14, 0.26] | 0.26 [0.19, 0.33] | 31.8 [29.3, 34.4] | 0.065 [0.060, 0.070] | 0.040 [0.027, 0.056] |
| bo_flat | 0.32 [0.22, 0.40] | 0.78 [0.65, 0.92] | 0.71 [0.59, 0.85] | 0.25 [0.17, 0.33] | 0.33 [0.24, 0.41] | 32.4 [29.7, 35.2] | 0.066 [0.060, 0.072] | 0.039 [0.025, 0.054] |
| bo | 0.38 [0.29, 0.46] | 0.61 [0.47, 0.76] | 0.56 [0.43, 0.69] | 0.08 [0.04, 0.12] | 0.10 [0.05, 0.15] | 28.6 [26.4, 31.1] | 0.067 [0.061, 0.073] | 0.048 [0.032, 0.065] |
| oracle | 0.40 [0.31, 0.48] | 0.53 [0.38, 0.69] | 0.49 [0.36, 0.64] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 31.7 [28.7, 34.6] | 0.065 [0.060, 0.071] | 0.037 [0.025, 0.052] |

Paired reduction in true band distance (z); positive means the row policy ends closer to the band than the comparator:

| policy | vs auto70 | vs random |
|---|---|---|
| fixed | -0.16 [-0.20, -0.11] | -0.36 [-0.46, -0.26] |
| auto70 | n/a | -0.20 [-0.28, -0.13] |
| random | 0.20 [0.13, 0.28] | n/a |
| bo_flat | 0.15 [0.08, 0.22] | -0.05 [-0.13, 0.02] |
| bo | 0.32 [0.24, 0.40] | 0.12 [0.06, 0.18] |
| oracle | 0.40 [0.31, 0.49] | 0.20 [0.13, 0.26] |
