# Results

## Slices per split

| split | patients | slices | any | epidural | intraparenchymal | intraventricular | subarachnoid | subdural |
|---|---|---|---|---|---|---|---|---|
| train | 1400 | 56717 | 8457 | 332 | 2748 | 1814 | 2772 | 3968 |
| val | 300 | 12568 | 1799 | 71 | 490 | 402 | 590 | 762 |
| test | 75 | 2814 | 318 | 173 | 73 | 24 | 18 | 56 |

## Brain window only (2 seeds)

| output | test positives | AUC mean ± sd | AUC 95% CI | log loss mean ± sd | log loss 95% CI | baseline log loss |
|---|---|---|---|---|---|---|
| any | 318 | 0.960 ± 0.000 | 0.943–0.974 | 0.2269 ± 0.0030 | 0.2024–0.2584 | 0.3583 |
| epidural | 173 | 0.905 ± 0.016 | 0.860–0.926 | 0.2199 ± 0.0103 | 0.1281–0.3070 | 0.3216 |
| intraparenchymal | 73 | 0.949 ± 0.001 | 0.912–0.977 | 0.0848 ± 0.0021 | 0.0647–0.1097 | 0.1269 |
| intraventricular | 24 | 0.982 ± 0.011 | 0.941–0.999 | 0.0234 ± 0.0015 | 0.0159–0.0309 | 0.0616 |
| subarachnoid | 18 | 0.943 ± 0.008 | 0.889–0.969 | 0.1097 ± 0.0053 | 0.0830–0.1328 | 0.0691 |
| subdural | 56 | 0.935 ± 0.010 | 0.834–0.985 | 0.1670 ± 0.0106 | 0.1347–0.2181 | 0.1240 |

Weighted log loss (any counts double): 0.1512 ± 0.0002. Intervals: patient bootstrap (1000 draws) on seed 0, the median seed by mean AUC.

## Three windows (2 seeds)

| output | test positives | AUC mean ± sd | AUC 95% CI | log loss mean ± sd | log loss 95% CI | baseline log loss |
|---|---|---|---|---|---|---|
| any | 318 | 0.967 ± 0.003 | 0.956–0.979 | 0.1841 ± 0.0006 | 0.1603–0.2131 | 0.3583 |
| epidural | 173 | 0.941 ± 0.017 | 0.905–0.951 | 0.1932 ± 0.0057 | 0.1127–0.2738 | 0.3216 |
| intraparenchymal | 73 | 0.945 ± 0.001 | 0.900–0.973 | 0.0970 ± 0.0021 | 0.0725–0.1210 | 0.1269 |
| intraventricular | 24 | 0.989 ± 0.003 | 0.973–0.999 | 0.0230 ± 0.0022 | 0.0141–0.0313 | 0.0616 |
| subarachnoid | 18 | 0.940 ± 0.008 | 0.898–0.975 | 0.0977 ± 0.0176 | 0.0656–0.1077 | 0.0691 |
| subdural | 56 | 0.959 ± 0.001 | 0.872–0.990 | 0.1439 ± 0.0115 | 0.1074–0.2000 | 0.1240 |

Weighted log loss (any counts double): 0.1318 ± 0.0021. Intervals: patient bootstrap (1000 draws) on seed 0, the median seed by mean AUC.
