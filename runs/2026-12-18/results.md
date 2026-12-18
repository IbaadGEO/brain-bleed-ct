# Results

## Slices per split

| split | patients | slices | any | epidural | intraparenchymal | intraventricular | subarachnoid | subdural |
|---|---|---|---|---|---|---|---|---|
| train | 1400 | 56717 | 8457 | 332 | 2748 | 1814 | 2772 | 3968 |
| val | 300 | 12568 | 1799 | 71 | 490 | 402 | 590 | 762 |
| test | 300 | 12173 | 1854 | 42 | 681 | 535 | 781 | 769 |

## Brain window only (2 seeds)

| output | test positives | AUC mean ± sd | AUC 95% CI | log loss mean ± sd | log loss 95% CI | baseline log loss |
|---|---|---|---|---|---|---|
| any | 1854 | 0.962 ± 0.001 | 0.950–0.974 | 0.1565 ± 0.0038 | 0.1284–0.1903 | 0.4267 |
| epidural | 42 | 0.837 ± 0.011 | 0.564–0.960 | 0.0215 ± 0.0008 | 0.0087–0.0396 | 0.0236 |
| intraparenchymal | 681 | 0.979 ± 0.001 | 0.973–0.987 | 0.0677 ± 0.0011 | 0.0526–0.0828 | 0.2162 |
| intraventricular | 535 | 0.985 ± 0.001 | 0.977–0.989 | 0.0505 ± 0.0007 | 0.0401–0.0638 | 0.1824 |
| subarachnoid | 781 | 0.958 ± 0.000 | 0.945–0.970 | 0.1095 ± 0.0002 | 0.0856–0.1363 | 0.2406 |
| subdural | 769 | 0.931 ± 0.004 | 0.896–0.952 | 0.1312 ± 0.0065 | 0.1006–0.1750 | 0.2360 |

Weighted log loss (any counts double): 0.0991 ± 0.0021. Intervals: patient bootstrap (1000 draws) on seed 1, the median seed by mean AUC.

## Three windows (2 seeds)

| output | test positives | AUC mean ± sd | AUC 95% CI | log loss mean ± sd | log loss 95% CI | baseline log loss |
|---|---|---|---|---|---|---|
| any | 1854 | 0.966 ± 0.001 | 0.953–0.976 | 0.1474 ± 0.0021 | 0.1197–0.1809 | 0.4267 |
| epidural | 42 | 0.814 ± 0.014 | 0.453–0.971 | 0.0216 ± 0.0000 | 0.0080–0.0399 | 0.0236 |
| intraparenchymal | 681 | 0.979 ± 0.000 | 0.971–0.986 | 0.0675 ± 0.0005 | 0.0522–0.0852 | 0.2162 |
| intraventricular | 535 | 0.985 ± 0.000 | 0.976–0.991 | 0.0496 ± 0.0010 | 0.0379–0.0617 | 0.1824 |
| subarachnoid | 781 | 0.960 ± 0.001 | 0.949–0.971 | 0.1085 ± 0.0015 | 0.0843–0.1326 | 0.2406 |
| subdural | 769 | 0.940 ± 0.003 | 0.909–0.961 | 0.1240 ± 0.0027 | 0.0917–0.1649 | 0.2360 |

Weighted log loss (any counts double): 0.0951 ± 0.0007. Intervals: patient bootstrap (1000 draws) on seed 0, the median seed by mean AUC.
