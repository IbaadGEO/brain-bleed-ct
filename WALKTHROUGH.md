# Walkthrough

This follows one slice from the Kaggle download to a number in the results table.

## 1. Labels

The label file has one row per slice and bleed type, with IDs like `ID_63eb1e259_epidural`. Some rows appear twice. `pivot_labels` splits off the type, drops the repeats and turns the file into one row per slice with six 0/1 columns. Without dropping the repeats, pandas refuses to pivot.

## 2. Hounsfield units

Raw CT pixel values depend on the scanner. Multiplying by `RescaleSlope` and adding `RescaleIntercept` gives Hounsfield units (HU), where water is 0 and air is about -1000, so every scan uses the same scale. A few scans store unsigned pixels with an intercept near 0, which makes air wrap round to a bright value; `fix_pixel_repr` unwraps those first. Values are clipped to -1024 to 3071 HU and the slice is shrunk from 512 to 256 pixels across.

## 3. Windows

A window maps a range of HU onto black to white and clips everything outside it. Fresh blood sits at roughly 50 to 90 HU, close to brain tissue, so the narrow brain window (level 40, width 80) makes it stand out. The blood window (80, 200) and soft-tissue window (40, 380) show more of the range. In the `three` mode the three windows become the three colour channels. In the `brain` mode the brain window is copied into all three, so both modes feed the same pretrained network.

## 4. Splitting by patient

Every scan file stores a PatientID. `patient_split` assigns whole patients to training (70%), validation (15%) or test (15%) and checks that no patient appears twice. Splitting slices at random instead would put near-identical neighbouring slices on both sides and make the test score meaningless.

## 5. Training

The network is a ResNet-50 pretrained on ImageNet, with its last layer swapped for six outputs. Each output goes through its own sigmoid and binary cross-entropy, because one slice can show several bleed types at once; a softmax would force them to compete. Training uses flips and small rotations, mixed precision on the GPU, and keeps the epoch with the lowest validation log loss.

## 6. Scoring

After training, each saved model scores the test patients once. For each output, `per_output` reports log loss and AUC. `prevalence_baseline` gives the log loss of always guessing how common that output was in training. `patient_bootstrap` resamples whole test patients 1,000 times to get 95% intervals. AUC is left undefined when a resample has no positive slices for an output, and those draws are counted.

## 7. Comparing the two modes

`run_experiments.py` trains both modes on the same split, with seeds 0, 1 and 2 by default (the published results used seeds 0 and 1 to save time). `summarize.py` reports the mean ± sd over seeds. It takes intervals from the median seed, or the weaker one when there are only two, so they don't flatter the best run, and draws the AUC, ROC and calibration charts.
