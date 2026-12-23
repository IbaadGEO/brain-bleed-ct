# Brain Bleed CT

<img src="docs/media/window.webp" width="100%" alt="An artificial head slice while the contrast window narrows from 2,000 to 80 Hounsfield units. At 2,000, blood and brain differ by 4 of 255 grey levels and the bleed can't be seen. At 80 they differ by 92 and a pale crescent appears on the left.">

This head is artificial, and there is a bleed in it the whole time. You can only see it once the contrast window is narrow enough, so I wanted to know how much the window matters to a model.

I trained a ResNet-50 to find bleeds on CT slices, and to name five types, once with a single window and once with three. Then I tested both on scans from a hospital in another country. Changing hospital did far more damage than changing the windows.

**[Move the window yourself](https://brain-bleed-basics.streamlit.app)**, or skip to [the other hospital](#the-other-hospital), [the windows](#one-window-or-three) or [running it](#run-it).

## The other hospital

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/promise-dark.svg">
  <img src="docs/media/promise-light.svg" width="100%" alt="For each ten-point band of predicted probability, the share of slices that really had a bleed. On RSNA test patients the share sits in or just below the predicted band. At the new hospital it is far lower: 13 of 79 slices scored 50 to 60%, 22 of 60 scored 60 to 70% and 26 of 60 scored 70 to 80% had a bleed.">
</picture>

Take the row where the model said 70 to 80%. Among the RSNA test patients, 110 of 153 of those slices had a bleed. At the new hospital it was 26 of 60. The counts are from the three-window model, seed 0.

AUC hides this completely. For any bleed, the three-window model scored 0.966 on RSNA and 0.967 on CT-ICH, because it still ranked the slices in the right order. Its percentages were what stopped being true. Weighted log loss rose from 0.0951 to 0.1318 with three windows and from 0.0991 to 0.1512 with one. For subarachnoid and subdural bleeds, even giving every slice the training average did better. I'd want to recalibrate the model before using its percentages on this dataset.

CT-ICH covers 75 patients with head injuries at Al Hilla Teaching Hospital in Iraq in 2018, labelled by two radiologists (Hssayeni et al., 2020). Of its 2,814 slices, 318 showed a bleed. I ran all four trained models on it with no retraining.

<details>
<summary>AUC for each bleed type at the new hospital</summary>

| Output | Positives | Three windows | Brain window only | Three windows on RSNA test |
|---|---|---|---|---|
| Any bleed | 318 | 0.967 ± 0.003 [0.956, 0.979] | 0.960 ± 0.000 [0.943, 0.974] | 0.966 |
| Epidural | 173 | 0.941 ± 0.017 [0.905, 0.951] | 0.905 ± 0.016 [0.860, 0.926] | 0.814 |
| Intraparenchymal | 73 | 0.945 ± 0.001 [0.900, 0.973] | 0.949 ± 0.001 [0.912, 0.977] | 0.979 |
| Intraventricular | 24 | 0.989 ± 0.003 [0.973, 0.999] | 0.982 ± 0.011 [0.941, 0.999] | 0.985 |
| Subarachnoid | 18 | 0.940 ± 0.008 [0.898, 0.975] | 0.943 ± 0.008 [0.889, 0.969] | 0.960 |
| Subdural | 56 | 0.959 ± 0.001 [0.872, 0.990] | 0.935 ± 0.010 [0.834, 0.985] | 0.940 |

Mean AUC ± standard deviation across two seeds, with 95% patient-bootstrap intervals. The mix of cases is different too: 173 epidural slices against 42 in the RSNA test set, but only 18 subarachnoid and 24 intraventricular. Counts and log losses are in the [CT-ICH results](runs/2026-12-18/ctich/results.md).

</details>

## One window or three

A CT scan runs from about −1,000 Hounsfield units (HU) for air to over 1,000 for bone. Fresh blood and brain tissue can be a few tens of HU apart. A ResNet-50 pretrained on colour photographs has three input channels, so I could copy the brain window into all three, or give it three windows of the same slice: brain (level 40, width 80), blood (80, 200) and soft tissue (40, 380).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/auc-dark.svg">
  <img src="docs/media/auc-light.svg" width="100%" alt="Dot chart of test AUC for the six outputs, three windows against the brain window only, with 95% patient-bootstrap intervals. The two sit almost on top of each other for every output. Epidural, with 42 positive slices, has by far the widest intervals, from about 0.45 to 0.97 with three windows.">
</picture>

Three windows helped a little. Weighted log loss fell from 0.0991 ± 0.0021 to 0.0951 ± 0.0007, and the largest AUC gain was for subdural bleeds, from 0.931 to 0.940. Epidural bleeds went the other way, on only 42 positive slices. The intervals overlap for all six outputs, so I'd need more evidence to say how consistently three windows would help.

At a threshold of 0.5, three windows caught 1,443 of the 1,854 positive slices and wrongly flagged 225 of the 10,319 clean ones. The brain window alone caught 1,431 and flagged 271.

<details>
<summary>AUC for each bleed type on the RSNA test patients</summary>

| Output | Test positives | Three windows | Brain window only |
|---|---|---|---|
| Any bleed | 1,854 | 0.966 ± 0.001 [0.953, 0.976] | 0.962 ± 0.001 [0.950, 0.974] |
| Epidural | 42 | 0.814 ± 0.014 [0.453, 0.971] | 0.837 ± 0.011 [0.564, 0.960] |
| Intraparenchymal | 681 | 0.979 ± 0.000 [0.971, 0.986] | 0.979 ± 0.001 [0.973, 0.987] |
| Intraventricular | 535 | 0.985 ± 0.000 [0.976, 0.991] | 0.985 ± 0.001 [0.977, 0.989] |
| Subarachnoid | 781 | 0.960 ± 0.001 [0.949, 0.971] | 0.958 ± 0.000 [0.945, 0.970] |
| Subdural | 769 | 0.940 ± 0.003 [0.909, 0.961] | 0.931 ± 0.004 [0.896, 0.952] |

Mean AUC ± standard deviation across two seeds. For the 95% intervals I took the weaker seed and resampled whole test patients 1,000 times. All six outputs beat a baseline that gives every slice the training average: for any bleed, log loss went from 0.427 to 0.147, but for epidural it barely moved, from 0.0236 to 0.0216. Counts and log losses are in the [full results](runs/2026-12-18/results.md).

</details>

<details>
<summary>Every threshold, ROC curves and calibration on RSNA</summary>

<img src="docs/media/threshold.webp" width="100%" alt="The threshold on the any-bleed probability sweeps from 0.05 to 0.95 and back. Curves show the share of bleeding slices caught and clean slices wrongly flagged for both inputs, and counts update beside them. At 0.5, three windows catch 1,443 of 1,854 bleeding slices and flag 225 of 10,319 clean ones; the brain window alone catches 1,431 and flags 271.">

<table>
<tr>
<td width="50%"><img src="runs/2026-12-18/roc_three.png" alt="ROC curves for the six outputs of the three-window model, seed 0. Intraventricular and intraparenchymal hug the top left; epidural is the lowest and steps sharply because it has few positives."><br><b>ROC curves.</b> Three windows, seed 0, on the test patients. Intraventricular and intraparenchymal bleeds are the easiest to separate. Epidural moves in big steps because each of its 42 positive slices shifts the curve.</td>
<td width="50%"><img src="runs/2026-12-18/calibration_any.png" alt="Calibration chart for any bleed: mean predicted probability against the observed rate in ten bins, for both inputs. Both lines follow the diagonal closely, dipping a little below it between 0.4 and 0.7."><br><b>Calibration of any bleed.</b> Mean predicted probability against the observed rate in ten bins, for the seed each table's intervals come from. Both inputs track the diagonal closely and run a little high between 0.4 and 0.7, where the model says "bleed" slightly more often than there is one.</td>
</tr>
</table>

</details>

## How I tested it

I picked 2,000 patients at random from the RSNA 2019 training set, which gave me 81,458 slices. The full set has 874,035 images from 25,312 examinations at Stanford, the Federal University of São Paulo and Thomas Jefferson University Hospital, labelled by more than 60 volunteer neuroradiologists (Flanders et al., 2020). About 85% of my slices had no bleed, so a model could be roughly 85% accurate by always saying no.

Neighbouring slices look almost the same. I split by `PatientID` and added a test that no patient appears in two sets.

| Split | How I used it |
|---|---|
| Training | 1,400 patients (56,717 slices). I trained both versions with seeds 0 and 1 using AdamW, a one-cycle learning rate, flips and small rotations. |
| Validation | 300 patients. For each run I kept the epoch with the lowest validation log loss. |
| Test | 300 patients (12,173 slices, including 1,854 with a bleed). I scored each model once after training. |

Each slice goes in at 256 × 256 and comes out as six separate probabilities: any bleed, plus epidural, intraparenchymal, intraventricular, subarachnoid and subdural. The competition's weighted log loss counts any bleed twice. I ran three epochs per seed, about an hour in total, and validation loss was still falling at the end of all four runs.

## Two ways to explore

[The basics page](https://brain-bleed-basics.streamlit.app) is for anyone new to CT or machine learning. You can move the contrast window, the alarm level and the percentages at the new hospital, all on an artificial head and totals from my test results.

`explorer.py` is the one I used to go back over the model's mistakes. Filter for missed bleeds or false alarms, then see the slice in all three windows next to the six probabilities and the radiologists' labels. It needs your own copy of the scans, because the licence restricts sharing them.

<details>
<summary><b>Sources and credits for each part</b></summary>

| Part | Status | Source |
|---|---|---|
| Head CT slices (DICOM) | Observed (clinical scans from three institutions) | Flanders et al. (2020) |
| Any-bleed and bleed-type labels for each slice | Reported (volunteer neuroradiologists) | Flanders et al. (2020) |
| Hounsfield units, windows and 256 × 256 resizing | Derived by this project | `kaggle/prepare_subset.py`, `bleedct/data.py` |
| 2,000-patient sample and 70/15/15 patient split | Chosen by this project (seed 0) | `kaggle/prepare_subset.py`, `bleedct/data.py` |
| Probabilities for each slice | Model output | this project |
| Log loss, AUC, weighted log loss and baselines | Computed against the radiologists' labels | `bleedct/metrics.py` |
| Confidence intervals | Estimated (patient bootstrap) | `bleedct/metrics.py` |
| Head in the opening animation | Artificial, drawn from typical CT values, no patient data | `basics/app.py`, `readme_figures.py` |
| External test scans (NIfTI) and slice labels | Observed (75 patients, one hospital in Iraq) and reported (two radiologists) | Hssayeni et al. (2020) |
| Conversion of the external scans to the same 256 × 256 Hounsfield-unit slices | Derived by this project | `prepare_ctich.py` |

All scans and labels are from the RSNA Intracranial Hemorrhage Detection dataset (RSNA, ASNR and MD.ai, 2019), used under its non-commercial licence. The external test scans and labels are from CT-ICH (Hssayeni, 2020) on PhysioNet, used under the PhysioNet Restricted Health Data License 1.5.0. None of the data, the converted subset or the trained weights is in this repository; see [DATA-LICENCES.md](DATA-LICENCES.md). README media are this project's own charts, diagrams and animations, exported as PNG, SVG and animated WebP. No figures or outputs from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The README figures embed Barlow Semi Condensed.

</details>

## Run it

To reproduce the comparison, start with the RSNA data on Kaggle. You can run the unit tests without downloading any scans.

[WALKTHROUGH.md](WALKTHROUGH.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Prepare, install, train, explore</b></summary>

### Prepare the data on Kaggle

1. Accept the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection.
2. On the competition page, start a new private notebook, paste in `kaggle/prepare_subset.py` and choose Save Version, then Save & Run All. It reads every scan header, picks 2,000 patients at random (seed 0) and converts their slices to 256 × 256 Hounsfield-unit arrays.
3. Download `subset.zip` from the notebook's Output tab and unzip it into `data/subset/`. Keep it private.

### Install

I used Python 3.13. Dependencies are pinned in `requirements.txt`. Training needs an NVIDIA GPU, so install the GPU build of PyTorch first:

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install -r requirements.txt
```

### Train and evaluate

```bash
.venv/Scripts/python -m pytest                                                       # 35 unit tests, no data needed
.venv/Scripts/python run_experiments.py --data data/subset --out runs/my_run --seeds 0 1 --epochs 3
.venv/Scripts/python summarize.py runs/my_run                                        # writes results.md and the charts
```

With `--seeds 0 1 --epochs 3` and the slices on a fast internal drive, the four runs took me about an hour on a single consumer GPU. The defaults are three seeds and six epochs. If you restart the job, it skips runs that already have test predictions.

I used `python progress.py runs/my_run 4` in a second terminal to check the current run and the estimated time left for all four.

### Explore the test patients

```bash
.venv/Scripts/streamlit run explorer.py
```

It reads `data/subset` and the newest folder in `runs/`. Pass `-- DATA_DIR RUN_DIR` to choose others.

### Test on scans from another hospital

CT-ICH needs a free PhysioNet account and a signed data use agreement at physionet.org/content/ct-ich/. Unzip the download anywhere outside the repository, then:

```bash
.venv/Scripts/python prepare_ctich.py CT_ICH_DIR data/ctich         # same 256 × 256 Hounsfield-unit slices as the RSNA subset
.venv/Scripts/python external_test.py runs/my_run data/ctich ctich   # every trained model, no retraining
.venv/Scripts/python summarize.py runs/my_run/ctich
```

### Code layout

| Path | Role |
|---|---|
| `kaggle/prepare_subset.py` | runs on Kaggle: label pivot, header read, patient sample, conversion to Hounsfield units |
| `bleedct/data.py` | label pivot, Hounsfield units, contrast windows, the two input modes, patient split |
| `bleedct/dataset.py` | slice index and the PyTorch dataset with light augmentation |
| `bleedct/model.py`, `bleedct/train.py` | ResNet-50 with six outputs, mixed-precision training, best epoch by validation log loss |
| `bleedct/metrics.py` | log loss and AUC for each output, weighted log loss, prevalence baseline, patient bootstrap |
| `bleedct/plots.py`, `observatory.mplstyle` | results charts and their style |
| `prepare_ctich.py`, `external_test.py` | conversion of the CT-ICH scans, and scoring trained models on them |
| `run_experiments.py`, `summarize.py`, `progress.py`, `explorer.py` | entry points |
| `readme_figures.py` | the opening animation, the calibration chart and the AUC chart |
| `basics/app.py`, `basics/build_tables.py` | the public beginner page, and the totals it reads (`python basics/build_tables.py runs/my_run`) |

### Limitations

- I sampled 2,000 patients from RSNA. The small number of epidural cases makes that estimate particularly uncertain.
- Two seeds give me very little information about variation between runs. I also stopped after three epochs while validation loss was still falling.
- The model sees each slice in isolation. A radiologist can follow a bleed through neighbouring slices.
- The external test covers 75 patients at one additional hospital. I can't assume the same ranking or calibration elsewhere.

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and torchvision 0.29 for the ImageNet-pretrained ResNet-50, with mixed precision.
- Data: pydicom 3.0 reads the DICOM headers and pixels on Kaggle; nibabel 5.5 reads the CT-ICH NIfTI scans; NumPy and pandas handle the arrays and labels.
- Evaluation and plots: scikit-learn for AUC and the patient split, project-specific log loss and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer and beginner page: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts; Altair charts on the beginner page.
- README graphics: `readme_figures.py` draws the calibration and AUC charts as SVG and the opening animation with Pillow; the threshold animation uses matplotlib.
- Tests: 35 pytest tests on small synthetic scans, covering the label pivot, Hounsfield units, windows, the patient split, metrics, training, the results summary, the progress bar, the explorer and the beginner page.

</details>

<details>
<summary><b>References</b></summary>

**Research papers**

- Flanders, A.E., Prevedello, L.M., Shih, G., Halabi, S.S., Kalpathy-Cramer, J., Ball, R., Mongan, J.T., Stein, A., Kitamura, F.C., Lungren, M.P., Choudhary, G., Cala, L., Coelho, L., Mogensen, M., Morón, F., Miller, E., Ikuta, I., Zohrabian, V., McDonnell, O., Lincoln, C., Shah, L., Joyner, D., Agarwal, A., Lee, R.K. and Nath, J. (2020) 'Construction of a machine learning dataset through collaboration: the RSNA 2019 Brain CT Hemorrhage Challenge', *Radiology: Artificial Intelligence*, 2(3), e190211. doi:10.1148/ryai.2020190211.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016) 'Deep residual learning for image recognition', *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778. doi:10.1109/CVPR.2016.90.
- Hssayeni, M.D., Croock, M.S., Salman, A.D., Al-khafaji, H.F., Yahya, Z.A. and Ghoraani, B. (2020) 'Intracranial hemorrhage segmentation using a deep convolutional model', *Data*, 5(1), 14. doi:10.3390/data5010014.

**Data**

- RSNA, ASNR and MD.ai (2019) *RSNA Intracranial Hemorrhage Detection*. Kaggle. kaggle.com/c/rsna-intracranial-hemorrhage-detection.
- Hssayeni, M. (2020) *Computed Tomography Images for Intracranial Hemorrhage Detection and Segmentation* (version 1.3.1). PhysioNet. doi:10.13026/4nae-zg36.
- Goldberger, A.L., Amaral, L.A.N., Glass, L., Hausdorff, J.M., Ivanov, P.Ch., Mark, R.G., Mietus, J.E., Moody, G.B., Peng, C.-K. and Stanley, H.E. (2000) 'PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals', *Circulation*, 101(23), pp. e215–e220. doi:10.1161/01.CIR.101.23.e215.

**Software**

- Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. arXiv:1912.01703, doi:10.48550/arXiv.1912.01703.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12(85), pp. 2825–2830.

Accessed 18th of December 2026.

</details>

## Notices

This is a learning project. The RSNA and CT-ICH licences forbid sharing their data, so no scans appear here. Every number and chart traces to the code and outputs in this repository.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The RSNA scans and labels stay under the dataset's non-commercial licence, and the CT-ICH scans and labels under the PhysioNet Restricted Health Data License 1.5.0. Neither is included; see [DATA-LICENCES.md](DATA-LICENCES.md). Charts in `runs/` and graphics in `docs/media/` are this project's own and show no scan pixels.
