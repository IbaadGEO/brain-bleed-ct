<div align="center">

# Brain bleed CT

**A ResNet-50 detecting intracranial haemorrhage and five subtypes on head CT slices, tested on 300 unseen patients and at a second hospital**

[![Live page](https://img.shields.io/badge/live_page-brain--bleed--basics.streamlit.app-56c7b8?style=flat-square)](https://brain-bleed-basics.streamlit.app) ![Data: RSNA and CT-ICH](https://img.shields.io/badge/data-RSNA_%7C_CT--ICH-2f9e44?style=flat-square) [![Code: MIT](https://img.shields.io/badge/code-MIT-868e96?style=flat-square)](LICENSE)

<img src="docs/media/window.webp" width="100%" alt="Artificial head slice as the contrast window narrows from 2,000 to 80 Hounsfield units. The difference between blood and brain rises from 4 to 92 of 255 grey levels, and a crescent-shaped bleed becomes visible on the left.">

<sub>Effect of the contrast window on an artificial head slice. Blood and brain differ by 4 of 255 grey levels at a width of 2,000 HU and by 92 at a width of 80 HU.</sub>

| **81,458** | **2,000** | **0.966** | **0.967** |
|:---:|:---:|:---:|:---:|
| CT slices | patients | AUC, RSNA test patients | AUC, second hospital |

**[Open the live page](https://brain-bleed-basics.streamlit.app)** · [Contrast windows](#contrast-windows) · [Second hospital](#second-hospital) · [Method](#method) · [Limitations](#limitations) · [References](#references)

<sub>By [Ibaad Sidik](https://github.com/IbaadGEO)</sub>

</div>

Fresh blood and brain tissue can differ by only a few tens of Hounsfield units (HU), so CT slices are viewed through narrow contrast windows. I compared a ResNet-50 (He et al., 2016) given one window with the same network given three, using 2,000 patients from the RSNA 2019 dataset (Flanders et al., 2020). Both were then tested without retraining on CT-ICH, a dataset from a hospital in Iraq (Hssayeni et al., 2020).

## Main results

- Three windows gave a slightly lower weighted log loss than the brain window alone (0.0951 against 0.0991). The AUC intervals overlap for all six outputs.
- At the second hospital, AUC for any bleed was unchanged (0.967 against 0.966).
- The predicted probabilities were too high there. Of slices scored between 70% and 80%, 43% had a bleed, against 72% of RSNA test slices.
- Weighted log loss at the second hospital rose to 0.1318 with three windows and 0.1512 with one.
- Epidural bleeds had the lowest AUC on RSNA (0.814 with three windows), with a wide interval from only 42 positive slices.

## Contrast windows

The network has three input channels. In one version the brain window (level 40, width 80 HU) was copied into all three. In the other, the channels held the brain, blood (80, 200) and soft tissue (40, 380) windows of the same slice.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/auc-dark.svg">
  <img src="docs/media/auc-light.svg" width="100%" alt="Test AUC for six outputs with 95% patient-bootstrap intervals, three windows against the brain window only. The two are nearly identical for every output. The epidural interval is the widest, from about 0.45 to 0.97 with three windows.">
</picture>

| Output | Test positives | Three windows | Brain window only |
|---|---:|---|---|
| Any bleed | 1,854 | 0.966 ± 0.001 [0.953, 0.976] | 0.962 ± 0.001 [0.950, 0.974] |
| Epidural | 42 | 0.814 ± 0.014 [0.453, 0.971] | 0.837 ± 0.011 [0.564, 0.960] |
| Intraparenchymal | 681 | 0.979 ± 0.000 [0.971, 0.986] | 0.979 ± 0.001 [0.973, 0.987] |
| Intraventricular | 535 | 0.985 ± 0.000 [0.976, 0.991] | 0.985 ± 0.001 [0.977, 0.989] |
| Subarachnoid | 781 | 0.960 ± 0.001 [0.949, 0.971] | 0.958 ± 0.000 [0.945, 0.970] |
| Subdural | 769 | 0.940 ± 0.003 [0.909, 0.961] | 0.931 ± 0.004 [0.896, 0.952] |

<sub>AUC on 300 RSNA test patients: mean ± standard deviation over two seeds, with the 95% interval from resampling patients 1,000 times in the weaker seed.</sub>

Weighted log loss was 0.0951 ± 0.0007 with three windows and 0.0991 ± 0.0021 with one. The largest AUC gain was for subdural bleeds (0.931 to 0.940). All six outputs had a lower log loss than a baseline that assigns every slice the training average, although the margin for epidural bleeds was small (0.0216 against 0.0236).

At a threshold of 0.5, three windows detected 1,443 of 1,854 slices with a bleed and gave 225 false alarms on 10,319 slices without one. The brain window alone detected 1,431 and gave 271 false alarms. Counts and log losses are in the [full results](runs/2026-12-18/results.md).

<details>
<summary>Threshold sweep, ROC curves and calibration on RSNA</summary>

<img src="docs/media/threshold.webp" width="100%" alt="Detection rate and false alarm rate for both inputs as the threshold moves from 0.05 to 0.95. At 0.5, three windows detect 1,443 of 1,854 slices with a bleed and flag 225 of 10,319 without. The brain window alone detects 1,431 and flags 271.">

<table>
<tr>
<td width="50%"><img src="runs/2026-12-18/roc_three.png" alt="ROC curves for the six outputs of the three-window model, seed 0. Intraventricular and intraparenchymal are highest, epidural is lowest."><br><b>ROC curves.</b> Three windows, seed 0. The steps in the epidural curve come from its 42 positive slices.</td>
<td width="50%"><img src="runs/2026-12-18/calibration_any.png" alt="Mean predicted probability against the observed rate of any bleed in ten bins, for both inputs. Both follow the diagonal and fall slightly below it between 0.4 and 0.7."><br><b>Calibration, any bleed.</b> Predicted probability against the observed rate. Both inputs are slightly too high between 0.4 and 0.7.</td>
</tr>
</table>

</details>

## Second hospital

CT-ICH contains 75 patients with head injuries, scanned at Al Hilla Teaching Hospital in Iraq in 2018 and labelled by two radiologists (Hssayeni et al., 2020). Of its 2,814 slices, 318 have a bleed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/promise-dark.svg">
  <img src="docs/media/promise-light.svg" width="100%" alt="Observed share of slices with a bleed in each ten-point band of predicted probability. RSNA test slices are in or slightly below the predicted band. CT-ICH slices are far below it: 13 of 79 at 50 to 60%, 22 of 60 at 60 to 70% and 26 of 60 at 70 to 80%.">
</picture>

<sub>Three windows, seed 0.</sub>

The models still ranked slices well, which is why AUC did not fall. The probabilities were no longer calibrated: in the 70 to 80% band, 26 of 60 CT-ICH slices had a bleed, against 110 of 153 in RSNA. For subarachnoid and subdural bleeds, log loss was worse than assigning every slice the training average. The probabilities would need recalibration on data from this hospital.

<details>
<summary>AUC by bleed type at the second hospital</summary>

| Output | Positives | Three windows | Brain window only | Three windows on RSNA test |
|---|---:|---|---|---|
| Any bleed | 318 | 0.967 ± 0.003 [0.956, 0.979] | 0.960 ± 0.000 [0.943, 0.974] | 0.966 |
| Epidural | 173 | 0.941 ± 0.017 [0.905, 0.951] | 0.905 ± 0.016 [0.860, 0.926] | 0.814 |
| Intraparenchymal | 73 | 0.945 ± 0.001 [0.900, 0.973] | 0.949 ± 0.001 [0.912, 0.977] | 0.979 |
| Intraventricular | 24 | 0.989 ± 0.003 [0.973, 0.999] | 0.982 ± 0.011 [0.941, 0.999] | 0.985 |
| Subarachnoid | 18 | 0.940 ± 0.008 [0.898, 0.975] | 0.943 ± 0.008 [0.889, 0.969] | 0.960 |
| Subdural | 56 | 0.959 ± 0.001 [0.872, 0.990] | 0.935 ± 0.010 [0.834, 0.985] | 0.940 |

<sub>Mean ± standard deviation over two seeds, with 95% patient-bootstrap intervals. The case mix differs from RSNA, with more epidural slices (173 against 42) and few subarachnoid (18) or intraventricular (24). Counts and log losses are in the [CT-ICH results](runs/2026-12-18/ctich/results.md).</sub>

</details>

## Method

The RSNA 2019 dataset has 874,035 images from 25,312 examinations at three institutions, labelled by more than 60 volunteer neuroradiologists (Flanders et al., 2020). A random sample of 2,000 patients gave 81,458 slices, of which about 85% had no bleed. Patients were assigned to one partition only, because neighbouring slices are nearly identical.

| Partition | Patients | Use |
|---|:---:|---|
| Training | 1,400 (56,717 slices) | Two seeds per input, AdamW, one-cycle learning rate, flips and small rotations |
| Validation | 300 | Selection of the epoch with the lowest log loss |
| Test | 300 (12,173 slices, 1,854 with a bleed) | Scored once after training |

Slices were resized to 256 × 256. The network outputs six separate probabilities: any bleed, epidural, intraparenchymal, intraventricular, subarachnoid and subdural. Weighted log loss follows the RSNA competition and counts any bleed twice. A full description is in [WALKTHROUGH.md](WALKTHROUGH.md).

### Limitations

- The 2,000-patient sample contains few epidural cases, so that estimate is uncertain.
- Two seeds give little information on the variation between runs.
- Training stopped after three epochs, while validation loss was still falling in all four runs.
- Slices are classified separately, without information from neighbouring slices.
- The external test covers one hospital and 75 patients.

## Live page and explorer

The [live page](https://brain-bleed-basics.streamlit.app) shows the contrast window, the alarm threshold and the calibration at each hospital, using an artificial head and totals from the test results.

`explorer.py` runs locally. It filters the test slices by outcome and shows each in three windows with the six probabilities and the radiologists' labels. It needs a copy of the scans, because the licence restricts sharing them.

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

The comparison needs the RSNA data from Kaggle. The unit tests run without any scans.

[WALKTHROUGH.md](WALKTHROUGH.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Prepare, install, train, explore</b></summary>

### Prepare the data on Kaggle

1. Accept the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection.
2. On the competition page, start a new private notebook, paste in `kaggle/prepare_subset.py` and choose Save Version, then Save & Run All. It reads every scan header, picks 2,000 patients at random (seed 0) and converts their slices to 256 × 256 Hounsfield-unit arrays.
3. Download `subset.zip` from the notebook's Output tab and unzip it into `data/subset/`. Keep it private.

### Install

Python 3.13. Dependencies are pinned in `requirements.txt`. Training needs an NVIDIA GPU and the GPU build of PyTorch, installed first:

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

With `--seeds 0 1 --epochs 3` and the slices on a fast internal drive, the four runs take about an hour on a single consumer GPU. The defaults are three seeds and six epochs. A restarted job skips runs that already have test predictions.

`python progress.py runs/my_run 4` in a second terminal shows the current run and the estimated time left for all four.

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
| `readme_figures.py` | the opening animation, the threshold animation, the calibration chart and the AUC chart |
| `basics/app.py`, `basics/build_tables.py` | the live page, and the totals it reads (`python basics/build_tables.py runs/my_run`) |

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and torchvision 0.29 for the ImageNet-pretrained ResNet-50, with mixed precision.
- Data: pydicom 3.0 reads the DICOM headers and pixels on Kaggle; nibabel 5.5 reads the CT-ICH NIfTI scans; NumPy and pandas handle the arrays and labels.
- Evaluation and plots: scikit-learn for AUC and the patient split, project-specific log loss and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer and live page: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts; Altair charts on the live page.
- README graphics: `readme_figures.py` draws the calibration and AUC charts as SVG and the opening animation with Pillow; the threshold animation uses matplotlib.
- Tests: 35 pytest tests on small synthetic scans, covering the label pivot, Hounsfield units, windows, the patient split, metrics, training, the results summary, the progress bar, the explorer and the live page.

</details>

## References

<details>
<summary><b>Papers, data and software</b></summary>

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

This is a learning project. The RSNA and CT-ICH licences do not allow their scans to be shared, so none are included.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The RSNA scans and labels stay under the dataset's non-commercial licence, and the CT-ICH scans and labels under the PhysioNet Restricted Health Data License 1.5.0. Neither is included; see [DATA-LICENCES.md](DATA-LICENCES.md). Charts in `runs/` and graphics in `docs/media/` are this project's own and show no scan pixels.
