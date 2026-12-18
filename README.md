<div align="center">

<img src="docs/media/banner.svg" width="100%" alt="Brain Bleed CT: six bleed outputs from a ResNet-50, tested on unseen patients. Behind the title, the three contrast windows used as input channels, drawn as grey level against Hounsfield units: brain 40/80, blood 80/200 and soft tissue 40/380.">

![Python 3.13](https://img.shields.io/badge/Python-3.13-f2c94c?style=flat-square&labelColor=161c22) ![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-f2c94c?style=flat-square&labelColor=161c22) ![ResNet-50](https://img.shields.io/badge/model-ResNet--50-56c7b8?style=flat-square&labelColor=161c22) ![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-f2c94c?style=flat-square&labelColor=161c22) [![Data: RSNA ICH, non-commercial](https://img.shields.io/badge/data-RSNA_ICH_non--commercial-8b949a?style=flat-square&labelColor=161c22)](DATA-LICENCES.md) [![Code: MIT](https://img.shields.io/badge/code-MIT-8b949a?style=flat-square&labelColor=161c22)](LICENSE)

**[The question](#the-question)** · **[Results](#results)** · **[Charts](#charts)** · **[The explorer](#the-explorer)** · **[Run it](#run-it)**

<img src="docs/media/glance.svg" width="100%" alt="At a glance: 300 unseen test patients (12,173 slices); AUC 0.966 for any bleed with three windows over 2 seeds; weighted log loss 0.0951 for three windows against 0.0991 for the brain window only; only 42 epidural test slices, with an AUC interval of 0.45 to 0.97.">

</div>

> [!NOTE]
> This is a personal learning project covering coding, data and machine learning, not commissioned research or a professional study. It is **not a medical device**. I used the RSNA Intracranial Hemorrhage Detection dataset under its non-commercial licence, which forbids sharing any part of the data. So this page has no scan images, screenshots or videos of scans. Every number and chart can be traced to the code and outputs in this repository.

<div align="center">

<img src="runs/2026-12-18/auc_by_subtype.png" width="100%" alt="Bar chart of test AUC for each of the six outputs, three windows against the brain window only, with 95% patient-bootstrap intervals. The two inputs are close on every output; epidural has by far the widest interval.">

<sub>Test AUC for each output, mean over 2 seeds, with 95% intervals from resampling whole test patients. The two inputs sit close together on every output. Epidural's wide interval comes from having only 42 positive test slices.</sub>

</div>

## The question

<table>
<tr>
<td width="50%" valign="top">

**The data.** The RSNA 2019 dataset holds 874,035 head CT images from 25,312 examinations at three institutions: Stanford, the Federal University of São Paulo and Thomas Jefferson University Hospital. More than 60 volunteer neuroradiologists labelled every image for any bleed and for five types: epidural, intraparenchymal, intraventricular, subarachnoid and subdural (Flanders et al., 2020). I used 2,000 patients drawn at random from the released training set, 81,458 slices in all.

</td>
<td width="50%" valign="top">

**The problem.** CT values run from about −1,000 Hounsfield units for air to over 1,000 for bone, while fresh blood and brain tissue differ by only a few tens. A display window maps a narrow range onto black to white. A network pretrained on photos expects three colour channels, so a popular recipe fills them with three different windows instead of one. About 85% of slices show no bleed, so accuracy says little; each output needs its own log loss and AUC.

</td>
</tr>
</table>

> [!IMPORTANT]
> **Does feeding a ResNet-50 three contrast windows (brain, blood and soft tissue) detect bleeds better than the brain window alone, when tested on unseen patients?**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/flow-dark.svg">
  <img src="docs/media/flow-light.svg" width="100%" alt="The pipeline: a CT slice is converted from DICOM to Hounsfield units; three windows (brain 40/80, blood 80/200, soft tissue 40/380) become the three input channels of a 256 by 256 image; a ResNet-50 with ImageNet weights gives six outputs (any bleed and five types), each through its own sigmoid; each output is scored with log loss and AUC.">
</picture>

<div align="center">

<img src="docs/media/windows.webp" width="100%" alt="A Hounsfield-unit value sweeps from -200 to 260 along the axis. Three curves show the grey level each window gives it, and three swatches show that grey: the brain window goes from black to white between 0 and 80 HU, the blood window between -20 and 180, the soft-tissue window between -150 and 230.">

<sub>How the three windows turn one Hounsfield value into grey. The brain window spends its whole black-to-white range on 0 to 80 HU, so small differences there show up strongly. The wider windows show more of the scale at lower contrast. Drawn from the window formula alone, with no scan data.</sub>

</div>

| | |
|---|---|
| **Train** | 2 inputs (three windows, or the brain window copied into all three channels) × seeds 0 and 1, on 1,400 patients (56,717 slices). 3 epochs each with AdamW, a one-cycle learning rate, flips and small rotations. The epoch kept is the one with the lowest log loss on 300 validation patients. |
| **Test** | 300 patients, 12,173 slices, 1,854 with a bleed, none seen in training or validation. Patients are split by the PatientID stored in each scan, and a unit test checks no patient lands in two sets. The test set is scored once, after training. |
| **Report** | Log loss and AUC for each of the six outputs, the competition's weighted log loss (any bleed counts double), and a baseline log loss from always guessing how common each output was in training. |
| **Uncertainty** | Spread across seeds, and 95% intervals from resampling whole test patients 1,000 times. With 2 seeds, the intervals come from the weaker seed so they don't flatter the result. |
| **Scope** | Each slice is judged on its own, without the slices around it. Training was cut to 3 epochs and 2 seeds (the code defaults to 6 and 3) to finish in about an hour on one home GPU. |

## Results

Values are test AUC, mean ± sd across 2 seeds, with 95% patient-bootstrap intervals in brackets. Full counts and log losses are in [runs/2026-12-18/results.md](runs/2026-12-18/results.md).

| Output | Test positives | Three windows | Brain window only |
|---|---|---|---|
| Any bleed | 1,854 | 0.966 ± 0.001 [0.953, 0.976] | 0.962 ± 0.001 [0.950, 0.974] |
| Epidural | 42 | 0.814 ± 0.014 [0.453, 0.971] | 0.837 ± 0.011 [0.564, 0.960] |
| Intraparenchymal | 681 | 0.979 ± 0.000 [0.971, 0.986] | 0.979 ± 0.001 [0.973, 0.987] |
| Intraventricular | 535 | 0.985 ± 0.000 [0.976, 0.991] | 0.985 ± 0.001 [0.977, 0.989] |
| Subarachnoid | 781 | 0.960 ± 0.001 [0.949, 0.971] | 0.958 ± 0.000 [0.945, 0.970] |
| Subdural | 769 | 0.940 ± 0.003 [0.909, 0.961] | 0.931 ± 0.004 [0.896, 0.952] |

> [!IMPORTANT]
> **Three windows helped a little, but this run can't show the gain is real.** They gave the lower weighted log loss (0.0951 ± 0.0007 against 0.0991 ± 0.0021) and the higher AUC for any bleed and for subdural bleeds, the thin bleeds against the skull that the wider windows are meant to bring out. Every gap is smaller than the 95% intervals, which overlap on all six outputs. Intraparenchymal and intraventricular bleeds scored the same either way.

Every output beats its baseline. For any bleed, log loss falls from 0.427 for the baseline to 0.147 with three windows. Epidural only just beats its baseline (0.0216 against 0.0236), and with 42 positive test slices its AUC could sit anywhere from about 0.45 to 0.97. Validation log loss was still falling at epoch 3 in all four runs, so longer training would probably score better.

<div align="center">

<img src="docs/media/threshold.webp" width="100%" alt="The threshold on the any-bleed probability sweeps from 0.05 to 0.95 and back. Curves show the share of bleeding slices caught and clean slices wrongly flagged for both inputs, and counts update beside them. At 0.5, three windows catch 1,443 of 1,854 bleeding slices and flag 225 of 10,319 clean ones; the brain window alone catches 1,431 and flags 271.">

<sub>Moving the any-bleed threshold trades caught bleeds against false flags. At 0.5, three windows catch 1,443 of 1,854 bleeding test slices and wrongly flag 225 of 10,319 clean ones; the brain window alone catches 1,431 and flags 271. The two inputs stay close at every threshold. Counts are from the seed each table's intervals come from.</sub>

</div>

## Charts

<details>
<summary><b>Show the ROC curves and the calibration chart</b></summary>

<table>
<tr>
<td width="50%"><img src="runs/2026-12-18/roc_three.png" alt="ROC curves for the six outputs of the three-window model, seed 0. Intraventricular and intraparenchymal hug the top left; epidural is the lowest and steps sharply because it has few positives."><br><b>ROC curves.</b> Three windows, seed 0, on the test patients. Intraventricular and intraparenchymal bleeds are the easiest to separate. Epidural moves in big steps because each of its 42 positive slices shifts the curve.</td>
<td width="50%"><img src="runs/2026-12-18/calibration_any.png" alt="Calibration chart for any bleed: mean predicted probability against the observed rate in ten bins, for both inputs. Both lines follow the diagonal closely, dipping a little below it between 0.4 and 0.7."><br><b>Calibration of any bleed.</b> Mean predicted probability against the observed rate in ten bins, for the seed each table's intervals come from. Both inputs track the diagonal closely and run a little high between 0.4 and 0.7, where the model says "bleed" slightly more often than there is one.</td>
</tr>
</table>

<sub>Charts are drawn from test predictions by `summarize.py` with `observatory.mplstyle`. They show summary numbers only, never a scan.</sub>

</details>

## The explorer

`explorer.py` is a small Streamlit app for looking at the test patients the way the model did. It runs only on your own computer, reading the subset you built yourself, and it is never deployed, because hosting it would mean sharing scans.

| You choose | You get |
|---|---|
| A model | Either input at either seed, from the run folder. |
| What to show | All slices, false positives or false negatives, judged on any bleed at a 0.5 threshold. |
| A scan and a slice | The slice in all three windows side by side, with each window's level and width. |
| | A table of the model's six probabilities next to the radiologists' labels, and whether the slice was flagged. |

There are no screenshots here: every view shows scan pixels, which the licence does not allow me to share.

## Where each part comes from

<details>
<summary><b>Show where each part comes from, with data and font credits</b></summary>

| Part | Status | Source |
|---|---|---|
| Head CT slices (DICOM) | Observed (clinical scans from three institutions) | Flanders et al. (2020) |
| Any-bleed and bleed-type labels for each slice | Reported (volunteer neuroradiologists) | Flanders et al. (2020) |
| Hounsfield units, windows and 256 × 256 resizing | Derived by this project | `kaggle/prepare_subset.py`, `bleedct/data.py` |
| 2,000-patient sample and 70/15/15 patient split | Chosen by this project (seed 0) | `kaggle/prepare_subset.py`, `bleedct/data.py` |
| Probabilities for each slice | Model output | this project |
| Log loss, AUC, weighted log loss and baselines | Computed against the radiologists' labels | `bleedct/metrics.py` |
| Confidence intervals | Estimated (patient bootstrap) | `bleedct/metrics.py` |
| Banner window curves | Drawn from the window formula, no data | this project |

All scans and labels are from the RSNA Intracranial Hemorrhage Detection dataset (RSNA, ASNR and MD.ai, 2019), used under its non-commercial licence. None of the data, the converted subset or the trained weights is in this repository; see [DATA-LICENCES.md](DATA-LICENCES.md). README media are this project's own charts, diagrams and animations, exported as PNG, SVG and animated WebP. No figures or outputs from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The banner and figures strip embed Barlow Semi Condensed and JetBrains Mono.

</details>

## Run it

Training needs the data, which only Kaggle can give you. The steps below cover the Kaggle preparation, installation, training, the explorer and the code layout.

Code and method, step by step: [WALKTHROUGH.md](WALKTHROUGH.md) · File licences: [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Prepare, install, train, explore</b></summary>

### Prepare the data on Kaggle

1. Accept the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection.
2. On the competition page, start a new private notebook, paste in `kaggle/prepare_subset.py` and choose Save Version, then Save & Run All. It reads every scan header, picks 2,000 patients at random (seed 0) and converts their slices to 256 × 256 Hounsfield-unit arrays.
3. Download `subset.zip` from the notebook's Output tab and unzip it into `data/subset/`. Keep it private.

### Install

I tested this on Windows 11 with Python 3.13.7 and an RTX 3060 Ti. Dependencies are pinned in `requirements.txt`. Install the GPU build of PyTorch first:

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install -r requirements.txt
```

### Train and evaluate

```bash
.venv/Scripts/python -m pytest                                                       # 30 unit tests, no data needed
.venv/Scripts/python run_experiments.py --data data/subset --out runs/my_run --seeds 0 1 --epochs 3
.venv/Scripts/python summarize.py runs/my_run                                        # writes results.md and the charts
```

The published results used `--seeds 0 1 --epochs 3`, about an hour on an RTX 3060 Ti once the slices sat on a fast internal drive. Without those flags it runs 3 seeds of 6 epochs each. A run that already has test predictions is skipped, so an interrupted job can be restarted. To watch training, run `python progress.py runs/my_run 4` in a second terminal: it shows a bar for the current run and one for the whole job, with time left.

### Explore the test patients

```bash
.venv/Scripts/streamlit run explorer.py
```

It reads `data/subset` and the newest folder in `runs/`. Pass `-- DATA_DIR RUN_DIR` to choose others.

### Code layout

| Path | Role |
|---|---|
| `kaggle/prepare_subset.py` | runs on Kaggle: label pivot, header read, patient sample, conversion to Hounsfield units |
| `bleedct/data.py` | label pivot, Hounsfield units, contrast windows, the two input modes, patient split |
| `bleedct/dataset.py` | slice index and the PyTorch dataset with light augmentation |
| `bleedct/model.py`, `bleedct/train.py` | ResNet-50 with six outputs, mixed-precision training, best epoch by validation log loss |
| `bleedct/metrics.py` | log loss and AUC for each output, weighted log loss, prevalence baseline, patient bootstrap |
| `bleedct/plots.py`, `observatory.mplstyle` | results charts and their style |
| `run_experiments.py`, `summarize.py`, `progress.py`, `explorer.py` | entry points |

### Limitations

- It uses 2,000 patients chosen at random, a fraction of the released training set. Epidural bleeds are rare, so that output has few test examples and wide intervals.
- Training was cut to 3 epochs and 2 seeds. Validation loss was still falling, and 2 seeds give only a rough idea of the spread.
- Each slice is judged on its own. Radiologists, and the stronger competition entries, use the slices around it.
- The labels come from one dataset collected at three institutions. Scores here say nothing about other scanners or hospitals.

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and torchvision 0.29 for the ImageNet-pretrained ResNet-50, with mixed precision.
- Data: pydicom 3.0 reads the DICOM headers and pixels on Kaggle; NumPy and pandas handle the arrays and labels.
- Evaluation and plots: scikit-learn for AUC and the patient split, project-specific log loss and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts.
- README graphics: SVG banner, figures strip and pipeline diagram drawn in Python with embedded fonts; animations drawn with matplotlib and saved as animated WebP with Pillow.
- Tests: 30 pytest tests on small synthetic scans, covering the label pivot, Hounsfield units, windows, the patient split, metrics, training, the results summary, the progress bar and the explorer.

</details>

<details>
<summary><b>References</b></summary>

**Research papers**

- Flanders, A.E., Prevedello, L.M., Shih, G., Halabi, S.S., Kalpathy-Cramer, J., Ball, R., Mongan, J.T., Stein, A., Kitamura, F.C., Lungren, M.P., Choudhary, G., Cala, L., Coelho, L., Mogensen, M., Morón, F., Miller, E., Ikuta, I., Zohrabian, V., McDonnell, O., Lincoln, C., Shah, L., Joyner, D., Agarwal, A., Lee, R.K. and Nath, J. (2020) 'Construction of a machine learning dataset through collaboration: the RSNA 2019 Brain CT Hemorrhage Challenge', *Radiology: Artificial Intelligence*, 2(3), e190211. doi:10.1148/ryai.2020190211.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016) 'Deep residual learning for image recognition', *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778. doi:10.1109/CVPR.2016.90.

**Data**

- RSNA, ASNR and MD.ai (2019) *RSNA Intracranial Hemorrhage Detection*. Kaggle. kaggle.com/c/rsna-intracranial-hemorrhage-detection.

**Software**

- Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. arXiv:1912.01703, doi:10.48550/arXiv.1912.01703.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12(85), pp. 2825–2830.

Accessed 18 December 2026.

</details>

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The RSNA scans and labels stay under the dataset's non-commercial licence and are not included; see [DATA-LICENCES.md](DATA-LICENCES.md). Charts in `runs/` and graphics in `docs/media/` are this project's own and show no scan pixels.
