<div align="center">

<img src="docs/media/banner.svg" width="100%" alt="Brain Bleed CT: six bleed outputs from a ResNet-50, tested on unseen patients. Behind the title, the three contrast windows used as input channels, drawn as grey level against Hounsfield units: brain 40/80, blood 80/200 and soft tissue 40/380.">

![Python 3.13](https://img.shields.io/badge/Python-3.13-56c7b8?style=flat-square&labelColor=161c22) ![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-56c7b8?style=flat-square&labelColor=161c22) ![ResNet-50](https://img.shields.io/badge/model-ResNet--50-56c7b8?style=flat-square&labelColor=161c22) ![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-56c7b8?style=flat-square&labelColor=161c22) [![Data: RSNA ICH, non-commercial](https://img.shields.io/badge/data-RSNA_ICH_non--commercial-8b949a?style=flat-square&labelColor=161c22)](DATA-LICENCES.md) [![Code: MIT](https://img.shields.io/badge/code-MIT-8b949a?style=flat-square&labelColor=161c22)](LICENSE)

**[The basics, explained ↗](https://brain-bleed-basics.streamlit.app)** · **[The question](#the-question)** · **[Results](#results)** · **[Another hospital](#testing-the-models-on-scans-from-another-hospital)** · **[Charts](#charts)** · **[The explorer](#the-explorer)** · **[Run it](#run-it)**

<img src="docs/media/glance.svg" width="100%" alt="At a glance: 300 unseen test patients (12,173 slices); AUC 0.966 for any bleed with three windows over 2 seeds; weighted log loss 0.0951 for three windows against 0.0991 for the brain window only; only 42 epidural test slices, with an AUC interval of 0.45 to 0.97.">

</div>

<div align="center">

<img src="runs/2026-12-18/auc_by_subtype.png" width="100%" alt="Bar chart of test AUC for each of the six outputs, three windows against the brain window only, with 95% patient-bootstrap intervals. The two inputs are close on every output; epidural has by far the widest interval.">

<sub>I averaged the AUC for each output across two seeds. The bars are close together. The wide 95% interval for epidural bleeds is the one I'd be most cautious about, as I only had 42 positive test slices.</sub>

</div>

## The question

If I take the same CT slice and change the contrast, how much difference does that actually make to the model?

I used a ResNet-50 pretrained on colour photographs, so I had three input channels to work with. For one version I copied the brain window into all three. For the other I gave it three views of the same slice, one each for brain, blood and soft tissue. I then tested both versions on patients the model hadn't seen before.

The reason I tried this comes down to the range of values in a CT scan. Air is around −1,000 Hounsfield units (HU) and bone can be over 1,000 HU. Fresh blood and brain tissue can be just a few tens of HU apart. Changing the window changes how clearly you can see that difference.

### The scans I used

I randomly selected 2,000 patients from the RSNA 2019 training set. That gave me 81,458 slices. The full dataset contains 874,035 images from 25,312 examinations across Stanford, the Federal University of São Paulo and Thomas Jefferson University Hospital (Flanders et al., 2020).

More than 60 volunteer neuroradiologists labelled the images. For each slice I asked the model to predict whether there was a bleed at all, alongside a separate prediction for each of the five types listed below. Around 85% of slices had no bleed, so a model could get roughly 85% accuracy just by saying no every time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/flow-dark.svg">
  <img src="docs/media/flow-light.svg" width="100%" alt="The pipeline: a CT slice is converted from DICOM to Hounsfield units; three windows (brain 40/80, blood 80/200, soft tissue 40/380) become the three input channels of a 256 by 256 image; a ResNet-50 with ImageNet weights gives six outputs (any bleed and five types), each through its own sigmoid; each output is scored with log loss and AUC.">
</picture>

<div align="center">

<img src="docs/media/windows.webp" width="100%" alt="A Hounsfield-unit value sweeps from -200 to 260 along the axis. Three curves show the grey level each window gives it, and three swatches show that grey: the brain window goes from black to white between 0 and 80 HU, the blood window between -20 and 180, the soft-tissue window between -150 and 230.">

<sub>Follow the same HU value across all three windows. The brain window goes from black to white between 0 and 80 HU. The other two cover a wider range, so the same small change within that interval is less obvious. I made this animation using the window formula alone.</sub>

</div>

### How I compared them

I split the data by `PatientID` and added a test to check that each patient only appeared in one set. Otherwise the model could train on one slice and get tested on the slice right next to it.

| Split | How I used it |
|---|---|
| Training | 1,400 patients (56,717 slices). I trained both versions with seeds 0 and 1 using AdamW, a one-cycle learning rate, flips and small rotations. |
| Validation | 300 patients. For each run I kept the epoch with the lowest validation log loss. |
| Test | 300 patients (12,173 slices, including 1,854 with a bleed). I scored each model once after training. |

I measured how well each output ranked positive slices above negative ones (AUC) and how well the predicted probabilities matched the labels (log loss). For a baseline I gave every slice the same probability, equal to the proportion of positives in training for that output. The competition's weighted log loss counts the prediction for any bleed twice.

I ran three epochs per seed to keep training to about an hour on my GPU. Each prediction uses a single slice, so the model can't see what's happening immediately above or below it.

## Results

I've shown the mean AUC ± standard deviation across the two seeds. For the 95% intervals in brackets, I took the weaker seed and resampled whole test patients 1,000 times. The [full results](runs/2026-12-18/results.md) include the counts and log losses.

| Output | Test positives | Three windows | Brain window only |
|---|---|---|---|
| Any bleed | 1,854 | 0.966 ± 0.001 [0.953, 0.976] | 0.962 ± 0.001 [0.950, 0.974] |
| Epidural | 42 | 0.814 ± 0.014 [0.453, 0.971] | 0.837 ± 0.011 [0.564, 0.960] |
| Intraparenchymal | 681 | 0.979 ± 0.000 [0.971, 0.986] | 0.979 ± 0.001 [0.973, 0.987] |
| Intraventricular | 535 | 0.985 ± 0.000 [0.976, 0.991] | 0.985 ± 0.001 [0.977, 0.989] |
| Subarachnoid | 781 | 0.960 ± 0.001 [0.949, 0.971] | 0.958 ± 0.000 [0.945, 0.970] |
| Subdural | 769 | 0.940 ± 0.003 [0.909, 0.961] | 0.931 ± 0.004 [0.896, 0.952] |

> [!IMPORTANT]
> **Three windows gave me a small improvement overall.** Weighted log loss fell from 0.0991 ± 0.0021 to 0.0951 ± 0.0007. For any bleed, AUC went from 0.962 to 0.966. The biggest increase was for subdural bleeds, from 0.931 to 0.940.

The intraparenchymal and intraventricular scores were identical to three decimal places. Epidural went the other way. With only 42 positive slices, the three-window AUC interval ran from about 0.45 to 0.97. The intervals overlap for all six outputs, and the table doesn't give an interval for the difference itself. I'd need more evidence to say how consistently three windows would help.

All six outputs beat their log loss baselines. For any bleed, the three-window model brought the loss down from 0.427 to 0.147. For epidural bleeds it barely changed, from 0.0236 to 0.0216. Validation loss was still falling at epoch 3 in all four runs, so I'd also want to see what happens with longer training.

<div align="center">

<img src="docs/media/threshold.webp" width="100%" alt="The threshold on the any-bleed probability sweeps from 0.05 to 0.95 and back. Curves show the share of bleeding slices caught and clean slices wrongly flagged for both inputs, and counts update beside them. At 0.5, three windows catch 1,443 of 1,854 bleeding slices and flag 225 of 10,319 clean ones; the brain window alone catches 1,431 and flags 271.">

<sub>At a threshold of 0.5, three windows picked up 1,443 of the 1,854 positive slices and flagged 225 of the 10,319 negative ones. The brain window alone picked up 1,431 and flagged 271. That's 12 extra detections and 46 fewer false alarms on these slices. I used the same seeds as for the intervals above.</sub>

</div>

## Testing the models on scans from another hospital

I then ran all four models on CT-ICH without retraining them. These scans came from 75 patients with head injuries at Al Hilla Teaching Hospital in Iraq in 2018. Two radiologists labelled each slice (Hssayeni et al., 2020). Of the 2,814 slices, 318 showed a bleed. The patients, scanners and radiologists were all different from those in RSNA.

I've put the original three-window result in the last column so you can compare the two datasets directly. The CT-ICH columns show mean AUC ± standard deviation across two seeds and 95% patient-bootstrap intervals. The [CT-ICH results](runs/2026-12-18/ctich/results.md) include counts and log losses.

| Output | Positives | Three windows | Brain window only | Three windows on RSNA test |
|---|---|---|---|---|
| Any bleed | 318 | 0.967 ± 0.003 [0.956, 0.979] | 0.960 ± 0.000 [0.943, 0.974] | 0.966 |
| Epidural | 173 | 0.941 ± 0.017 [0.905, 0.951] | 0.905 ± 0.016 [0.860, 0.926] | 0.814 |
| Intraparenchymal | 73 | 0.945 ± 0.001 [0.900, 0.973] | 0.949 ± 0.001 [0.912, 0.977] | 0.979 |
| Intraventricular | 24 | 0.989 ± 0.003 [0.973, 0.999] | 0.982 ± 0.011 [0.941, 0.999] | 0.985 |
| Subarachnoid | 18 | 0.940 ± 0.008 [0.898, 0.975] | 0.943 ± 0.008 [0.889, 0.969] | 0.960 |
| Subdural | 56 | 0.959 ± 0.001 [0.872, 0.990] | 0.935 ± 0.010 [0.834, 0.985] | 0.940 |

> [!IMPORTANT]
> **Looking at AUC alone, I'd have missed the main difference between the two datasets.** The three-window model scored 0.967 for any bleed on CT-ICH and 0.966 on RSNA. But in the groups where it predicted a 50–80% chance of a bleed, only about 15–45% of slices actually showed one.

You can see that overestimation in the calibration chart below. Weighted log loss rose from 0.0951 to 0.1318 with three windows and from 0.0991 to 0.1512 with one. For subarachnoid and subdural bleeds, even using the training prevalence for every slice gave a lower log loss. I'd want to recalibrate the probabilities for this dataset.

Three windows had a higher AUC for any bleed, epidural, intraventricular and subdural bleeds. Again, the intervals overlap. The mix of cases also changed quite a bit. CT-ICH had 173 epidural slices compared with 42 in the RSNA test set, but only 18 subarachnoid and 24 intraventricular slices.

<details>
<summary><b>Show the calibration chart for this hospital</b></summary>

<img src="runs/2026-12-18/ctich/calibration_any.png" width="60%" alt="Calibration chart for any bleed on the CT-ICH patients: mean predicted probability against the observed rate in ten bins, for both inputs. Both lines fall well below the diagonal between 0.4 and 0.9, meeting it again near 1.">

<sub>I grouped the predictions into ten bins and plotted the average prediction against the proportion of slices with a bleed. Both curves drop below the diagonal in the middle. I generated this with `summarize.py` using predictions and labels only.</sub>

</details>

## Charts

<details>
<summary><b>Show the ROC curves and the calibration chart</b></summary>

<table>
<tr>
<td width="50%"><img src="runs/2026-12-18/roc_three.png" alt="ROC curves for the six outputs of the three-window model, seed 0. Intraventricular and intraparenchymal hug the top left; epidural is the lowest and steps sharply because it has few positives."><br><b>ROC curves.</b> Three windows, seed 0, on the test patients. Intraventricular and intraparenchymal bleeds are the easiest to separate. Epidural moves in big steps because each of its 42 positive slices shifts the curve.</td>
<td width="50%"><img src="runs/2026-12-18/calibration_any.png" alt="Calibration chart for any bleed: mean predicted probability against the observed rate in ten bins, for both inputs. Both lines follow the diagonal closely, dipping a little below it between 0.4 and 0.7."><br><b>Calibration of any bleed.</b> Mean predicted probability against the observed rate in ten bins, for the seed each table's intervals come from. Both inputs track the diagonal closely and run a little high between 0.4 and 0.7, where the model says "bleed" slightly more often than there is one.</td>
</tr>
</table>

<sub>I used `summarize.py` and `observatory.mplstyle` to plot the test results. Neither chart contains scan images.</sub>

</details>

## The explorer

If you're new to CT scans or machine learning, start with **[brain-bleed-basics.streamlit.app](https://brain-bleed-basics.streamlit.app)**. It explains the project with three things you can move: the contrast setting on an artificial head, the alarm level with counts of bleeds caught and false alarms, and how far to trust the model's percentages at the new hospital. It shows no patient scans, only a head drawn from typical CT values and totals from my test results.

I built a local Streamlit app (`explorer.py`) so I could go back to the slices the model got wrong. You can filter for missed bleeds, then look at the same slice in all three windows and compare each prediction with the radiologists' labels.

| You choose | You get |
|---|---|
| A model | Either input at either seed, from the run folder. |
| What to show | All slices, false positives or false negatives, judged on any bleed at a 0.5 threshold. |
| A scan and a slice | The slice in all three windows side by side, with each window's level and width. |
| | A table of the model's six probabilities next to the radiologists' labels, and whether the slice was flagged. |

You'll need your own copy of the subset to use it. The licence restricts sharing scan pixels, so I've kept the app local and left out screenshots.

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
| External test scans (NIfTI) and slice labels | Observed (75 patients, one hospital in Iraq) and reported (two radiologists) | Hssayeni et al. (2020) |
| Conversion of the external scans to the same 256 × 256 Hounsfield-unit slices | Derived by this project | `prepare_ctich.py` |

All scans and labels are from the RSNA Intracranial Hemorrhage Detection dataset (RSNA, ASNR and MD.ai, 2019), used under its non-commercial licence. The external test scans and labels are from CT-ICH (Hssayeni, 2020) on PhysioNet, used under the PhysioNet Restricted Health Data License 1.5.0. None of the data, the converted subset or the trained weights is in this repository; see [DATA-LICENCES.md](DATA-LICENCES.md). README media are this project's own charts, diagrams and animations, exported as PNG, SVG and animated WebP. No figures or outputs from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The banner and figures strip embed Barlow Semi Condensed and JetBrains Mono.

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

I tested this on Windows 11 with Python 3.13.7 and an RTX 3060 Ti. Dependencies are pinned in `requirements.txt`. Install the GPU build of PyTorch first:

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

With `--seeds 0 1 --epochs 3` and the slices on a fast internal drive, the four runs took me about an hour on an RTX 3060 Ti. The defaults are three seeds and six epochs. If you restart the job, it skips runs that already have test predictions.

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
- README graphics: SVG banner, figures strip and pipeline diagram drawn in Python with embedded fonts; animations drawn with matplotlib and saved as animated WebP with Pillow.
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

> [!NOTE]
> This project is **not a medical device**. The RSNA and CT-ICH licences forbid sharing their data, so no scans appear here. Every number and chart traces to the code and outputs in this repository.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The RSNA scans and labels stay under the dataset's non-commercial licence, and the CT-ICH scans and labels under the PhysioNet Restricted Health Data License 1.5.0. Neither is included; see [DATA-LICENCES.md](DATA-LICENCES.md). Charts in `runs/` and graphics in `docs/media/` are this project's own and show no scan pixels.
