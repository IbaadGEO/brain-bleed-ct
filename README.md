# Brain bleed detection on CT

A ResNet-50 reads each slice of a head CT scan and gives six probabilities: whether there is any bleeding inside the skull, and whether it is each of five types (epidural, intraparenchymal, intraventricular, subarachnoid, subdural). It is trained and tested on patients from the RSNA Intracranial Hemorrhage Detection dataset.

> [!NOTE]
> This is a personal learning project covering coding, data and machine learning. It is a learning project, not a medical device. No scan images are shown here or stored in this repository, because the dataset's licence forbids sharing any part of it.

## The question

Bleeds can be faint, so a common recipe stacks three contrast settings of the same slice (a brain window, a blood window and a soft-tissue window) as the three colour channels a pretrained network expects. This project asks whether that actually helps. I train the same network on the three windows and on the brain window alone, twice each, and compare them on patients neither model has seen.

## How it is tested

- Patients are split 70/15/15 into training, validation and test sets, using the PatientID stored in each scan. No patient appears in two sets, because neighbouring slices of one scan are nearly identical.
- The test patients are scored once, after training ends.
- Each output gets its own log loss and AUC. Most slices have no bleed, so accuracy would look high even for a useless model.
- Every log loss is shown next to a baseline that always predicts how common that output was in training. A model has to beat it to be learning anything.
- Results are the mean ± sd over 2 seeds, with 95% intervals from resampling whole test patients.

## Results

Test set: 300 patients, 12,173 slices, 1,854 of them with a bleed. Full tables are in [results.md](runs/2026-12-18/results.md).

| Output | Test positives | AUC, 3 windows | AUC, brain only | Log loss, 3 windows | Log loss, brain only | Baseline log loss |
|---|---|---|---|---|---|---|
| any | 1,854 | 0.966 | 0.962 | 0.147 | 0.157 | 0.427 |
| epidural | 42 | 0.814 | 0.837 | 0.0216 | 0.0215 | 0.0236 |
| intraparenchymal | 681 | 0.979 | 0.979 | 0.068 | 0.068 | 0.216 |
| intraventricular | 535 | 0.985 | 0.985 | 0.050 | 0.051 | 0.182 |
| subarachnoid | 781 | 0.960 | 0.958 | 0.109 | 0.110 | 0.241 |
| subdural | 769 | 0.940 | 0.931 | 0.124 | 0.131 | 0.236 |

Weighted log loss (the competition's score, with "any" counted twice): 0.0951 ± 0.0007 for three windows, 0.0991 ± 0.0021 for the brain window alone.

![Test AUC per output for the two input modes](runs/2026-12-18/auc_by_subtype.png)

**Does stacking three windows help?** A little. It gives the lower weighted log loss and the higher AUC for any bleed and for subdural bleeds, the thin bleeds against the skull that the wider windows are meant to bring out. The gaps are small and the 95% intervals of the two modes overlap on every output, so this run can't call the difference real. Intraparenchymal and intraventricular bleeds come out the same either way.

Epidural is the weak output. There are only 42 positive test slices, its AUC interval runs from about 0.45 to 0.97, and its log loss barely beats the baseline. Every other output beats its baseline by a wide margin.

These numbers come from a shortened run: 3 epochs and 2 seeds per mode, rather than the 6 epochs and 3 seeds the code defaults to, to keep training to about an hour on one home GPU. Validation loss was still falling at epoch 3, so longer training would probably score better. With 2 seeds, the intervals come from the weaker seed of each mode.

## Run it

1. Accept the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection.
2. On the competition page, start a new private notebook, paste in `kaggle/prepare_subset.py` and choose Save Version, then Save & Run All. It reads every scan header, picks 2,000 patients at random (seed 0) and converts their slices to 256 × 256 Hounsfield-unit arrays.
3. Download `subset.zip` from the notebook's Output tab and unzip it into `data/subset/`. Keep it private.
4. Install Python 3.13, then the GPU build of torch (see the comment in `requirements.txt`), then `pip install -r requirements.txt`.
5. Train and score the models, then summarise. The results above used `--seeds 0 1 --epochs 3`; without those flags it runs 3 seeds of 6 epochs each:

```
python run_experiments.py --data data/subset --out runs/<date>
python summarize.py runs/<date>
```

6. Optional: browse the test scans and the model's scores on your own computer with `streamlit run explorer.py`. It is never deployed.

Tests: `python -m pytest` (they run on small synthetic scans, so no data is needed).

## Code layout

| Path | What it does |
|---|---|
| `kaggle/prepare_subset.py` | Runs on Kaggle: label pivot, header read, patient sample, conversion to Hounsfield units |
| `bleedct/data.py` | Label pivot, Hounsfield units, contrast windows, the two input modes, patient split |
| `bleedct/dataset.py` | Slice index and the PyTorch dataset with light augmentation |
| `bleedct/model.py`, `bleedct/train.py` | ResNet-50 with six outputs, training with mixed precision, best epoch by validation log loss |
| `bleedct/metrics.py` | Per-output log loss and AUC, the competition's weighted log loss, the prevalence baseline, patient bootstrap |
| `run_experiments.py`, `summarize.py`, `bleedct/plots.py` | The training runs, then the results tables and charts |
| `explorer.py` | Local slice viewer |

## Limitations

- It uses 2,000 patients chosen at random, a fraction of the full training set. Epidural bleeds are rare, so that output has few test examples and wide intervals.
- Each slice is judged on its own. Radiologists, and the stronger competition entries, use the slices around it.
- The labels are per slice from one dataset collected at four institutions. Scores here say nothing about other scanners or hospitals.

## Data and citation

Data: RSNA Intracranial Hemorrhage Detection (RSNA, ASNR and MD.ai, 2019), used under its non-commercial licence. See [DATA-LICENCES.md](DATA-LICENCES.md).

Flanders AE, Prevedello LM, Shih G, et al. Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge. *Radiology: Artificial Intelligence* 2020;2(3):e190211. https://doi.org/10.1148/ryai.2020190211

Code: MIT, see [LICENSE](LICENSE).
