# Data licences

The MIT licence in `LICENSE` covers the code only. The scans and labels come from the RSNA Intracranial Hemorrhage Detection dataset, which has much stricter terms than the code, so none of the data is in this repository. The external test set, CT-ICH from PhysioNet, is under a restricted licence too and is also left out.

| Item | Where it is | Terms |
|---|---|---|
| Head CT scans (DICOM) and the radiologists' labels | Not included. Available to anyone who accepts the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection | RSNA dataset licence: non-commercial use only (research and education), no attempt to identify anyone, and no sharing or redistribution of any portion of the data in any form |
| The 2,000-patient subset made by `kaggle/prepare_subset.py` (`data/subset/`) | Not included (git-ignored) | Same as above. It is a converted copy of part of the data, so it stays on the computer that made it |
| Trained model weights and test predictions (`runs/*/checkpoints/`, `runs/*/test_preds.npz`) | Not included (git-ignored) | Not published, to stay clearly inside the no-redistribution term |
| Results tables and charts (`results.md` and the `.png` charts) | Included | Summary numbers computed from the data. No scan images appear in them |
| README graphics in `docs/media/` (banner, figures strip, pipeline diagram, animations) | Included | Drawn by this project from the window formula and summary counts of test predictions. No scan pixels are used |
| CT-ICH head CT scans (NIfTI), bleed outlines and slice labels | Not included. Available at physionet.org/content/ct-ich/ to anyone with a PhysioNet account who signs its data use agreement | PhysioNet Restricted Health Data License 1.5.0: research use only, no attempt to identify anyone, no sharing of access to the data, and code from any publication shared openly |
| The converted CT-ICH slices made by `prepare_ctich.py` | Not included (git-ignored) | Same as above |
| External test predictions (`runs/*/ctich/*/test_preds.npz`) | Not included (git-ignored) | Kept private with the other predictions |
| Totals for the beginner page (`basics/threshold_any.csv`, `basics/calibration_any.csv`) | Included | Counts of test slices per alarm threshold and per band of predicted chance, for any bleed. No per-slice rows and no scan pixels |
| The artificial head on the beginner page | Included (drawn by `basics/app.py`) | Made from typical CT values, not from any scan |
| Fonts in `static/fonts/` and `basics/static/fonts/` | Included | SIL Open Font License 1.1 (licence files alongside) |

## Citation

Anyone publishing work that uses the data must cite it as the RSNA asks:

Flanders AE, Prevedello LM, Shih G, et al. Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge. *Radiology: Artificial Intelligence* 2020;2(3):e190211. https://doi.org/10.1148/ryai.2020190211

Anyone publishing work that uses CT-ICH must cite the dataset, its paper and PhysioNet:

Hssayeni M. Computed Tomography Images for Intracranial Hemorrhage Detection and Segmentation (version 1.3.1). PhysioNet; 2020. https://doi.org/10.13026/4nae-zg36

Hssayeni MD, Croock MS, Salman AD, Al-khafaji HF, Yahya ZA, Ghoraani B. Intracranial Hemorrhage Segmentation Using a Deep Convolutional Model. *Data* 2020;5(1):14. https://doi.org/10.3390/data5010014

Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation* 2000;101(23):e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215
