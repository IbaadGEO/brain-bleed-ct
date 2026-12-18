# Data licences

The MIT licence in `LICENSE` covers the code only. The scans and labels come from the RSNA Intracranial Hemorrhage Detection dataset, which has much stricter terms than the code, so none of the data is in this repository.

| Item | Where it is | Terms |
|---|---|---|
| Head CT scans (DICOM) and the radiologists' labels | Not included. Available to anyone who accepts the competition rules at kaggle.com/c/rsna-intracranial-hemorrhage-detection | RSNA dataset licence: non-commercial use only (research and education), no attempt to identify anyone, and no sharing or redistribution of any portion of the data in any form |
| The 2,000-patient subset made by `kaggle/prepare_subset.py` (`data/subset/`) | Not included (git-ignored) | Same as above. It is a converted copy of part of the data, so it stays on the computer that made it |
| Trained model weights and test predictions (`runs/*/checkpoints/`, `runs/*/test_preds.npz`) | Not included (git-ignored) | Not published, to stay clearly inside the no-redistribution term |
| Results tables and charts (`results.md` and the `.png` charts) | Included | Summary numbers computed from the data. No scan images appear in them |
| README graphics in `docs/media/` (banner, figures strip, pipeline diagram, animations) | Included | Drawn by this project from the window formula and summary counts of test predictions. No scan pixels are used |
| Fonts in `static/fonts/` | Included | SIL Open Font License 1.1 (licence files alongside) |

## Citation

Anyone publishing work that uses the data must cite it as the RSNA asks:

Flanders AE, Prevedello LM, Shih G, et al. Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge. *Radiology: Artificial Intelligence* 2020;2(3):e190211. https://doi.org/10.1148/ryai.2020190211
