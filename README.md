# Bruin-2026-NMH

Code accompanying the following publication:

> Bruin, W.B., et al. (2026). **Brain age in youth anxiety disorders: an ENIGMA Anxiety mega-analysis of 4,312 individuals worldwide.** *Nature Mental Health*. https://doi.org/10.1038/s44220-026-00764-9

## Overview

This repository contains the analysis code for the brain age analyses reported in the manuscript. The study estimated brain age from FreeSurfer-derived structural MRI measures in youth with and without anxiety disorders from the ENIGMA-Anxiety working group, and compared the resulting brain age gap (BAG) between groups.

There are two parts:

1. **Python notebook**: applies the **MCCQRNN** model to estimate brain age, with an uncertainty adjustment, from FreeSurfer features.
2. **R analysis script**: takes the model outputs, computes brain age gap metrics, runs the group-level statistical analyses and makes the figures.

## Repository contents

```
Python/
  enigma_mccqrnn.ipynb               brain age modelling (MCCQRNN)
  Scripts/MCCQRNN_Regressor.py       the MCCQRNN model version used here
  Scripts/CustomCV.py                cross-validation
  Scripts/MICE_IterativeImputer.py   imputation of missing features
  Scripts/helper_functions.py
R/
  main.R                             statistical analyses and figures
  scripts/lme_helper_functions.R     linear mixed-effects models
  scripts/exclude_subjects_with_missing_features.R
  scripts/brain_age_mapping_NAKO_LME4.R
```

## Python notebook: MCCQRNN brain age modelling

The notebook:

* prepares FreeSurfer-derived MRI features from the ENIGMA-Anxiety working group;
* trains the MCCQRNN model on healthy controls using cross-validation;
* applies the trained model to unseen patient data;
* computes uncertainty-adjusted brain age gap (BAG) scores;
* plots model performance;
* runs occlusion sensitivity mapping to identify the brain regions that contribute to the predictions.

**Model reference:**
Hahn et al. (2022). *An uncertainty-aware, shareable, and transparent neural network architecture for brain-age modeling.* Science Advances, 8(1), eabg9471.
https://doi.org/10.1126/sciadv.abg9471

**Source code for MCCQRNN:** https://github.com/wwu-mmll/uncertainty-brain-age
The MCCQRNN model version used here is included in `Python/Scripts/MCCQRNN_Regressor.py`.

## R script: statistical analyses

`R/main.R` takes the Python outputs as input and:

* loads and preprocesses the data (FreeSurfer morphometric measures, MCCQRNN predictions, clinical and demographic variables);
* fits linear mixed-effects models for group comparisons;
* runs the transdiagnostic and subgroup analyses;
* tests clinical associations within patient groups;
* maps occlusion sensitivity results to show region-specific contributions to the BAG estimates.

## Workflow

1. **Run the Python notebook** to train and apply the MCCQRNN model, producing brain age estimates with uncertainty adjustment and occlusion sensitivity data.
2. **Run the R script** on those outputs for the statistical analyses, figures and region-specific occlusion sensitivity results.

## Requirements

* Python environment with the packages listed in the MCCQRNN Docker [requirements.txt](https://github.com/wwu-mmll/mccqrnn_docker/blob/main/docker/requirements.txt)
* R environment with the packages loaded in `R/main.R`, for mixed-effects modelling and plotting

## Data availability

The data used in this study are subject to ENIGMA Consortium data-sharing agreements and cannot be distributed through this repository. See the publication for details regarding data availability.

## Citation

If you use this code, please cite:

Bruin, W.B., et al. (2026). *Brain age in youth anxiety disorders: an ENIGMA Anxiety mega-analysis of 4,312 individuals worldwide.* Nature Mental Health. https://doi.org/10.1038/s44220-026-00764-9

Please also cite Hahn et al. (2022) for the MCCQRNN model.

## Licence

See [LICENSE.TXT](LICENSE.TXT).

## Contact

For questions or collaboration, please contact Willem Bruin.
