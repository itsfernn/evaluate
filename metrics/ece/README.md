---
title: Expected Calibration Error
emoji: 🤗 
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 3.19.1
app_file: app.py
pinned: false
tags:
- evaluate
- metric
description: >-
  Expected Calibration Error (ECE) measures the calibration of a classifier by comparing predicted confidence scores to actual outcomes.
---

# Metric Card for Expected Calibration Error

## Metric Description
Expected Calibration Error (ECE) measures the calibration of a classifier — how well predicted probabilities align with actual outcomes. Predictions are binned by confidence, and ECE is the weighted average of the absolute difference between accuracy and confidence per bin.

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

Where:
- $B_m$ is the set of predictions in bin $m$
- $n$ is the total number of samples
- $\text{acc}(B_m)$ is the fraction of positive samples in bin $m$
- $\text{conf}(B_m)$ is the mean predicted confidence in bin $m$

Also returns:
- **MCE** (Maximum Calibration Error): the maximum per-bin gap
- **Adaptive ECE**: ECE computed with equal-mass (adaptive) binning

## How to Use

At minimum, this metric requires predictions and references as inputs.

```python
>>> import numpy as np
>>> ece = evaluate.load("ece")
>>> references = np.array([0, 0, 1, 1])
>>> predictions = np.array([0.25, 0.25, 0.75, 0.75])
>>> results = ece.compute(references=references, predictions=predictions, n_bins=2)
>>> print(results)
{'ece': 0.25, 'mce': 0.25, 'adaptive_ece': 0.25}
```

### Inputs
Mandatory inputs:
- `predictions`: numeric array-like of shape (`n_samples`,), representing the predicted confidence scores (probabilities in [0, 1]).
- `references`: numeric array-like of shape (`n_samples`,), representing the ground truth labels (0/1).

Optional arguments:
- `n_bins`: number of bins (default is `10`).
- `strategy`: binning strategy — `"uniform"` (equal-width) or `"adaptive"` (equal-mass) (default is `"uniform"`).
- `return_detailed`: if `True`, returns per-bin reliability diagram data (default is `False`).

### Output Values
This metric returns a dictionary with the following keys:
- `ece (float)`: Expected Calibration Error.
- `mce (float)`: Maximum Calibration Error.
- `adaptive_ece (float)`: Adaptive ECE using equal-mass binning.
- `reliability_diagram (list[dict], optional)`: per-bin data when `return_detailed=True`.

### Examples
```python
>>> import numpy as np
>>> ece = evaluate.load("ece")
>>> references = np.array([0, 0, 1, 1])
>>> predictions = np.array([0.25, 0.25, 0.75, 0.75])
>>> results = ece.compute(references=references, predictions=predictions, n_bins=2)
>>> print(results["ece"])
0.25
```

## Limitations and Bias
ECE is sensitive to the choice of bin count and binning strategy. With few bins, miscalibration may be masked; with many bins, estimates become noisy. Adaptive (equal-mass) binning mitigates issues with skewed confidence distributions.

## Citation(s)
```bibtex
@inproceedings{guo2017calibration,
  title={On calibration of modern neural networks},
  author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q},
  booktitle={International Conference on Machine Learning},
  year={2017}
}
```

## Further References
- [On Calibration of Modern Neural Networks (Guo et al. 2017)](https://arxiv.org/abs/1706.04599)
