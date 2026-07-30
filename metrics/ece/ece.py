# Copyright 2022 The HuggingFace Datasets Authors and the current dataset script contributor.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Expected Calibration Error Metric"""

import numpy as np

import datasets
import evaluate


_CITATION = """\
@inproceedings{guo2017calibration,
  title={On calibration of modern neural networks},
  author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q},
  booktitle={International Conference on Machine Learning},
  year={2017}
}
"""

_DESCRIPTION = """\
Expected Calibration Error (ECE) measures the calibration of a classifier by
comparing predicted confidence scores to actual outcomes. Predictions are binned
by confidence, and ECE is the weighted average of the absolute difference between
accuracy and confidence per bin.

ECE = sum_{m=1}^{M} |B_m|/n * |acc(B_m) - conf(B_m)|

Also computes:
- MCE (Maximum Calibration Error): the maximum per-bin gap
- Adaptive ECE: ECE with equal-mass (adaptive) binning, better for imbalanced predictions
"""

_KWARGS_DESCRIPTION = """
Args:
    references: array of ground truth labels (0/1).
    predictions: array of predicted confidence scores (probabilities in [0, 1]).
    n_bins: number of bins (default=10).
    strategy: binning strategy — "uniform" (equal-width) or "adaptive" (equal-mass) (default="uniform").
    return_detailed: if True, returns per-bin reliability diagram data (default=False).

Returns:
    ece: Expected Calibration Error (using the specified strategy).
    mce: Maximum Calibration Error (using the specified strategy).
    adaptive_ece: Adaptive ECE using equal-mass binning.

Examples:
    >>> import numpy as np
    >>> ece = evaluate.load("ece")
    >>> references = np.array([0, 0, 1, 1])
    >>> predictions = np.array([0.25, 0.25, 0.75, 0.75])
    >>> results = ece.compute(references=references, predictions=predictions, n_bins=2)
    >>> print(round(results["ece"], 4))
    0.25
"""


@evaluate.utils.file_utils.add_start_docstrings(_DESCRIPTION, _KWARGS_DESCRIPTION)
class ExpectedCalibrationError(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description=_DESCRIPTION,
            citation=_CITATION,
            inputs_description=_KWARGS_DESCRIPTION,
            features=self._get_feature_types(),
            reference_urls=[
                "https://arxiv.org/abs/1706.04599",
            ],
        )

    def _get_feature_types(self):
        return [
            datasets.Features(
                {
                    "references": datasets.Value("float"),
                    "predictions": datasets.Value("float"),
                }
            ),
        ]

    def _compute(self, references, predictions, n_bins=10, strategy="uniform", return_detailed=False):
        references = np.asarray(references)
        predictions = np.asarray(predictions)

        n = len(references)

        if strategy == "uniform":
            ece_val, mce_val, diagram = _compute_calibration(
                references, predictions, n_bins, "uniform", return_detailed
            )
        elif strategy == "adaptive":
            ece_val, mce_val, diagram = _compute_calibration(
                references, predictions, n_bins, "adaptive", return_detailed
            )
        else:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose 'uniform' or 'adaptive'.")

        adaptive_ece, _, _ = _compute_calibration(references, predictions, n_bins, "adaptive", False)

        result = {
            "ece": ece_val,
            "mce": mce_val,
            "adaptive_ece": adaptive_ece,
        }
        if return_detailed:
            result["reliability_diagram"] = diagram

        return result


def _compute_calibration(references, predictions, n_bins, strategy, return_detailed):
    n = len(references)

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "adaptive":
        bin_edges = np.percentile(predictions, np.linspace(0, 100, n_bins + 1))
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
        bin_edges = np.unique(bin_edges)

    bin_indices = np.digitize(predictions, bin_edges) - 1
    n_actual_bins = len(bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_actual_bins - 1)

    ece = 0.0
    mce = 0.0
    diagram = []

    for bin_id in range(n_actual_bins):
        in_bin = bin_indices == bin_id
        bin_size = np.sum(in_bin)
        if bin_size == 0:
            continue
        bin_acc = np.mean(references[in_bin])
        bin_conf = np.mean(predictions[in_bin])
        gap = abs(bin_acc - bin_conf)
        ece += (bin_size / n) * gap
        mce = max(mce, gap)
        if return_detailed:
            diagram.append({
                "bin": int(bin_id),
                "count": int(bin_size),
                "accuracy": float(bin_acc),
                "confidence": float(bin_conf),
                "gap": float(gap),
            })

    return ece, mce, diagram
