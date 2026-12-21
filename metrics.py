"""Compute pooled MSE and PCC and the mean absolute error in normalized curve area."""

import math
import numpy as np


def curve_auc(dose, response, *, coordinate="linear"):
    """Area divided by the observed dose span, so units match response units."""
    z = np.asarray(dose, dtype=float)
    y = np.asarray(response, dtype=float)
    if len(z) < 2 or not np.isfinite(z).all() or not np.isfinite(y).all():
        return math.nan
    if coordinate == "log10":
        if np.any(z <= 0):
            return math.nan
        z = np.log10(z)
    elif coordinate != "linear":
        raise ValueError(f"Unsupported AUC coordinate: {coordinate}")
    order = np.argsort(z, kind="stable")
    z, y = z[order], y[order]
    span = z[-1] - z[0]
    if span <= 0 or np.any(np.diff(z) <= 0):
        return math.nan
    return float(np.trapz(y, z) / span)


class CurveMetricsAccumulator:
    def __init__(self, *, auc_coordinate="linear"):
        self.auc_coordinate = auc_coordinate
        self.n_points = 0
        self.n_curves = 0
        self.squared_error = 0.0
        self.sum_x = self.sum_y = self.sum_x2 = self.sum_y2 = self.sum_xy = 0.0
        self.auc_error_sum = 0.0
        self.auc_valid = 0

    def update(self, pred, target, dose, mask):
        pred = pred.detach().cpu().numpy() if hasattr(pred, "detach") else np.asarray(pred)
        target = target.detach().cpu().numpy() if hasattr(target, "detach") else np.asarray(target)
        dose = dose.detach().cpu().numpy() if hasattr(dose, "detach") else np.asarray(dose)
        mask = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        if pred.shape != target.shape or pred.shape != dose.shape or pred.shape != mask.shape:
            raise ValueError("Prediction, target, dose and mask shapes must match")
        for i in range(pred.shape[0]):
            valid = mask[i].astype(bool)
            if not np.any(valid):
                raise ValueError("Curve has no valid dose point")
            x = np.asarray(pred[i, valid], dtype=np.float64)
            y = np.asarray(target[i, valid], dtype=np.float64)
            z = np.asarray(dose[i, valid], dtype=np.float64)
            if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(z).all():
                raise ValueError("Non-finite value at a valid dose point")
            self.n_curves += 1
            self.n_points += len(x)
            self.squared_error += float(np.sum((x - y) ** 2))
            self.sum_x += float(x.sum())
            self.sum_y += float(y.sum())
            self.sum_x2 += float(np.dot(x, x))
            self.sum_y2 += float(np.dot(y, y))
            self.sum_xy += float(np.dot(x, y))
            pred_auc = curve_auc(z, x, coordinate=self.auc_coordinate)
            true_auc = curve_auc(z, y, coordinate=self.auc_coordinate)
            if math.isfinite(pred_auc) and math.isfinite(true_auc):
                self.auc_error_sum += abs(pred_auc - true_auc)
                self.auc_valid += 1

    def compute(self):
        mse = self.squared_error / self.n_points if self.n_points else math.nan
        var_x = self.sum_x2 - self.sum_x ** 2 / self.n_points if self.n_points else 0
        var_y = self.sum_y2 - self.sum_y ** 2 / self.n_points if self.n_points else 0
        cov = self.sum_xy - self.sum_x * self.sum_y / self.n_points if self.n_points else 0
        pcc = cov / math.sqrt(var_x * var_y) if var_x > 0 and var_y > 0 else math.nan
        return {
            "MSE": mse,
            "PCC": pcc,
            "AUC_MAE": self.auc_error_sum / self.auc_valid if self.auc_valid else math.nan,
            "n_points": self.n_points,
            "n_curves": self.n_curves,
            "auc_valid": self.auc_valid,
        }


def paper_summary(fold_results):
    if len(fold_results) != 10:
        raise ValueError("Paper summary requires ten completed fold results")
    rows = []
    for metric in ("MSE", "PCC", "AUC_MAE"):
        values = np.asarray([result[metric] for result in fold_results], dtype=float)
        values = values[np.isfinite(values)]
        n = len(values)
        mean = float(values.mean()) if n else math.nan
        std = float(values.std(ddof=1)) if n > 1 else math.nan
        text = f"{mean:.6g} ± {std:.6g}" if n > 1 else "NA"
        rows.append({"metric": metric, "mean": mean, "std": std,
                     "mean ± std": text, "n_folds": n,
                     "direction": "higher" if metric == "PCC" else "lower"})
    return rows
