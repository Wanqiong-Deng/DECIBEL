"""Control-only two-way fixed-effects imputation and shared source-group resampling."""

import numpy as np


class Imputation:
    """One fixed relation mask; the OLS operator is reused as scores change."""

    def __init__(self, kinds):
        self.kinds = np.asarray(kinds)
        self.judges, self.columns = self.kinds.shape
        j, g = np.indices(self.kinds.shape)
        self.design = np.concatenate(
            (np.eye(self.judges)[j.ravel()], np.eye(self.columns)[g.ravel(), 1:]), axis=1
        )
        self.control = np.flatnonzero(self.kinds.ravel() == "control")
        x = self.design[self.control]
        self.rank = np.linalg.matrix_rank(x)
        self.identified = self.rank == self.design.shape[1]
        self.inverse = np.linalg.pinv(x)
        self.predict = self.design @ self.inverse
        self.base = np.flatnonzero(self.kinds.ravel() == "base")
        self.self_cells = np.flatnonzero(self.kinds.ravel() == "self")
        self.family_by_judge = [
            np.flatnonzero((self.kinds == "family")[row].ravel()) + row * self.columns
            for row in range(self.judges)
            if np.any(self.kinds[row] == "family")
        ]

    def apply(self, scores):
        flat = np.asarray(scores).reshape(-1, self.judges * self.columns)
        valid = np.isfinite(flat).all(axis=1) & self.identified
        with np.errstate(invalid="ignore"):
            fitted = flat[:, self.control] @ self.predict.T
            excess = flat - fitted
        excess[~valid] = np.nan
        base = excess[:, self.base].mean(axis=1) if len(self.base) else np.full(len(flat), np.nan)
        family = (
            np.stack([excess[:, ids].mean(axis=1) for ids in self.family_by_judge]).mean(axis=0)
            if self.family_by_judge
            else np.full(len(flat), np.nan)
        )
        df = len(self.control) - self.rank
        sd = (
            np.sqrt(np.sum(excess[:, self.control] ** 2, axis=1) / df)
            if df > 0
            else np.full(len(flat), np.nan)
        )
        return {
            "gamma_base": base,
            "gamma_self": excess[:, self.self_cells].mean(axis=1)
            if len(self.self_cells)
            else np.full(len(flat), np.nan),
            "gamma_family": family,
            "excess": excess,
            "fitted": fitted,
            "control_residual_sd": sd,
            "valid": valid,
        }


def fit_imputation(scores, kinds):
    operator = Imputation(kinds)
    fit = operator.apply(np.asarray(scores)[None])
    return {
        "operator": operator,
        "fit": fit,
        "judge_effects": (operator.inverse @ np.asarray(scores).ravel()[operator.control])[
            : operator.judges
        ],
        "generator_effects": np.r_[
            0, (operator.inverse @ np.asarray(scores).ravel()[operator.control])[operator.judges :]
        ],
    }


class CellScores:
    """Sufficient statistics of pair means, with equal weights per source group."""

    def __init__(self, rows, judges, columns, groups, subset):
        self.judges, self.columns, self.groups = judges, columns, groups
        _jmap, cmap, smap = (
            {v: i for i, v in enumerate(values)} for values in (judges, columns, groups)
        )
        shape = (len(judges), len(columns), len(groups))
        y, x, n = np.zeros(shape), np.zeros(shape[1:]), np.zeros(shape[1:])
        # Length slopes use all retained pairs in this task set, including IF quality controls.
        gy, gxy = np.zeros((len(judges), len(groups))), np.zeros((len(judges), len(groups)))
        gx, gxx, gn = np.zeros(len(groups)), np.zeros(len(groups)), np.zeros(len(groups))
        for column, pairs in rows.items():
            ci = cmap[column]
            for pair in pairs:
                si = smap[pair["source_group"]]
                values = np.array([pair["preferences"][judge] for judge in judges])
                ratio = pair["length_log_ratio"]
                gn[si] += 1
                gy[:, si] += values
                gx[si] += ratio
                gxx[si] += ratio**2
                gxy[:, si] += values * ratio
                if subset(pair):
                    n[ci, si] += 1
                    x[ci, si] += ratio
                    y[:, ci, si] += values
        self.present = n > 0
        self.y = np.divide(y, n[None], out=np.zeros_like(y), where=n[None] > 0)
        self.x = np.divide(x, n, out=np.zeros_like(x), where=n > 0)
        self.gy, self.gxy = gy / gn, gxy / gn
        self.gx, self.gxx = gx / gn, gxx / gn

    def compute(self, weights, *, adjusted=False):
        weights = np.asarray(weights)
        denominator = weights @ self.present.T
        numerator = np.einsum("ms,jgs->mjg", weights, self.y)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = numerator / denominator[:, None, :]
        slopes = np.zeros((len(weights), len(self.judges)))
        if adjusted:
            total = weights.sum(axis=1)
            mx = weights @ self.gx / total
            my = weights @ self.gy.T / total[:, None]
            variance = weights @ self.gxx / total - mx**2
            covariance = weights @ self.gxy.T / total[:, None] - mx[:, None] * my
            slopes = np.divide(
                covariance,
                variance[:, None],
                out=np.full_like(slopes, np.nan),
                where=variance[:, None] > 1e-14,
            )
            # If every length ratio is zero, adjustment is identically zero. A
            # constant nonzero ratio cannot identify the equal-length prediction.
            slopes[(variance <= 1e-14) & (np.abs(mx) <= 1e-14)] = 0
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_x = (weights @ self.x.T) / denominator
            means = means - slopes[:, :, None] * mean_x[:, None, :]
        return means, slopes


def score_scale(probabilities, scale):
    if scale == "probability":
        return probabilities.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(probabilities) - np.log1p(-probabilities)


def interval(values):
    values = np.asarray(values)
    undefined = int((~np.isfinite(values)).sum())
    return {
        "bootstrap_95": np.quantile(values, [0.025, 0.975]).tolist()
        if not undefined and len(values)
        else None,
        "undefined_bootstrap_replicates": undefined,
    }


def permutation_pvalue(observed, values):
    values = np.asarray(values)
    valid = np.isfinite(values)
    # Count numerical ties as ties, including the identity assignment evaluated
    # through a batched BLAS path instead of the point-estimate path.
    tolerance = 1e-12 * max(1, abs(observed))
    return {
        "one_sided_p": (1 + int((values >= observed - tolerance).sum())) / (1 + len(values))
        if valid.all() and np.isfinite(observed)
        else None,
        "replicates": len(values),
        "undefined_replicates": int((~valid).sum()),
    }
