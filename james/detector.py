from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .features import VocabMaps

HID_POSITION = "at"          # residual state AT the mention's first sub-token
PCA_GRID = (32, 93, 256)
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FORMAT_VERSION = 1


@dataclass
class James:
    """A fitted JAMES detector (PCA float32 as fitted, everything else float64).

    Attributes:
        hid_layer: Hidden-state index ``l*`` (0 = embeddings) of the decoding state.
        pca_mean, pca_components: ``[d]``, ``[q, d]`` (``h_m = (h - mean) @ components.T``).
        scaler_mean, scaler_scale, coef, intercept: Standardization and logistic regression
            over ``[h_m, v_m]`` (``coef`` ``[F]``, ``intercept`` scalar).
        n_layers: ``L`` of the visual evidence.
        maps: Single-token CHAIR word / class forms of the model's tokenizer.
        meta: Free-form provenance (model id, C, CV AUROC, protocol, metrics).
    """

    hid_layer: int
    pca_mean: np.ndarray
    pca_components: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float
    n_layers: int
    maps: VocabMaps
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for k in ("pca_mean", "pca_components", "scaler_mean", "scaler_scale", "coef"):
            setattr(self, k, np.ascontiguousarray(getattr(self, k)))

    @property
    def q(self) -> int:
        return int(self.pca_components.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.coef.shape[0])

    def design(self, hidden: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """``[n, F]`` from the raw decoding states ``[n, d]`` and the lens vectors ``[n, 5 L + 2]``."""
        # exactly sklearn's PCA.transform (X C^T - mean C^T, in the fitted precision, float32): the classifier
        # was trained on these values, including their rounding on large residuals (Gemma)
        dt = self.pca_components.dtype
        C = self.pca_components.T
        h = (np.asarray(hidden, dt) @ C - (self.pca_mean.reshape(1, -1) @ C)).astype(np.float64)
        X = np.concatenate([h, np.asarray(lens, np.float64)], 1)
        if X.shape[1] != self.n_features:
            raise ValueError(f"{X.shape[1]} features, the detector expects {self.n_features}")
        return X

    def decision(self, X: np.ndarray) -> np.ndarray:
        """Logit of p(grounded)."""
        X = np.where(np.isfinite(X), X, self.scaler_mean)   # missing values -> calibration mean
        return ((X - self.scaler_mean) / self.scaler_scale) @ self.coef + self.intercept

    def p_grounded(self, hidden: np.ndarray, lens: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.decision(self.design(hidden, lens))))

    def hallucination_score(self, hidden: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """``1 - p(grounded)`` per mention: higher = more likely hallucinated."""
        return 1.0 - self.p_grounded(hidden, lens)

    # -- serialization ------------------------------------------------------- #
    def save(self, directory: str | Path) -> None:
        from safetensors.numpy import save_file

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        save_file({"pca_mean": self.pca_mean, "pca_components": self.pca_components, "scaler_mean": self.scaler_mean,
                   "scaler_scale": self.scaler_scale, "coef": self.coef, "intercept": np.array([self.intercept])},
                  str(d / "james.safetensors"), metadata={"format": "james", "version": str(FORMAT_VERSION)})
        cfg = {"format_version": FORMAT_VERSION, "hid_position": HID_POSITION, "hid_layer": self.hid_layer, "pca_components": self.q,
               "n_layers": self.n_layers, "n_features": self.n_features,
               "feature_layout": ["pca(h_m)", f"cells[{self.n_layers}x4: word_top1, word_top5, class_top1, class_top5]",
                                  "flags[word_single_token, class_single_token]", f"c_o[{self.n_layers}]"],
               "label": "1 = grounded; hallucination score = 1 - p(grounded)", "meta": self.meta}
        (d / "james_config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        (d / "vocab_maps.json").write_text(json.dumps(self.maps.to_json()) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> James:
        """``directory``: a local checkpoint or a Hub repo id (e.g. ``aimagelab/JAMES-Qwen3.5-4b``)."""
        from safetensors.numpy import load_file

        from .hub import resolve

        d = resolve(directory)
        t = load_file(str(d / "james.safetensors"))
        cfg = json.loads((d / "james_config.json").read_text())
        if cfg["format_version"] != FORMAT_VERSION:
            raise ValueError(f"{d}: format version {cfg['format_version']} != {FORMAT_VERSION}")
        maps = VocabMaps.from_json(json.loads((d / "vocab_maps.json").read_text()))
        return cls(hid_layer=cfg["hid_layer"], pca_mean=t["pca_mean"], pca_components=t["pca_components"],
                   scaler_mean=t["scaler_mean"], scaler_scale=t["scaler_scale"], coef=t["coef"],
                   intercept=float(t["intercept"][0]), n_layers=cfg["n_layers"], maps=maps, meta=cfg.get("meta", {}))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def _nanfill(x: np.ndarray) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.nan)
    with np.errstate(all="ignore"):
        mu = np.nan_to_num(np.nanmean(x, axis=0, keepdims=True))
    return np.where(np.isnan(x), mu, x)


def fit_lr(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, grid: tuple[float, ...] = C_GRID, max_iter: int = 10000):
    """Standardize + logistic regression, ``C`` by image-grouped 5-fold CV AUROC.
    Returns ``(pipeline, cv_auroc, C)``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best = (-1.0, None)
    for C in grid:
        aucs = []
        for tr, va in GroupKFold(5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter)).fit(X[tr], y[tr])
            if len(np.unique(y[va])) == 2:
                aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        if np.mean(aucs) > best[0]:
            best = (float(np.mean(aucs)), C)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=max_iter)).fit(X, y)
    return model, best[0], best[1]


def select_hidden(hidden_by_layer: np.ndarray, y: np.ndarray, groups: np.ndarray, *, ks: tuple[int, ...] = PCA_GRID,
                  layers: list[int] | None = None, log: Any = print) -> tuple[int, int, float]:
    """``(l*, q, cv)``: the hidden-state index and PCA size whose PCA features alone give
    the best calibration CV AUROC. ``hidden_by_layer`` is ``[n_hs, n, d]``."""
    from sklearn.decomposition import PCA

    best = (-1.0, None)
    layers = list(range(hidden_by_layer.shape[0])) if layers is None else layers
    t0 = time.time()
    for l in layers:
        Z = PCA(n_components=max(ks), random_state=0).fit_transform(np.asarray(hidden_by_layer[l], np.float32))
        for k in ks:
            _, cv, _ = fit_lr(Z[:, :k], y, groups, max_iter=5000)
            if cv > best[0]:
                best = (cv, (l, k))
        log(f"HID layer {l}: best so far {best} [{time.time() - t0:.0f}s]")
    (l, k), cv = best[1], best[0]
    return l, k, cv


def fit(hidden_by_layer: np.ndarray, lens: np.ndarray, y: np.ndarray, groups: np.ndarray, maps: VocabMaps, n_layers: int,
        *, hid_layer: int | None = None, q: int | None = None, meta: dict | None = None, log: Any = print) -> James:
    """Fit JAMES on calibration mentions.

    Args:
        hidden_by_layer: ``[n_hs, n, d]`` decoding states of the mentions at every hidden-state
            index (only ``[hid_layer]`` is needed when ``hid_layer`` and ``q`` are given).
        lens: ``[n, 5 L + 2]`` visual-evidence vectors.
        y: 1 grounded / 0 hallucinated.
        groups: Image id of every mention (CV folds never split an image).
    """
    from sklearn.decomposition import PCA

    cv_hid = None
    if hid_layer is None or q is None:
        hid_layer, q, cv_hid = select_hidden(hidden_by_layer, y, groups, log=log)
    H = np.asarray(hidden_by_layer[hid_layer], np.float32)
    pca = PCA(n_components=q, random_state=0).fit(H)
    X = _nanfill(np.concatenate([pca.transform(H), lens], 1).astype(np.float64))
    model, cv, C = fit_lr(X, y, groups)
    sc, lr = model.steps[0][1], model.steps[1][1]
    log(f"JAMES: l*={hid_layer} q={q} C={C} calibration CV AUROC {cv:.4f}")
    return James(hid_layer=int(hid_layer), pca_mean=pca.mean_, pca_components=pca.components_,
                 scaler_mean=sc.mean_.astype(np.float64), scaler_scale=sc.scale_.astype(np.float64),
                 coef=lr.coef_[0].astype(np.float64), intercept=float(lr.intercept_[0]), n_layers=n_layers, maps=maps,
                 meta={**(meta or {}), "C": C, "cv_auroc": cv, "cv_auroc_hidden_only": cv_hid})
