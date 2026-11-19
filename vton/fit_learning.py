"""Kıyafet ölçü tahmini için ML düzeltme modeli (DeFacto ürün ölçü tablolarından öğrenir).

Girdi: `evaluation.garment_size_comparisons` satırları (ürün × beden × ölçü). Hedef, sistemin fiziksel tahmini
(`pred_cm`) ile DeFacto'nun gerçek ölçüsü (`gt_cm`) arasındaki KALINTI'dır: düzeltilmiş = tahmin + model(kalıntı).
Fizik tabanlı tahmin korunur; model yalnız sistematik sapmayı (kategori/kalıp/beden/ölçü bazında) öğrenir.

Değerlendirme dürüst olsun diye ürün bazında gruplanmış çapraz doğrulama (GroupKFold) kullanılır: aynı ürünün
bedenleri hem eğitimde hem testte bulunmaz. Raporlanan "sonra" doğruluğu, modelin hiç görmediği ürünlerdeki başarıdır.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import accuracy_summary, grouped_accuracy

CAT_FEATURES = ["measure", "category", "sub_category", "fit_type", "gender"]
NUM_FEATURES = ["pred_cm", "size_step", "elastane_pct"]
MIN_PRODUCTS = 6
MIN_ROWS = 30


def _frame(rows: Sequence[Dict[str, object]]):
    import pandas as pd

    df = pd.DataFrame(list(rows))
    for c in CAT_FEATURES:
        df[c] = df[c].fillna("bilinmiyor").astype(str)
    for c in NUM_FEATURES:
        df[c] = df[c].astype(float).fillna(0.0)
    return df


def _candidates():
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def pre():
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", StandardScaler(), NUM_FEATURES),
        ])

    return {
        "Ridge (doğrusal)": Pipeline([("pre", pre()), ("reg", Ridge(alpha=3.0))]),
        "Gradient Boosting": Pipeline([("pre", pre()), ("reg", GradientBoostingRegressor(
            n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0))]),
    }


def train_correction(rows: Sequence[Dict[str, object]], model_path: Path) -> Dict[str, object]:
    """Adayları ürün bazlı CV ile karşılaştırır, en iyisini tüm veriyle eğitip `model_path`'e kaydeder."""
    import joblib
    from sklearn.model_selection import GroupKFold

    df = _frame(rows)
    n_products = int(df["product_id"].nunique()) if len(df) else 0
    if len(df) < MIN_ROWS or n_products < MIN_PRODUCTS:
        return {"ok": False, "message": f"Yetersiz veri: {n_products} ürün / {len(df)} ölçüm. "
                                        f"En az {MIN_PRODUCTS} ürün ve {MIN_ROWS} ölçüm gerekli — önce daha fazla veri toplayın."}

    X, y = df[CAT_FEATURES + NUM_FEATURES], (df["gt_cm"] - df["pred_cm"]).to_numpy()
    groups = df["product_id"].astype(str).to_numpy()
    cv = GroupKFold(n_splits=min(5, n_products))
    results = {}
    for name, model in _candidates().items():
        oof = np.zeros(len(df))
        for tr, te in cv.split(X, y, groups):
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict(X.iloc[te])
        results[name] = oof
    best = min(results, key=lambda n: float(np.abs(y - results[n]).mean()))

    corrected = df.assign(corrected_cm=df["pred_cm"] + results[best])
    recs = corrected.to_dict("records")
    report = {
        "ok": True,
        "model": best,
        "n_products": n_products,
        "n_rows": int(len(df)),
        "cv_folds": cv.get_n_splits(),
        "before": accuracy_summary(recs, "pred_cm"),
        "after": accuracy_summary(recs, "corrected_cm"),
        "candidates": {n: round(float(np.abs(y - r).mean()), 3) for n, r in results.items()},
        "by_measure_before": grouped_accuracy(recs, ("category", "measure"), "pred_cm"),
        "by_measure_after": grouped_accuracy(recs, ("category", "measure"), "corrected_cm"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    final = _candidates()[best].fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "features": CAT_FEATURES + NUM_FEATURES, "report": report}, model_path)
    report["model_path"] = str(model_path)
    return report


class GarmentCorrectionModel:
    """Kaydedilmiş düzeltme modeli. `correct(rows)` → her satır için düzeltilmiş cm."""

    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.features = bundle["features"]
        self.report = bundle.get("report", {})

    @classmethod
    def load(cls, model_path: Path) -> Optional["GarmentCorrectionModel"]:
        import joblib

        return cls(joblib.load(model_path)) if Path(model_path).exists() else None

    def correct(self, rows: Sequence[Dict[str, object]]) -> List[float]:
        if not rows:
            return []
        df = _frame(rows)
        resid = self.pipeline.predict(df[self.features])
        return [round(float(p + r), 2) if math.isfinite(p + r) else float(p)
                for p, r in zip(df["pred_cm"].to_numpy(), resid)]
