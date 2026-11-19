"""Çapa + Kademe: kıyafet ölçüsü tahmininin ikinci kuşak mantığı.

Gözlem (DeFacto, 350 ürün, 4378 ölçüm): beden aralıkları (grading) ürünler arasında neredeyse SABİT
(üst giyim göğüs düz eni +2,35 cm/beden, σ≈0,3; boy +1,0 cm/beden, σ≈0,1). Tek bir bedenin gerçek ölçüsü
bilinirse kalan bedenler ±%5 içinde %95 isabetle bulunur. Eski fizik (beden referans vücudu + kalıp bolluğu)
her bedeni ayrı ayrı tahmin ettiği için ürünün kendine özgü kesimini (aynı "Regular" etiketli iki ürün arasında
6–8 cm fark) hiç göremiyordu.

Yeni tahmin:
    ölçü(beden) = çapa  +  kademe[kategori, ölçü, beden sistemi] × (beden − mankenin bedeni)
- kademe: veri setinden öğrenilen medyan beden aralığı (harf / EU 34-36-38 / jean inç sistemleri ayrı)
- çapa  : mankenin GİYDİĞİ bedenin ölçüsü. Öğrenen model (ürün bazlı CV) şu kanıtlardan tahmin eder:
          fotoğraftan ölçülen görünür en/boy (manken boyuyla ölçeklenmiş, `photo_measure`), mankenin vücut
          ölçüleri, kalıp, kumaş, eski fizik tahmini.
Ürünün ölçü tablosu varsa (DeFacto) tablo zaten kesindir; bu model tablo OLMAYAN ürünler (Trendyol, kullanıcı
yüklemesi) içindir ve DeFacto verisinde tablo saklanarak dürüstçe ölçülür.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evaluation import accuracy_summary, grouped_accuracy
from .paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "out" / "models" / "anchor_grade.joblib"
_ALPHA = ("XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL", "4XL", "5XL")
DEFAULT_WORN_POS = {"alpha": 2.0, "eu": 18.0, "inch": 28.0}   # S, 36, 28
_ALPHA_ALIAS = {"2XL": "XXL", "3XL": "XXXL", "2XS": "XXS"}

CAT_FEATURES = ["measure", "category", "sub_category", "fit_type", "gender"]
NUM_FEATURES = ["phys_anchor", "elastane_pct", "model_height", "model_chest", "model_waist", "model_hip",
                "ph_main", "ph_quality", "ph_length", "ph_w_025", "ph_w_040", "ph_w_055", "ph_w_070",
                "ph_w_085", "ph_hem_w", "ph_below_hip", "ph_waist_w", "ph_hip_w", "ph_thigh_w",
                "ph_rise_above_hip", "ph_chest_w", "ph_frontal",
                "body_w_chest", "body_w_waist", "body_w_hip", "ex_main", "ex_chest", "ex_waist", "ex_hip",
                "phys_flat_guess", "fl_w10", "fl_w30", "fl_w50", "fl_w70", "fl_w90", "fl_wmax", "fl_aspect",
                "flat_quality"]
# Ölçü başına en ilgili fotoğraf ölçümü (tek sütunda: model ölçüler arası ortak örüntüyü daha kolay öğrenir)
_MAIN_PHOTO = {("upper_body", "chest_width_cm"): "ph_w_040", ("upper_body", "length_cm"): "ph_length",
               ("lower_body", "waist_width_cm"): "ph_waist_w", ("lower_body", "hip_width_cm"): "ph_hip_w",
               ("lower_body", "length_cm"): "ph_length", ("full_body", "chest_width_cm"): "ph_chest_w",
               ("full_body", "waist_width_cm"): "ph_waist_w", ("full_body", "hip_width_cm"): "ph_hip_w",
               ("full_body", "length_cm"): "ph_length"}


# ---------------------------------------------------------------------------
# Beden sistemi
# ---------------------------------------------------------------------------
def size_position(label: object) -> Tuple[str, Optional[float]]:
    """Etiket → (sistem, konum). Harf: sıra; EU (32–56 çift): sayı/2; jean inç (24–40): sayı.
    'Beden 31 - Boy 32' → inç 31. Aynı sistem içindeki fark = beden adımı."""
    t = str(label or "").strip().upper()
    t = _ALPHA_ALIAS.get(t, t)
    if t in _ALPHA:
        return "alpha", float(_ALPHA.index(t))
    m = re.search(r"(\d{2})", t)
    if not m:
        return "unknown", None
    n = float(m.group(1))
    if 24 <= n <= 40 and ("BEDEN" in t or "BOY" in t or n % 2 == 1 or n <= 31):
        return "inch", n
    return ("eu", n / 2.0) if 30 <= n <= 60 else ("inch", n)


def learn_grades(df) -> Dict[Tuple[str, str, str], float]:
    """(kategori, ölçü, sistem) → beden adımı başına cm (ürün içi eğimlerin medyanı)."""
    grades: Dict[Tuple[str, str, str], List[float]] = {}
    for (pid, measure), g in df.groupby(["product_id", "measure"]):
        g = g.dropna(subset=["pos", "gt_cm"])
        if len(g) < 3 or g["pos"].nunique() < 3 or g["system"].nunique() != 1:
            continue
        slope = float(np.polyfit(g["pos"].to_numpy(float), g["gt_cm"].to_numpy(float), 1)[0])
        grades.setdefault((g["category"].iloc[0], measure, g["system"].iloc[0]), []).append(slope)
    out = {k: float(np.median(v)) for k, v in grades.items() if len(v) >= 3}
    # sistem bilinmiyorsa kategori/ölçü medyanı (harf eşdeğeri)
    for (cat, meas, sys_), v in list(out.items()):
        out.setdefault((cat, meas, "*"), v if sys_ == "alpha" else out.get((cat, meas, "alpha"), v))
    return out


def grade_of(grades: Dict, category: str, measure: str, system: str) -> float:
    return grades.get((category, measure, system), grades.get((category, measure, "*"), 0.0))


def add_body_excess(df):
    """Fiziksel öznitelikler: mankenin çevrelerinden ANSUR elipsiyle önden görünür vücut eni (cm) ve kıyafetin
    fotoğraftaki görünür eninin bu enden TAŞMASI. Dar kıyafet vücudu sarar (taşma≈0, düz en≈çevre/2); bol
    kıyafette taşma doğrudan bolluğun izidir. Tahmini düz en = vücut çevresi/2 + max(taşma, 0)."""
    from .models.ansur import Ansur3DTo2DConverter

    conv = Ansur3DTo2DConverter()
    def width(circ, part, gender):
        try:
            return conv.circumference_to_width(float(circ), part, gender=gender) if circ and circ == circ else np.nan
        except Exception:
            return np.nan
    g = df["gender"].astype(str)
    df["body_w_chest"] = [width(c, "chest", x) for c, x in zip(df["model_chest"], g)]
    df["body_w_waist"] = [width(c, "waist", x) for c, x in zip(df["model_waist"], g)]
    df["body_w_hip"] = [width(c, "hips", x) for c, x in zip(df["model_hip"], g)]
    upper = df["category"] == "upper_body"
    lower = df["category"] == "lower_body"
    chest_vis = np.where(upper, df[["ph_w_040", "ph_w_055"]].max(axis=1), df["ph_chest_w"])
    waist_vis = np.where(upper, df["ph_w_070"], df["ph_waist_w"])
    df["ex_chest"] = chest_vis - df["body_w_chest"]
    df["ex_waist"] = np.where(lower, df["ph_waist_w"] - df["body_w_hip"], waist_vis - df["body_w_waist"])
    df["ex_hip"] = df["ph_hip_w"] - df["body_w_hip"]
    main_ex = {"chest_width_cm": "ex_chest", "waist_width_cm": "ex_waist", "hip_width_cm": "ex_hip"}
    df["ex_main"] = [r.get(main_ex.get(m, ""), np.nan) for r, m in
                     zip(df[["ex_chest", "ex_waist", "ex_hip"]].to_dict("records"), df["measure"])]
    circ = {"chest_width_cm": "model_chest", "waist_width_cm": "model_waist", "hip_width_cm": "model_hip"}
    base = [r.get(circ.get(m, ""), np.nan) for r, m in
            zip(df[["model_chest", "model_waist", "model_hip"]].to_dict("records"), df["measure"])]
    df["phys_flat_guess"] = np.asarray(base, float) / 2.0 + np.clip(df["ex_main"].to_numpy(float), 0, None)
    return df


# ---------------------------------------------------------------------------
# Veri hazırlama
# ---------------------------------------------------------------------------
def build_frame(comparison_rows: Sequence[Dict[str, object]], gt_by_pid: Dict[str, dict],
                photo_by_pid: Dict[str, Dict[str, object]]):
    """Benchmark satırları + ürün meta + fotoğraf öznitelikleri → model çerçevesi (satır = ürün × beden × ölçü)."""
    import pandas as pd

    df = pd.DataFrame(list(comparison_rows))
    df["product_id"] = df["product_id"].astype(str)
    sp = df["size_raw"].map(size_position)
    df["system"], df["pos"] = sp.map(lambda t: t[0]), sp.map(lambda t: t[1])
    meta = []
    for pid in df["product_id"].unique():
        gt = gt_by_pid.get(pid, {})
        mg = gt.get("model_gt") or {}
        sys_w, pos_w = size_position(mg.get("worn_size_raw"))
        row = {"product_id": pid, "worn_system": sys_w, "worn_pos": pos_w,
               "model_height": mg.get("height_cm"), "model_chest": mg.get("chest_cm"),
               "model_waist": mg.get("waist_cm"), "model_hip": mg.get("hip_cm")}
        row.update({k: v for k, v in (photo_by_pid.get(pid) or {}).items()
                    if k.startswith(("ph_", "fl_")) or k == "flat_quality"})
        meta.append(row)
    df = df.merge(pd.DataFrame(meta), on="product_id", how="left")
    for c in NUM_FEATURES:
        if c not in df:
            df[c] = np.nan
    df = add_body_excess(df)
    df["ph_main"] = [r.get(_MAIN_PHOTO.get((r["category"], r["measure"]), ""), np.nan)
                     for r in df[["category", "measure"] + [c for c in df.columns if c.startswith("ph_")]].to_dict("records")]
    # Manken bedeni yazılmamış ürünler: veri setinde en sık giyilen beden (S / 36 / 28) varsayılır
    unknown = df["worn_system"].isin(["unknown"]) | df["worn_pos"].isna()
    df.loc[unknown, "worn_system"] = df.loc[unknown, "system"]
    df.loc[unknown, "worn_pos"] = df.loc[unknown, "system"].map(DEFAULT_WORN_POS)
    # mankenin bedeninden uzaklık (aynı sistem); farklı sistem → normalize beden adımı
    same = df["system"] == df["worn_system"]
    df["delta"] = np.where(same, df["pos"] - df["worn_pos"], np.nan)
    # fizik tahmininin mankenin bedenindeki değeri (çapa özniteliği) = pred − fizik adımı × size_step farkı
    worn_step = df.groupby(["product_id", "measure"]).apply(
        lambda g: g.loc[g["delta"].abs().idxmin(), "size_step"] if g["delta"].notna().any() else 0.0,
        include_groups=False).rename("worn_step")
    df = df.merge(worn_step.reset_index(), on=["product_id", "measure"], how="left")
    phys_slope = df.groupby(["category", "measure"]).apply(
        lambda g: np.polyfit(g["size_step"], g["pred_cm"], 1)[0] if g["size_step"].nunique() > 1 else 0.0,
        include_groups=False).rename("phys_slope")
    df = df.merge(phys_slope.reset_index(), on=["category", "measure"], how="left")
    df["phys_anchor"] = df["pred_cm"] - df["phys_slope"] * (df["size_step"] - df["worn_step"])
    for c in CAT_FEATURES:
        df[c] = df[c].fillna("bilinmiyor").astype(str)
    return df


def is_photo_feature(col: str) -> bool:
    """Fotoğraftan türeyen öznitelik (manken fotoğrafı, düz zemin biçimi, taşma)."""
    return col.startswith(("ph_", "ex_", "fl_")) or col in ("phys_flat_guess", "flat_quality")


def _anchor_targets(df):
    """Ürün × ölçü başına çapa hedefi: mankenin bedenindeki gerçek ölçü (yoksa en yakın bedenden kademeyle)."""
    return df[df["delta"].notna()].copy()


def _pipeline(num_cols: Sequence[str] = tuple(NUM_FEATURES)):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", "passthrough", list(num_cols)),
    ])
    # Ayar: ürün bazlı CV ile seçildi (max_leaf_nodes=15, min_samples_leaf=20; derin ağaçlar az veride ezberliyor)
    return Pipeline([("pre", pre), ("reg", HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.03, max_depth=None, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=2.0, random_state=0))])


def _fit_predict(train, test, grades, use_photo: bool = True):
    """Çapa modelini train'deki (ürün, ölçü) çapalarına göre eğitir; test satırlarını çapa + kademe ile tahmin eder.
    Eğitim hedefi: her satırın gerçek değerinden kademeyle mankenin bedenine geri taşınmış 'gözlenen çapa'
    (tüm bedenler çapayı ayrı ayrı gözler → gürültü ortalanır)."""
    cols = NUM_FEATURES if use_photo else [c for c in NUM_FEATURES if not is_photo_feature(c)]
    tr = train[train["delta"].notna()].copy()
    g_tr = np.array([grade_of(grades, c, m, s) for c, m, s in zip(tr["category"], tr["measure"], tr["system"])])
    tr["anchor_obs"] = tr["gt_cm"] - g_tr * tr["delta"]
    model = _pipeline(cols)
    model.fit(tr[CAT_FEATURES + cols], tr["anchor_obs"].to_numpy(float))
    anchor = model.predict(test[CAT_FEATURES + cols])
    g_te = np.array([grade_of(grades, c, m, s) for c, m, s in zip(test["category"], test["measure"], test["system"])])
    delta = test["delta"].to_numpy(float)
    # farklı beden sistemi: fizik adımı farkını kullan
    delta = np.where(np.isfinite(delta), delta, (test["size_step"] - test["worn_step"]).to_numpy(float))
    return anchor + g_te * delta, model


def evaluate_and_train(df, model_path: Path = MODEL_PATH, n_splits: int = 5) -> Dict[str, object]:
    """Ürün bazlı CV: fizik vs çapa+kademe (fotoğrafsız) vs çapa+kademe (fotoğraflı). En iyiyi tüm veriyle kaydeder."""
    import joblib
    from sklearn.model_selection import GroupKFold

    groups = df["product_id"].to_numpy()
    cv = GroupKFold(n_splits=min(n_splits, df["product_id"].nunique()))
    preds = {"photo": np.full(len(df), np.nan), "nophoto": np.full(len(df), np.nan)}
    for tr, te in cv.split(df, groups=groups):
        grades = learn_grades(df.iloc[tr])
        for key, use in (("photo", True), ("nophoto", False)):
            p, _ = _fit_predict(df.iloc[tr], df.iloc[te], grades, use_photo=use)
            preds[key][te] = p
    recs = df.assign(ag_photo=preds["photo"], ag_nophoto=preds["nophoto"]).to_dict("records")
    report = {
        "ok": True,
        "n_products": int(df["product_id"].nunique()), "n_rows": int(len(df)), "cv_folds": cv.get_n_splits(),
        "physics": accuracy_summary(recs, "pred_cm"),
        "anchor_grade_nophoto": accuracy_summary(recs, "ag_nophoto"),
        "anchor_grade_photo": accuracy_summary(recs, "ag_photo"),
        "by_measure_photo": grouped_accuracy(recs, ("category", "measure"), "ag_photo"),
        "by_measure_physics": grouped_accuracy(recs, ("category", "measure"), "pred_cm"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    grades = learn_grades(df)
    _, final = _fit_predict(df, df.head(1), grades, use_photo=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    phys_slope = {k: float(v) for k, v in df.groupby(["category", "measure"])["phys_slope"].first().items()}
    joblib.dump({"pipeline": final, "grades": grades, "phys_slope": phys_slope, "report": report}, model_path)
    report["model_path"] = str(model_path)
    report["oof"] = preds
    return report


class AnchorGradeModel:
    """Kaydedilmiş çapa + kademe modeli (uygulama içinde tablo olmayan ürünler için)."""

    def __init__(self, bundle: dict):
        self.pipeline, self.grades, self.report = bundle["pipeline"], bundle["grades"], bundle.get("report", {})
        self.phys_slope = bundle.get("phys_slope", {})

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> Optional["AnchorGradeModel"]:
        import joblib

        return cls(joblib.load(path)) if Path(path).exists() else None

    def predict(self, base: Dict[str, object], photo: Dict[str, object], measures: Dict[str, float],
                size_delta: float) -> Dict[str, float]:
        """base: category, sub_category, fit_type, gender, elastane_pct, model_* ; photo: ph_* öznitelikleri;
        measures: ölçü → mankenin bedenindeki fizik tahmini (phys_anchor); size_delta: seçilen − manken (harf adımı)."""
        import pandas as pd

        rows = []
        for measure, phys in measures.items():
            r = {**{c: np.nan for c in NUM_FEATURES}, **base, **photo, "measure": measure, "phys_anchor": phys}
            r["ph_main"] = photo.get(_MAIN_PHOTO.get((base.get("category"), measure), ""), np.nan)
            rows.append(r)
        X = pd.DataFrame(rows)
        for c in NUM_FEATURES:
            if c not in X:
                X[c] = np.nan
        X[[c for c in NUM_FEATURES]] = X[NUM_FEATURES].apply(pd.to_numeric, errors="coerce")
        X = add_body_excess(X)
        for c in CAT_FEATURES:
            X[c] = X[c].fillna("bilinmiyor").astype(str)
        anchor = self.pipeline.predict(X[CAT_FEATURES + NUM_FEATURES])
        out = {}
        for (measure, _), a in zip(measures.items(), anchor):
            g = grade_of(self.grades, str(base.get("category")), measure, "alpha")
            v = float(a + g * size_delta)
            out[measure] = round(v, 2) if math.isfinite(v) else None
        return out
