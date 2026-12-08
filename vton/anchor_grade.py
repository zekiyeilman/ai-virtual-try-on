"""Manken Bedeni + Beden Farkı: kıyafet ölçüsü tahmininin ikinci kuşak mantığı.

Gözlem (DeFacto, 350 ürün, 4378 ölçüm): beden aralıkları (grading) ürünler arasında neredeyse SABİT
(üst giyim göğüs düz eni +2,35 cm/beden, σ≈0,3; boy +1,0 cm/beden, σ≈0,1). Tek bir bedenin gerçek ölçüsü
bilinirse kalan bedenler ±%5 içinde %95 isabetle bulunur. Eski fizik (beden referans vücudu + kalıp bolluğu)
her bedeni ayrı ayrı tahmin ettiği için ürünün kendine özgü kesimini (aynı "Regular" etiketli iki ürün arasında
6–8 cm fark) hiç göremiyordu.

Yeni tahmin:
    ölçü(beden) = manken bedeninin ölçüsü  +  beden farkı[kategori, ölçü, beden sistemi] × (beden − mankenin bedeni)
Terimler (kodda `anchor` / `grade` adlarıyla geçer; arayüzde "Manken Bedeni + Beden Farkı"):
- beden farkı (kademe, grade): veri setinden öğrenilen medyan beden aralığı (harf / EU 34-36-38 / jean inç sistemleri ayrı)
- manken bedeninin ölçüsü (çapa, anchor): mankenin GİYDİĞİ bedenin ölçüsü. Öğrenen model (ürün bazlı CV) şu kanıtlardan tahmin eder:
          fotoğraftan ölçülen görünür en/boy (manken boyuyla ölçeklenmiş, `photo_measure`), mankenin vücut
          ölçüleri, kalıp, kumaş, eski fizik tahmini.
Ürünün ölçü tablosu varsa (DeFacto) tablo zaten kesindir; bu model tablo OLMAYAN ürünler (Trendyol, kullanıcı
yüklemesi) içindir ve DeFacto verisinde tablo saklanarak dürüstçe ölçülür.
"""
from __future__ import annotations

import json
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
# DINOv2 görsel gömme sütunları (photo_embed.py): ef_* düz zemin, em_* manken. Modelde PCA ile indirgenir.
EMB_PREFIXES = ("ef_", "em_")
EMB_PCA_DIM = 32

# Ürün adındaki kalıp / boy kelimeleri (Türkçe harfler katlanmış: ı→i, ş→s …). Ad yoksa hepsi 0.
NAME_KEYWORDS = {
    "kw_wide": r"wide|genis paca|palazzo", "kw_crop": r"\bcrop", "kw_oversize": r"oversize|boyfriend|relax|rahat|bol kesim|loose",
    "kw_slim": r"slim|dar kesim", "kw_skinny": r"skinny|tayt|legging", "kw_straight": r"straight|duz paca|regular",
    "kw_mom": r"\bmom\b", "kw_flare": r"flare|ispanyol|bootcut", "kw_balloon": r"balloon|barrel|baggy",
    "kw_culotte": r"culotte|kapri|capri", "kw_cigarette": r"sigaret|cigarette|carrot|havuc",
    "kw_high_rise": r"yuksek bel|high rise|high waist", "kw_low_rise": r"dusuk bel|low rise",
    "kw_mid_rise": r"orta bel|mid rise", "kw_mini": r"\bmini\b", "kw_midi": r"\bmidi\b", "kw_maxi": r"maxi|uzun elbise|uzun etek",
    "kw_short_sleeve": r"kisa kollu|t-shirt|tisort", "kw_long_sleeve": r"uzun kollu", "kw_sleeveless": r"kolsuz|askili|atlet",
    "kw_shorts": r"\bsort\b|bermuda", "kw_jogger": r"jogger|esofman", "kw_knit": r"triko|kazak|hirka",
    "kw_shirt": r"gomlek", "kw_jacket": r"ceket|mont|kaban|blazer|trenc", "kw_tunic": r"tunik",
}
NAME_FEATURES = list(NAME_KEYWORDS)
KNN_FEATURES = ["knn_anchor", "knn_resid", "knn_sim"]
KNN_K = 20   # 2026-12-05 CV: 10 → 20 komşu %68,3 → %68,8
_FOLD = str.maketrans("ıİşŞçÇğĞüÜöÖ", "iissccgguuoo")


def name_flags(name: object) -> Dict[str, float]:
    t = str(name or "").translate(_FOLD).lower()
    return {k: float(bool(re.search(p, t))) for k, p in NAME_KEYWORDS.items()}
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


def harmonize_numeric_systems(df):
    """Bir ürünün sayısal bedenleri tek sistemde: içlerinde inç (tek sayı / ≤31) varsa EU sanılan çift sayılar da
    inçtir (28/30/32/34 jean). Etiket tek başına karar verince 32+ 'eu' (konum n/2), 28–30 'inch' oluyor, beden
    farkı NaN kalıp çapa hedefi ve tahmin bozuluyordu. Manken bedeni de ürünün sistemine çekilir."""
    df = df.copy()
    inch_pids = set(df.loc[df["system"] == "inch", "product_id"])
    to_inch = df["product_id"].isin(inch_pids) & (df["system"] == "eu")
    df.loc[to_inch, "pos"] = df.loc[to_inch, "pos"] * 2.0
    df.loc[to_inch, "system"] = "inch"
    w = df["product_id"].isin(inch_pids) & (df["worn_system"] == "eu")
    df.loc[w, "worn_pos"] = df.loc[w, "worn_pos"] * 2.0
    df.loc[w, "worn_system"] = "inch"
    return df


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
        table = gt.get("size_table") or {}
        code = str(gt.get("product_code") or "")
        row = {"product_id": pid, "worn_system": sys_w, "worn_pos": pos_w,
               # CV grupları: renk varyantları aynı model kodunu (ilk 7 karakter) ve aynı ölçü tablosunu paylaşır
               "family": code[:7] if len(code) >= 7 else pid,
               "pattern": json.dumps({s: {k: round(float(v), 1) for k, v in sorted(r.items())}
                                      for s, r in sorted(table.items())}, sort_keys=True) if table else pid,
               "model_height": mg.get("height_cm"), "model_chest": mg.get("chest_cm"),
               "model_waist": mg.get("waist_cm"), "model_hip": mg.get("hip_cm"),
               **name_flags(gt.get("product_name"))}
        row.update({k: v for k, v in (photo_by_pid.get(pid) or {}).items()
                    if k.startswith(("ph_", "fl_") + EMB_PREFIXES) or k == "flat_quality"})
        meta.append(row)
    meta_df = pd.DataFrame(meta)
    emb = emb_columns(meta_df)
    if emb:  # 768 sütun × ~60k satır: float32 ile bellek yarıya iner
        meta_df[emb] = meta_df[emb].astype(np.float32)
    df = df.merge(meta_df, on="product_id", how="left")
    for c in NUM_FEATURES:
        if c not in df:
            df[c] = np.nan
    df = add_body_excess(df)
    df["ph_main"] = [r.get(_MAIN_PHOTO.get((r["category"], r["measure"]), ""), np.nan)
                     for r in df[["category", "measure"] + [c for c in df.columns if c.startswith("ph_")]].to_dict("records")]
    df = harmonize_numeric_systems(df)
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


def emb_columns(df) -> List[str]:
    """Çerçevedeki görsel gömme sütunları (sıralı)."""
    return sorted(c for c in df.columns if str(c).startswith(EMB_PREFIXES))


def _anchor_targets(df):
    """Ürün × ölçü başına çapa hedefi: mankenin bedenindeki gerçek ölçü (yoksa en yakın bedenden kademeyle)."""
    return df[df["delta"].notna()].copy()


def _pipeline(num_cols: Sequence[str] = tuple(NUM_FEATURES), emb_cols: Sequence[str] = ()):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    parts = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", "passthrough", list(num_cols)),
    ]
    if emb_cols:
        # PCA yalnız eğitim katındaki ürünlerle kurulur (test ürünü sızmaz); eksik görsel = ortalama gömme
        parts.append(("emb", Pipeline([("imp", SimpleImputer(strategy="mean")),
                                       ("pca", PCA(n_components=EMB_PCA_DIM, random_state=0))]), list(emb_cols)))
    pre = ColumnTransformer(parts)
    return Pipeline([("pre", pre), ("reg", _regressor())])


def _gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _regressor():
    """Çapa regresörü. 2026-11-22 karşılaştırması (5089 ürün, kalıp bazlı 5 katlı CV, ad + benzer ürün öznitelikli):
    HistGB eski ayar %62,6 · HistGB ayarlı %65,7 · LightGBM %65,9 · CatBoost %65,9 · XGBoost %66,8 (seçildi; üçlü
    birleşim %67,2 ama 8× yavaş). XGBoost yoksa ayarlı HistGB'ye düşülür. Eğitim GPU'da (varsa), tahmin CPU'da."""
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=7, min_child_weight=5, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                            device="cuda" if _gpu_available() else "cpu", random_state=0)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.04, max_leaf_nodes=31,
                                             min_samples_leaf=30, l2_regularization=1.0, random_state=0)


def _to_cpu(model) -> None:
    """Eğitilmiş XGBoost'u CPU tahminine alır (kaydedilen model GPU'suz bilgisayarda da çalışsın)."""
    reg = getattr(model, "named_steps", {}).get("reg")
    if reg is not None and hasattr(reg, "get_xgb_params"):
        reg.set_params(device="cpu")


def _product_embeddings(df) -> Tuple[List[str], np.ndarray]:
    """Ürün başına tek gömme: [düz zemin ‖ manken], eksik parça 0, L2 normalize. Gömme yoksa sıfır vektör."""
    cols = emb_columns(df)
    first = df.drop_duplicates("product_id")
    pids = first["product_id"].astype(str).tolist()
    if not cols:
        return pids, np.zeros((len(pids), 1), np.float32)
    E = np.nan_to_num(first[cols].to_numpy(np.float32), nan=0.0)
    return pids, E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)


def knn_table(train_rows, grades):
    """Komşu tablosu: (kategori, ölçü, ürün) başına gözlenen çapa ve (çapa − fizik çapası) — yalnız verilen
    eğitim satırlarından. Çalışma anında modelle birlikte kaydedilir."""
    tr = train_rows[train_rows["delta"].notna()]
    g = np.array([grade_of(grades, c, m, s) for c, m, s in zip(tr["category"], tr["measure"], tr["system"])])
    tr = tr.assign(anchor_obs=tr["gt_cm"].to_numpy(float) - g * tr["delta"].to_numpy(float))
    tr = tr.assign(resid=tr["anchor_obs"] - tr["phys_anchor"])
    pm = tr.groupby(["category", "measure", "product_id"], as_index=False)[["anchor_obs", "resid"]].mean()
    pm["product_id"] = pm["product_id"].astype(str)
    return pm


def knn_features(rows, train_rows, grades, emb_pids: Sequence[str], E: np.ndarray, k: int = KNN_K,
                 group_of: Optional[Dict[str, str]] = None):
    """Görüntüce en benzer k EĞİTİM ürününün (aynı kategori + ölçü) gözlenen çapası → rows için öznitelik.

    - knn_anchor: benzerlik ağırlıklı çapa ortalaması (cm); knn_resid: komşuların (çapa − fizik çapası) ortalaması;
      knn_sim: ilk k benzerliğin ortalaması (güven). Ürünün kendisi komşu sayılmaz (eğitim satırlarında da):
      böylece öznitelik hiçbir zaman ürünün kendi gerçek ölçüsünü içermez. Ağırlık = max(benzerlik, 0)^4.
    group_of: ürün → grup (renk ailesi / kalıp). Verilirse aynı gruptaki ürünler de komşu sayılmaz: eğitimde
    renk kardeşinin birebir ölçüsü ipucu olmasın (testte ve başka sitelerde o kardeş yok).
    Dönüş: rows ile aynı sırada (n, 3) dizi."""
    return knn_lookup(rows, knn_table(train_rows, grades), emb_pids, E, k, group_of=group_of)


def knn_lookup(rows, pm, emb_pids: Sequence[str], E: np.ndarray, k: int = KNN_K,
               query_E: Optional[Dict[str, np.ndarray]] = None, group_of: Optional[Dict[str, str]] = None):
    """`knn_features`'ın sorgu kısmı. query_E: eğitimde olmayan ürünlerin gömmesi (çalışma anı: {"__query__": v})."""
    idx = {p: i for i, p in enumerate(emb_pids)}
    query_E = query_E or {}
    group_of = group_of or {}

    def q_vec(p):
        return query_E[p] if p in query_E else (E[idx[p]] if p in idx else None)

    out = np.full((len(rows), 3), np.nan, np.float32)
    rows_pid = rows["product_id"].astype(str).to_numpy()
    for (cat, meas), grp in pm.groupby(["category", "measure"]):
        sel = np.where((rows["category"].to_numpy() == cat) & (rows["measure"].to_numpy() == meas))[0]
        if not len(sel) or len(grp) < 3:
            continue
        t_pids = grp["product_id"].astype(str).to_numpy()
        t_ok = np.array([p in idx for p in t_pids])
        t_pids, a, r = t_pids[t_ok], grp["anchor_obs"].to_numpy(float)[t_ok], grp["resid"].to_numpy(float)[t_ok]
        if len(t_pids) < 3:
            continue
        ET = E[[idx[p] for p in t_pids]].astype(np.float32)
        q_pids = np.array([p for p in np.unique(rows_pid[sel]) if q_vec(p) is not None])
        if not len(q_pids):
            continue
        S = np.stack([q_vec(p) for p in q_pids]).astype(np.float32) @ ET.T
        S[q_pids[:, None] == t_pids[None, :]] = -np.inf          # kendisi komşu değil
        if group_of:                                              # aynı aile / kalıp da komşu değil
            q_g = np.array([group_of.get(p, p) for p in q_pids])
            t_g = np.array([group_of.get(p, p) for p in t_pids])
            S[q_g[:, None] == t_g[None, :]] = -np.inf
        kk = min(k, len(t_pids) - 1)
        if kk < 1:
            continue
        top = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        s_top = np.take_along_axis(S, top, axis=1)
        w = np.clip(np.where(np.isfinite(s_top), s_top, 0.0), 0.0, None) ** 4 + 1e-9
        feat = np.stack([(w * a[top]).sum(1) / w.sum(1), (w * r[top]).sum(1) / w.sum(1),
                         np.where(np.isfinite(s_top), s_top, np.nan).mean(1)], axis=1)
        q_idx = {p: i for i, p in enumerate(q_pids)}
        for j in sel:
            qi = q_idx.get(rows_pid[j])
            if qi is not None:
                out[j] = feat[qi]
    return out


PER_CATEGORY = True   # 2026-12-05 CV (kalıp bazlı): tek model %68,3 → kategori başına %69,2


class CategoryModel:
    """Kategori başına çapa modeli; satır kendi kategorisinin modeline gider, görülmemiş kategori `fallback`."""

    def __init__(self, models: Dict[str, object], fallback: str):
        self.models, self.fallback = models, fallback

    def predict(self, X):
        out = np.full(len(X), np.nan)
        cats = X["category"].astype(str).to_numpy()
        for c in np.unique(cats):
            sel = cats == c
            out[sel] = self.models.get(c, self.models[self.fallback]).predict(X[sel])
        return out


def _fit_one(tr, cols, emb):
    model = _pipeline(cols, emb)
    model.fit(tr[CAT_FEATURES + cols + emb], tr["anchor_obs"].to_numpy(float))
    _to_cpu(model)
    return model


def _fit_predict(train, test, grades, use_photo: bool = True, use_emb: bool = False, extra: Sequence[str] = ()):
    """Çapa modelini train'deki (ürün, ölçü) çapalarına göre eğitir; test satırlarını manken bedeni + beden farkı ile tahmin eder.
    Eğitim hedefi: her satırın gerçek değerinden kademeyle mankenin bedenine geri taşınmış 'gözlenen çapa'
    (tüm bedenler çapayı ayrı ayrı gözler → gürültü ortalanır). use_emb: DINOv2 gömmeleri (PCA) de eklenir;
    extra: ek sayısal sütunlar (ad kelimeleri, benzer ürün öznitelikleri)."""
    cols = (NUM_FEATURES if use_photo else [c for c in NUM_FEATURES if not is_photo_feature(c)]) + list(extra)
    emb = emb_columns(train) if use_emb else []
    tr = train[train["delta"].notna()].copy()
    g_tr = np.array([grade_of(grades, c, m, s) for c, m, s in zip(tr["category"], tr["measure"], tr["system"])])
    tr["anchor_obs"] = tr["gt_cm"] - g_tr * tr["delta"]
    if PER_CATEGORY:
        sizes = tr["category"].value_counts()
        model = CategoryModel({c: _fit_one(tr[tr["category"] == c], cols, emb) for c in sizes.index},
                              fallback=str(sizes.index[0]))
    else:
        model = _fit_one(tr, cols, emb)
    anchor = model.predict(test[CAT_FEATURES + cols + emb])
    g_te = np.array([grade_of(grades, c, m, s) for c, m, s in zip(test["category"], test["measure"], test["system"])])
    delta = test["delta"].to_numpy(float)
    # farklı beden sistemi: fizik adımı farkını kullan
    delta = np.where(np.isfinite(delta), delta, (test["size_step"] - test["worn_step"]).to_numpy(float))
    return anchor + g_te * delta, model


def _predict_masked(model, d_tr, d_te, grades, extra: Sequence[str]) -> np.ndarray:
    """Fotoğraflı modelin fotoğrafsız + gömmesiz sorgudaki CV tahmini: fotoğraf öznitelikleri NaN, kNN
    öznitelikleri eğitim katının (kategori, ölçü) medyanı (`AnchorGradeModel.knn_prior` ile aynı mantık)."""
    X = d_te.copy()
    for c in NUM_FEATURES:
        if is_photo_feature(c):
            X[c] = np.nan
    if set(KNN_FEATURES) & set(extra):
        med = d_tr.groupby(["category", "measure"])[KNN_FEATURES].median()
        key = list(zip(X["category"], X["measure"]))
        X[KNN_FEATURES] = med.reindex(key).to_numpy()
    anchor = model.predict(X[CAT_FEATURES + NUM_FEATURES + list(extra)])
    g = np.array([grade_of(grades, c, m, s) for c, m, s in zip(X["category"], X["measure"], X["system"])])
    delta = X["delta"].to_numpy(float)
    delta = np.where(np.isfinite(delta), delta, (X["size_step"] - X["worn_step"]).to_numpy(float))
    return anchor + g * delta


def choose_nophoto(report: Dict[str, object]) -> Optional[str]:
    """Fotoğrafsız sorgu için CV'de ±%5 isabeti yüksek olan: ayrı model ('nophoto_names') ya da uygulamadaki
    modelin fotoğrafsız hali ('deployed_nophoto'). İkisi de ölçülmediyse None."""
    a, b = report.get("anchor_grade_nophoto_names"), report.get("anchor_grade_deployed_nophoto")
    if not a or not b:
        return None
    return "nophoto_names" if a.get("hit5_pct", 0) > b.get("hit5_pct", 0) else "deployed_nophoto"


def evaluate_and_train(df, model_path: Path = MODEL_PATH, n_splits: int = 5,
                       group_col: str = "product_id") -> Dict[str, object]:
    """Gruplu CV: fizik vs çapa+kademe çeşitleri. En iyiyi tüm veriyle kaydeder.

    group_col: aynı katta tutulacak birim. "product_id" (ürün), "family" (aynı model kodu = renk varyantları
    birlikte) ya da "pattern" (aynı ölçü tablosu = aynı kalıp birlikte; görülmemiş kalıba genelleme)."""
    import joblib
    from sklearn.model_selection import GroupKFold

    if group_col not in df:
        group_col = "product_id"
    groups = df[group_col].astype(str).to_numpy()
    cv = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    has_emb = bool(emb_columns(df))
    # (anahtar, fotoğraf, gömme-PCA, ek sütunlar)
    variants = [("photo", True, False, ()), ("nophoto", False, False, ())]
    if has_emb:
        variants.append(("emb", True, True, ()))
    variants.append(("names", True, False, tuple(NAME_FEATURES)))
    variants.append(("nophoto_names", False, False, tuple(NAME_FEATURES)))   # fotoğrafsız sorgu adayı
    if has_emb:
        variants.append(("names_knn", True, False, tuple(NAME_FEATURES + KNN_FEATURES)))
    emb_pids, E = _product_embeddings(df)
    group_of = dict(zip(df["product_id"].astype(str), df[group_col].astype(str)))
    preds = {v[0]: np.full(len(df), np.nan) for v in variants}
    if has_emb:   # uygulamadaki model fotoğrafsız + gömmesiz sorulduğunda (foto NaN, kNN 'tipik komşu')
        preds["deployed_nophoto"] = np.full(len(df), np.nan)
    for tr, te in cv.split(df, groups=groups):
        grades = learn_grades(df.iloc[tr])
        d_tr, d_te = df.iloc[tr].copy(), df.iloc[te].copy()
        if has_emb:  # yalnız eğitim katındaki ürünlerle; ürün ve aynı gruptakiler komşu sayılmaz
            d_tr[KNN_FEATURES] = knn_features(d_tr, d_tr, grades, emb_pids, E, group_of=group_of)
            d_te[KNN_FEATURES] = knn_features(d_te, d_tr, grades, emb_pids, E, group_of=group_of)
        for key, use, use_emb, extra in variants:
            p, mdl = _fit_predict(d_tr, d_te, grades, use_photo=use, use_emb=use_emb, extra=extra)
            preds[key][te] = p
            if key == "names_knn":
                preds["deployed_nophoto"][te] = _predict_masked(mdl, d_tr, d_te, grades, list(extra))
    small = df[[c for c in df.columns if not str(c).startswith(EMB_PREFIXES)]]
    recs = small.assign(**{f"ag_{k}": v for k, v in preds.items()}).to_dict("records")
    report = {
        "ok": True,
        "n_products": int(df["product_id"].nunique()), "n_rows": int(len(df)), "cv_folds": cv.get_n_splits(),
        "cv_group": group_col, "n_groups": int(len(set(groups))),
        "physics": accuracy_summary(recs, "pred_cm"),
        "anchor_grade_nophoto": accuracy_summary(recs, "ag_nophoto"),
        "anchor_grade_photo": accuracy_summary(recs, "ag_photo"),
        "by_measure_photo": grouped_accuracy(recs, ("category", "measure"), "ag_photo"),
        "by_measure_physics": grouped_accuracy(recs, ("category", "measure"), "pred_cm"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for key in ("emb", "names", "names_knn", "nophoto_names", "deployed_nophoto"):
        if key in preds:
            report[f"anchor_grade_{key}"] = accuracy_summary(recs, f"ag_{key}")
            report[f"by_measure_{key}"] = grouped_accuracy(recs, ("category", "measure"), f"ag_{key}")
    # Uygulamaya giden model: gömme varsa "fotoğraflı + ürün adı + benzer ürünler" (CV'de en iyisi), yoksa fotoğraflı.
    # Benzer ürün araması için eğitim ürünlerinin gömmeleri ve çapa tablosu modelle birlikte kaydedilir.
    grades = learn_grades(df)
    bundle_extra: Dict[str, object] = {"deployed": "photo", "extra": []}
    if has_emb:
        full = df.copy()
        full[KNN_FEATURES] = knn_features(full, full, grades, emb_pids, E, group_of=group_of)  # grup dışı komşular
        _, final = _fit_predict(full, full.head(1), grades, use_photo=True, extra=NAME_FEATURES + KNN_FEATURES)
        bundle_extra = {"deployed": "names_knn", "extra": NAME_FEATURES + KNN_FEATURES,
                        "knn": {"pids": list(emb_pids), "E": E.astype(np.float16), "pm": knn_table(df, grades)}}
    else:
        _, final = _fit_predict(df, df.head(1), grades, use_photo=True)
    # Fotoğrafsız sorgu: ayrı model (fotoğrafsız + ürün adı) CV'de uygulamadaki modelin fotoğrafsız halinden
    # iyiyse kaydedilir ve AnchorGradeModel.predict fotoğraf + gömme yokken onu kullanır.
    choice = choose_nophoto(report)
    if choice:
        report["nophoto_choice"] = choice
        if choice == "nophoto_names":
            _, np_model = _fit_predict(df, df.head(1), grades, use_photo=False, extra=NAME_FEATURES)
            bundle_extra["nophoto"] = {"pipeline": np_model, "extra": list(NAME_FEATURES)}
    report["deployed"] = bundle_extra["deployed"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    phys_slope = {k: float(v) for k, v in df.groupby(["category", "measure"])["phys_slope"].first().items()}
    joblib.dump({"pipeline": final, "grades": grades, "phys_slope": phys_slope, "report": report, **bundle_extra},
                model_path)
    report["model_path"] = str(model_path)
    report["oof"] = preds
    return report


class AnchorGradeModel:
    """Kaydedilmiş manken bedeni + beden farkı modeli (uygulama içinde tablo olmayan ürünler için)."""

    def __init__(self, bundle: dict):
        self.pipeline, self.grades, self.report = bundle["pipeline"], bundle["grades"], bundle.get("report", {})
        self.phys_slope = bundle.get("phys_slope", {})
        self.deployed = bundle.get("deployed", "photo")
        self.extra: List[str] = list(bundle.get("extra", []))
        self.knn = bundle.get("knn")
        self.nophoto = bundle.get("nophoto")   # {"pipeline", "extra"}: CV'de daha iyiyse fotoğrafsız+gömmesiz sorgu
        self._knn_prior = None

    def knn_prior(self) -> Dict[tuple, np.ndarray]:
        """Gömme yokken kNN öznitelikleri: (kategori, ölçü) başına eğitim ürünlerinin kendisi hariç kNN
        özniteliklerinin medyanı ('tipik komşu'). Model kNN'i eğitimde hiç eksik görmedi; NaN verilince göğüs
        tahmini tablonun ~1,5 katına çıkıyordu (manken fotoğrafı olmayan ürün)."""
        if self._knn_prior is None:
            import pandas as pd

            pm = self.knn["pm"]
            rows = pd.DataFrame({"category": pm["category"].astype(str).to_numpy(),
                                 "measure": pm["measure"].astype(str).to_numpy(),
                                 "product_id": pm["product_id"].astype(str).to_numpy()})
            F = knn_lookup(rows, pm, self.knn["pids"], np.asarray(self.knn["E"], np.float32))
            prior = {}
            for key, idx in rows.groupby(["category", "measure"]).indices.items():
                f = F[idx]
                if np.isfinite(f).all(axis=1).any():
                    prior[key] = np.nanmedian(f[np.isfinite(f).all(axis=1)], axis=0)
            self._knn_prior = prior
        return self._knn_prior

    @property
    def uses_embedding(self) -> bool:
        return self.knn is not None

    @property
    def cv_report(self) -> Dict[str, object]:
        """Uygulamadaki çeşidin çapraz doğrulama özeti (arayüz açıklaması için)."""
        return self.report.get(f"anchor_grade_{self.deployed}") or self.report.get("anchor_grade_photo", {})

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> Optional["AnchorGradeModel"]:
        import joblib

        return cls(joblib.load(path)) if Path(path).exists() else None

    def predict(self, base: Dict[str, object], photo: Dict[str, object], measures: Dict[str, float],
                size_delta: float, product_name: Optional[str] = None,
                embedding: Optional[np.ndarray] = None) -> Dict[str, float]:
        """base: category, sub_category, fit_type, gender, elastane_pct, model_* ; photo: ph_* öznitelikleri;
        measures: ölçü → mankenin bedenindeki fizik tahmini (phys_anchor); size_delta: seçilen − manken (harf adımı).
        product_name: ürün adı (kalıp/boy kelimeleri; yoksa 0). embedding: ürünün gömmesi (`photo_embed.product_vector`;
        yoksa benzer ürün öznitelikleri boş kalır, model eksik değerle çalışır)."""
        import pandas as pd

        rows = []
        for measure, phys in measures.items():
            r = {**{c: np.nan for c in NUM_FEATURES}, **base, **photo, "measure": measure, "phys_anchor": phys,
                 "product_id": "__query__", **name_flags(product_name)}
            r["ph_main"] = photo.get(_MAIN_PHOTO.get((base.get("category"), measure), ""), np.nan)
            rows.append(r)
        X = pd.DataFrame(rows)
        no_photo = embedding is None and not any(is_photo_feature(str(k)) for k, v in photo.items()
                                                 if v is not None and not (isinstance(v, float) and math.isnan(v)))
        pipeline, extra = self.pipeline, self.extra
        if no_photo and self.nophoto:
            pipeline, extra = self.nophoto["pipeline"], list(self.nophoto.get("extra", []))
        for c in NUM_FEATURES:
            if c not in X:
                X[c] = np.nan
        X[[c for c in NUM_FEATURES]] = X[NUM_FEATURES].apply(pd.to_numeric, errors="coerce")
        X = add_body_excess(X)
        for c in CAT_FEATURES:
            X[c] = X[c].fillna("bilinmiyor").astype(str)
        if self.knn is not None and set(KNN_FEATURES) & set(extra):
            X[KNN_FEATURES] = np.nan
            if embedding is not None:
                X[KNN_FEATURES] = knn_lookup(X, self.knn["pm"], self.knn["pids"], self.knn["E"],
                                             query_E={"__query__": np.asarray(embedding, np.float32)})
            else:   # gömme yok (manken fotoğrafı / ürün klasörü yok): tipik komşu, NaN değil
                prior = self.knn_prior()
                for i, (c, m) in enumerate(zip(X["category"].astype(str), X["measure"].astype(str))):
                    if (c, m) in prior:
                        X.loc[X.index[i], KNN_FEATURES] = prior[(c, m)]
        for c in extra:
            if c not in X:
                X[c] = np.nan
        anchor = pipeline.predict(X[CAT_FEATURES + NUM_FEATURES + extra])
        out = {}
        for (measure, _), a in zip(measures.items(), anchor):
            g = grade_of(self.grades, str(base.get("category")), measure, "alpha")
            v = float(a + g * size_delta)
            out[measure] = round(v, 2) if math.isfinite(v) else None
        return out
