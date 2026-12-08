"""
Size-Aware & Physics-Aware 360° VTON Core Orchestration Engine.

Resolves:
- Directive 1 (Latency Optimization): Uses globally initialized singleton models
  (SegFormer, U2Net, MediaPipe) mapped to CUDA, with 100% vectorized NumPy/OpenCV
  matrix operations and zero Python pixel/row loops.
- Directive 2 (Dynamic Category Routing): Routes 'upper_body', 'lower_body' (pants/skirts),
  and 'full_body' (dresses) via `CategoryRouter`.
- Directive 3 (Anatomical Z-Indexing): Uses `AnatomicalMaskGenerator` with `cv2.subtract()`
  to carve out hair, face, hands, bare legs, and foreground objects (phones/bags).
- Directive 4 (Drape & Gravity Physics): Applies category-specific ANSUR II asymmetric scaling,
  Y-axis gravity hem drop, and Thin-Plate Spline (TPS) skeletal garment pre-warping.
- Directive 5 (Anti-Aliasing): Smooths mask edges via `cv2.morphologyEx` and `cv2.GaussianBlur`.
"""

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .category_router import AsymmetricScaleSpec, CategoryRouter, get_global_models
from .inference_api import is_catvton_server, render_with_catvton, render_with_idm_vton
from .mask_generator import AnatomicalMaskGenerator
from .models.ansur import Ansur3DTo2DConverter
from .nodes.body_mesh import BodyMeshNode
from .nodes.heatmap import FitHeatmapNode
from .paths import CALIBRATION_JSON


def hd_replay_path(hd_output_name: str) -> Optional[str]:
    """GPU sunucusu yokken yeniden üretim (ısı haritası, öneri): `VTON_HD_REPLAY_DIR` önceki çalıştırmanın ara
    dosya klasörüyse (kabin_test `<ürün>_files`) o görünümün kayıtlı HD render'ı; yoksa None (normal akış)."""
    d = os.environ.get("VTON_HD_REPLAY_DIR")
    if not d:
        return None
    p = os.path.join(d, os.path.basename(hd_output_name))
    return p if os.path.exists(p) else None


class VTONEngine:
    def __init__(self, calibration_file: str = str(CALIBRATION_JSON)):
        models = get_global_models()
        self.models = models
        self.mp_pose = models.mp_pose
        self.pose = models.pose_detector
        self.router = CategoryRouter()
        self.mask_generator = AnatomicalMaskGenerator()
        self.node_02 = BodyMeshNode()
        self.node_03 = FitHeatmapNode()
        self.segformer_node = None
        self.calibration_data: Dict = {}
        self.last_garment_length_cm: float = 66.0
        self.last_size_modifier_cm: float = 0.0
        self.last_desired_size: str = "M"
        self.last_scale_spec: Optional[AsymmetricScaleSpec] = None
        self.load_calibration(calibration_file)

    def load_calibration(self, memory_file: str) -> None:
        try:
            with open(memory_file, "r", encoding="utf-8") as f:
                self.calibration_data = json.load(f)
        except Exception:
            pass

    def calculate_scale_from_person(
        self, h: int, w: int, landmarks, person_height_cm: Optional[float] = None
    ) -> float:
        lm = landmarks.landmark
        if not person_height_cm:
            person_height_cm = 170.0

        l_sh = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        l_hip = lm[self.mp_pose.PoseLandmark.LEFT_HIP]
        r_hip = lm[self.mp_pose.PoseLandmark.RIGHT_HIP]
        sh_y = (l_sh.y + r_sh.y) * 0.5 * h
        hip_y = (l_hip.y + r_hip.y) * 0.5 * h
        torso_sh_hip_px = max(abs(hip_y - sh_y), 1.0)

        nose_y = lm[self.mp_pose.PoseLandmark.NOSE].y * h
        l_heel_y = lm[self.mp_pose.PoseLandmark.LEFT_HEEL].y * h
        r_heel_y = lm[self.mp_pose.PoseLandmark.RIGHT_HEEL].y * h
        heel_y = max(l_heel_y, r_heel_y)

        if lm[self.mp_pose.PoseLandmark.LEFT_EYE].visibility > 0.5:
            l_eye = lm[self.mp_pose.PoseLandmark.LEFT_EYE]
            l_mouth = lm[self.mp_pose.PoseLandmark.MOUTH_LEFT]
        else:
            l_eye = lm[self.mp_pose.PoseLandmark.LEFT_EAR]
            l_mouth = lm[self.mp_pose.PoseLandmark.MOUTH_LEFT]

        face_len_px = math.hypot((l_eye.x - l_mouth.x) * w, (l_eye.y - l_mouth.y) * h)
        top_of_head_y = min(nose_y - (face_len_px * 2.0), sh_y - torso_sh_hip_px * 0.58)

        heels_visible = (
            (
                lm[self.mp_pose.PoseLandmark.LEFT_HEEL].visibility >= 0.5
                or lm[self.mp_pose.PoseLandmark.RIGHT_HEEL].visibility >= 0.5
            )
            and (0.0 < heel_y < h * 0.96)
            and (nose_y > h * 0.03)
        )
        if heels_visible and (heel_y - sh_y) > torso_sh_hip_px * 1.8:
            height_from_head = heel_y - top_of_head_y
            height_from_acromion = (heel_y - sh_y) / 0.818
            height_from_torso = torso_sh_hip_px / 0.305
            height_px = 0.45 * height_from_acromion + 0.35 * height_from_head + 0.20 * height_from_torso
        else:
            height_px = torso_sh_hip_px / 0.305

        return float(person_height_cm) / max(height_px, 1.0)

    def _measure_garment_torso_ratio(self, cropped_garment: np.ndarray) -> float:
        return CategoryRouter.measure_garment_torso_ratio_vectorized(cropped_garment)

    def measure_baseline_from_model(
        self, garment_bgra: np.ndarray, original_on_jpg_path: str
    ) -> Tuple[Optional[float], float]:
        self.load_calibration(str(CALIBRATION_JSON))
        gt = (
            self.calibration_data.get("kazilan_gercek_olculer", {})
            if isinstance(self.calibration_data, dict)
            else {}
        )

        urun_boy_cm = float(gt.get("urun_on_boy", 66.0))
        manken_gogus_cm = float(gt.get("manken_gogus", 84.0))

        if gt:
            base_cm = max(urun_boy_cm * 0.81, (manken_gogus_cm * 0.5) + 12.5)
            return base_cm, urun_boy_cm

        ref_candidates = [
            os.path.join(os.path.dirname(original_on_jpg_path), "olcu_ref.jpg") if original_on_jpg_path else "",
            original_on_jpg_path or "",
        ]
        for cand_path in ref_candidates:
            if not cand_path or not os.path.exists(cand_path):
                continue
            on_bgr = cv2.imread(cand_path)
            if on_bgr is None:
                continue
            h, w = on_bgr.shape[:2]
            results = self.models.detect_pose(on_bgr, is_rgb=False)
            if results.pose_landmarks:
                model_cm_per_px = self.calculate_scale_from_person(
                    h, w, results.pose_landmarks, person_height_cm=172.0
                )
                lm = results.pose_landmarks.landmark
                l_sh = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
                r_sh = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
                sh_px = math.hypot((l_sh.x - r_sh.x) * w, (l_sh.y - r_sh.y) * h)
                sh_cm = max(sh_px * model_cm_per_px, 38.0)
                base_cm = sh_cm * 1.38
                return base_cm, urun_boy_cm

        return None, urun_boy_cm

    def calculate_garment_cm(
        self,
        user_shoulder_px: float,
        user_cm_per_pixel: float,
        garment_bgra: np.ndarray,
        original_on_jpg_path: str,
        desired_size: str = "M",
        model_worn_size: str = "M",
        garment_type: str = "Üst Giyim",
        fit_type: str = "Oversize / Rahat Kalıp",
        fabric_stretch: str = "Az Esnek (%2-3 Likra/Süprem)",
        gender: str = "Kadın",
    ):
        route = CategoryRouter.resolve_route(garment_type)
        base_cm, base_length_cm = self.measure_baseline_from_model(garment_bgra, original_on_jpg_path)

        is_male = "erkek" in str(gender).lower()
        if route.canonical_category == "lower_body":
            base_cm = route.default_base_width_cm_male if is_male else route.default_base_width_cm_female
            base_length_cm = route.default_base_length_cm_male if is_male else route.default_base_length_cm_female
        elif route.canonical_category == "full_body":
            base_cm = route.default_base_width_cm_male if is_male else route.default_base_width_cm_female
            base_length_cm = route.default_base_length_cm_male if is_male else route.default_base_length_cm_female
        else:
            if base_cm is not None and is_male:
                base_cm = max(base_cm + 3.5, route.default_base_width_cm_male)
                base_length_cm = max(base_length_cm + 4.0, route.default_base_length_cm_male)

        if base_cm is None:
            user_shoulder_cm = user_shoulder_px * user_cm_per_pixel
            if user_shoulder_cm < 34.0:
                user_shoulder_cm = 44.0 if is_male else 38.5
            base_cm = user_shoulder_cm * 1.38

        size_offsets = {"XS": -6.0, "S": -3.0, "M": 0.0, "L": +3.0, "XL": +6.0, "XXL": +9.5}
        length_offsets = {"XS": -3.0, "S": -1.5, "M": 0.0, "L": +1.5, "XL": +3.0, "XXL": +4.5}
        fit_offsets = {"oversize": 0.0, "regular": -3.5, "slim": -6.5, "skinny": -9.5, "bodycon": -9.5}

        fit_key = "oversize"
        ft_lower = (fit_type or "").lower()
        for k in fit_offsets:
            if k in ft_lower:
                fit_key = k
                break
        fit_mod_cm = fit_offsets[fit_key]

        model_offset = size_offsets.get(str(model_worn_size).upper(), 0.0)
        desired_offset = size_offsets.get(str(desired_size).upper(), 0.0)
        size_modifier = desired_offset - model_offset
        total_modifier = size_modifier + fit_mod_cm
        target_cm = max(34.0, base_cm + total_modifier)

        len_mod = length_offsets.get(str(desired_size).upper(), 0.0) - length_offsets.get(
            str(model_worn_size).upper(), 0.0
        )
        self.last_garment_length_cm = max(30.0, base_length_cm + len_mod)
        self.last_size_modifier_cm = total_modifier
        self.last_desired_size = CategoryRouter.normalize_size_label(desired_size)

        hesap_raporu = (
            f"Kategori: {garment_type} ({route.canonical_category}/{route.sub_category}) | "
            f"Cinsiyet: {gender} | Kalıp: {fit_type} | Esneklik: {fabric_stretch}\n"
            f"Manken ({str(model_worn_size).upper()}): Baz En {base_cm:.1f}cm, Boy {base_length_cm:.1f}cm | "
            f"Seçilen: {self.last_desired_size} (Beden: {size_modifier:+.1f}cm, Kalıp: {fit_mod_cm:+.1f}cm) "
            f"-> Uygulanan En: {target_cm:.1f}cm (Çevre: {target_cm * 2.0:.1f}cm), Boy: {self.last_garment_length_cm:.1f}cm"
        )
        return target_cm, base_cm, total_modifier, hesap_raporu

    def resize_garment_for_user(
        self,
        garment_bgra: np.ndarray,
        garment_cm_width: float,
        user_cm_per_pixel: float,
        is_side_profile: bool = False,
        garment_length_cm: Optional[float] = None,
        garment_type: str = "Üst Giyim",
        user_measurements: Optional[Dict[str, float]] = None,
        fit_type: str = "Oversize / Rahat Kalıp",
        fabric_stretch: str = "Az Esnek (%2-3 Likra/Süprem)",
        gender: str = "Kadın",
        desired_size: Optional[str] = None,
    ) -> np.ndarray:
        """
        Directive 4: Category-specific Asymmetric Scaling using ANSUR II data & Y-axis gravity.
        """
        if garment_length_cm is None:
            garment_length_cm = getattr(self, "last_garment_length_cm", 66.0)
        active_size = desired_size or getattr(self, "last_desired_size", "M")

        scale_spec = self.router.compute_asymmetric_drape_scaling(
            garment_bgra=garment_bgra,
            garment_cm_width=garment_cm_width,
            garment_length_cm=garment_length_cm,
            user_cm_per_pixel=user_cm_per_pixel,
            user_measurements=user_measurements,
            category_or_garment_type=garment_type,
            fit_type=fit_type,
            fabric_stretch=fabric_stretch,
            size_modifier_cm=getattr(self, "last_size_modifier_cm", 0.0),
            is_side_profile=is_side_profile,
            gender=gender,
            desired_size=active_size,
        )
        self.last_scale_spec = scale_spec

        if garment_bgra.ndim == 2:
            garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_GRAY2BGRA)
        elif garment_bgra.shape[2] == 3:
            diff_from_white = np.max(255 - garment_bgra, axis=2)
            if np.mean(diff_from_white < 15) > 0.05:
                alpha = np.where(diff_from_white < 15, 0, 255).astype(np.uint8)
                garment_bgra = np.dstack([garment_bgra, alpha])
            else:
                garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_BGR2BGRA)

        alpha_channel = garment_bgra[:, :, 3]
        y_indices, x_indices = np.where(alpha_channel > 10)
        if len(y_indices) > 0:
            cropped_garment = garment_bgra[
                np.min(y_indices) : np.max(y_indices) + 1,
                np.min(x_indices) : np.max(x_indices) + 1,
            ]
        else:
            cropped_garment = garment_bgra

        return cv2.resize(
            cropped_garment,
            (max(1, scale_spec.target_width_px), max(1, scale_spec.target_height_px)),
            interpolation=cv2.INTER_AREA,
        )

    def _retry_if_underfilled(self, hd_path: str, region: np.ndarray, fill_kind: str, render_kw: dict) -> None:
        """CatVTON kıyafeti maskenin altına kadar çizmediyse (elbise baldırda bitip altı tayt) başka tohumla bir
        kez yeniden çizer; kıyafeti maskeye daha çok yayan sonuç `hd_path`'te kalır."""
        from .hd_mask import SHORTFALL_MAX, garment_shortfall
        from .inference_api import CATVTON_SEED, render_with_catvton

        def shortfall(path: str) -> float:
            img = cv2.imread(path)
            seg = self._get_user_seg_map(img) if img is not None else None
            if seg is None:
                return 0.0
            if seg.shape[:2] != region.shape[:2]:
                seg = cv2.resize(seg.astype(np.uint8), (region.shape[1], region.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
            return garment_shortfall(seg, region > 0, fill_kind)

        first = shortfall(hd_path)
        if first <= SHORTFALL_MAX:
            return
        alt = os.path.splitext(hd_path)[0] + "_retry.jpg"
        print(f"[CatVTON] Kıyafet maskeyi doldurmadı (eksik boy %{100 * first:.0f}); farklı tohumla yeniden çiziliyor.")
        if not render_with_catvton(output_path=alt, seed=CATVTON_SEED + 1, **render_kw):
            return
        second = shortfall(alt)
        print(f"[CatVTON] Yeniden çizim eksik boyu: %{100 * second:.0f} (ilk: %{100 * first:.0f})")
        if second < first:
            os.replace(alt, hd_path)

    def _get_user_seg_map(self, user_bgr: np.ndarray) -> Optional[np.ndarray]:
        try:
            return self.models.get_semantic_map(user_bgr)
        except Exception as e:
            print(f"[SegFormer User Map Uyarısı] {e}")
            return None

    def overlay_and_blend(
        self,
        user_bgr: np.ndarray,
        garment_bgra: np.ndarray,
        landmarks,
        is_side_profile: bool = False,
        garment_type: str = "Üst Giyim",
        is_back_view: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute category-routed TPS warping, anatomical Z-indexed occlusion carving
        (`cv2.subtract`), anti-aliased edge smoothing, and volumetric blending.
        """
        seg_map = self._get_user_seg_map(user_bgr)
        scale_spec = self.last_scale_spec
        if scale_spec is None:
            scale_spec = self.router.compute_asymmetric_drape_scaling(
                garment_bgra=garment_bgra,
                garment_cm_width=53.0,
                garment_length_cm=getattr(self, "last_garment_length_cm", 66.0),
                user_cm_per_pixel=0.12,
                category_or_garment_type=garment_type,
                size_modifier_cm=getattr(self, "last_size_modifier_cm", 0.0),
                is_side_profile=is_side_profile,
            )

        return self.mask_generator.synthesize_category_vton(
            user_bgr=user_bgr,
            garment_bgra=garment_bgra,
            pose_landmarks=landmarks,
            scale_spec=scale_spec,
            seg_map=seg_map,
            is_side_profile=is_side_profile,
            is_back_view=is_back_view,
        )

    def generate_smart_mask(
        self,
        user_bgr: np.ndarray,
        landmarks,
        warped_garment: np.ndarray,
        is_side_profile: bool = False,
        y_collar_top: Optional[int] = None,
        target_h_px: Optional[int] = None,
        garment_type: str = "Üst Giyim",
    ) -> np.ndarray:
        scale_spec = self.last_scale_spec or self.router.compute_asymmetric_drape_scaling(
            garment_bgra=warped_garment,
            garment_cm_width=53.0,
            garment_length_cm=66.0,
            user_cm_per_pixel=0.12,
            category_or_garment_type=garment_type,
            is_side_profile=is_side_profile,
        )
        mask_rgba, _, _ = self.mask_generator.generate_category_agnostic_mask(
            user_bgr=user_bgr,
            pose_landmarks=landmarks,
            warped_garment_bgra=warped_garment,
            scale_spec=scale_spec,
            is_side_profile=is_side_profile,
        )
        return mask_rgba

    def _composite_diffusion_into_original(
        self,
        user_bgr: np.ndarray,
        hd_bgr: np.ndarray,
        mask_u8: np.ndarray,
        feather_px: int = 21,
    ) -> np.ndarray:
        """
        Blend the diffusion result into the untouched original photo with a feathered mask
        (pure NumPy/OpenCV matrix ops) so VAE round-trip softening never touches face/hair/background.
        """
        uh, uw = user_bgr.shape[:2]
        if hd_bgr.shape[:2] != (uh, uw):
            hd_bgr = cv2.resize(hd_bgr, (uw, uh), interpolation=cv2.INTER_LANCZOS4)
        k = feather_px if feather_px % 2 == 1 else feather_px + 1
        alpha = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (k, k), feather_px / 3.0)[..., None]
        out = user_bgr.astype(np.float32) * (1.0 - alpha) + hd_bgr.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Silhouette-guided, print-preserving HD size retargeting
    # ------------------------------------------------------------------
    @staticmethod
    def _zone_rows_and_ratios(
        route_cat: str, landmarks, h: int, w: int, sel_em: Dict[str, float], ref_em: Dict[str, float]
    ) -> Tuple[list, list]:
        """Anatomik bölge satırları (y) ve her bölgede seçilen/ referans görünür genişlik oranı."""
        lm = landmarks.landmark
        sh_y = 0.5 * (lm[11].y + lm[12].y) * h
        hip_y = 0.5 * (lm[23].y + lm[24].y) * h
        knee_y = 0.5 * (lm[25].y + lm[26].y) * h
        ank_y = 0.5 * (lm[27].y + lm[28].y) * h
        T = max(hip_y - sh_y, 40.0)

        def r(key: str, damp: float = 1.0) -> float:
            s = 1.0 + damp * (float(sel_em.get(key, 1.0)) - 1.0)
            q = 1.0 + damp * (float(ref_em.get(key, 1.0)) - 1.0)
            return float(s / max(q, 1e-3))

        if route_cat == "lower_body":
            ys = [hip_y - 0.25 * T, hip_y + 0.05 * T, hip_y + 0.16 * T, knee_y, ank_y]
            rs = [r("vis_ratio_waist", 0.35), r("vis_ratio_hips"), r("vis_ratio_thigh"), r("vis_ratio_knee"), r("vis_ratio_hem")]
        else:
            ch = r("vis_ratio_chest")
            ys = [sh_y - 0.10 * T, sh_y, sh_y + 0.26 * T, sh_y + 0.62 * T, hip_y + 0.08 * T]
            rs = [1.0 + 0.30 * (ch - 1.0), 1.0 + 0.55 * (ch - 1.0), ch, r("vis_ratio_waist"), r("vis_ratio_hips")]
            if route_cat == "full_body":
                ys += [knee_y]
                rs += [r("vis_ratio_hips")]
        return ys, rs

    def _retarget_hd_to_size(
        self,
        hd_bgr: np.ndarray,
        plate_bgr: np.ndarray,
        route,
        landmarks,
        sel_spec: AsymmetricScaleSpec,
        ref_spec: Optional[AsymmetricScaleSpec],
        user_cm_per_pixel: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        HD (difüzyon) çıktısındaki kıyafeti seçilen bedene göre yeniden boyutlandırır:
        - Yalnızca kıyafet pikselleri bükülür; vücut, kollar ve arka plan sabit kalır.
        - Satır bazlı görünür genişlik oranı = (seçilen beden görünür oranı) / (referans beden görünür oranı).
        - Merkezdeki %60 çekirdek (baskı/logo) birebir korunur; yalnızca yan kenarlar esner/daralır.
        - Pantolonda her bacak kendi ekseni etrafında ölçeklenir. Boy farkı etek ucunu (hem) aşağı/yukarı taşır.
        Döner: (retarget edilmiş BGR, kıyafet maskesi u8)
        """
        h, w = hd_bgr.shape[:2]
        if plate_bgr.shape[:2] != (h, w):
            plate_bgr = cv2.resize(plate_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

        seg = self.models.get_semantic_map(hd_bgr)
        labels = list(route.segformer_fallback_labels)
        g_mask = np.isin(seg, labels).astype(np.uint8) * 255
        g_mask = cv2.morphologyEx(g_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(g_mask, 8)
        if n > 1:
            keep = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]
            min_area = stats[keep[0], cv2.CC_STAT_AREA] * 0.15
            keep = [k for k in keep if stats[k, cv2.CC_STAT_AREA] >= min_area]
            g_mask = np.where(np.isin(cc, keep), 255, 0).astype(np.uint8)
        if int(np.count_nonzero(g_mask)) < 400 or ref_spec is None:
            return hd_bgr, g_mask

        sel_em = sel_spec.extra_metrics or {}
        ref_em = ref_spec.extra_metrics or {}
        zone_ys, zone_rs = self._zone_rows_and_ratios(route.canonical_category, landmarks, h, w, sel_em, ref_em)
        dlen_px = (float(sel_spec.target_height_px) - float(ref_spec.target_height_px))
        if max(abs(r - 1.0) for r in zone_rs) < 0.01 and abs(dlen_px) < 2.0:
            return hd_bgr, g_mask

        gm = g_mask > 0
        rows_any = np.where(gm.any(axis=1))[0]
        y_top, y_bot = int(rows_any.min()), int(rows_any.max())
        ys_vec = np.arange(h, dtype=np.float32)

        # --- Dikey eşleme: üst (yaka/bel bandı) sabit, etek/paça ucu dlen_px kadar kayar ---
        lm = landmarks.landmark
        if route.canonical_category == "lower_body":
            y_pivot = 0.5 * (lm[23].y + lm[24].y) * h
        else:
            y_pivot = 0.5 * (lm[11].y + lm[12].y + lm[23].y + lm[24].y) * 0.5 * h
        y_pivot = float(np.clip(y_pivot, y_top + 5, y_bot - 5))
        y_bot_t = float(np.clip(y_bot + dlen_px, y_pivot + 10, h - 1))
        src_y = np.where(
            ys_vec <= y_pivot,
            ys_vec,
            y_pivot + (ys_vec - y_pivot) * (float(y_bot) - y_pivot) / max(y_bot_t - y_pivot, 1.0),
        ).astype(np.float32)
        src_row = np.clip(np.round(src_y), 0, h - 1).astype(np.int32)

        # --- Satır bazlı oran profili (kaynak satır koordinatında) ---
        order = np.argsort(zone_ys)
        ratio_src = np.interp(ys_vec, np.asarray(zone_ys)[order], np.asarray(zone_rs)[order]).astype(np.float32)
        ratio_t = ratio_src[src_row]

        def _extents(mask_bool: np.ndarray):
            has = mask_bool.any(axis=1)
            L = np.where(has, np.argmax(mask_bool, axis=1), 0).astype(np.float32)
            R = np.where(has, w - 1 - np.argmax(mask_bool[:, ::-1], axis=1), 0).astype(np.float32)
            return has, L, R

        def _smooth(v: np.ndarray, k: int = 21) -> np.ndarray:
            return cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float32), (1, k), k * 0.25).ravel()

        grid_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
        map_x = grid_x.copy()

        def _apply_run(rows_mask: np.ndarray, L: np.ndarray, R: np.ndarray, region_lo: np.ndarray, region_hi: np.ndarray):
            """Kaynak satırdaki [L,R] parçasını oran kadar ölçekleyip hedef satıra eşler (çekirdek korunur)."""
            nonlocal map_x
            Ls, Rs = L[src_row], R[src_row]
            cx = 0.5 * (Ls + Rs)
            Ws = np.maximum(0.5 * (Rs - Ls), 1.0)
            Wt = Ws * ratio_t
            core = 0.60 * np.minimum(Ws, Wt)
            d = grid_x - cx[:, None]
            ad = np.abs(d)
            outer = (ad - core[:, None]) * ((Ws - core) / np.maximum(Wt - core, 1.0))[:, None] + core[:, None]
            xs_new = cx[:, None] + np.sign(d) * np.where(ad <= core[:, None], ad, outer)
            reach = np.maximum(Wt, Ws)[:, None] * 1.08 + 6.0
            active = rows_mask[:, None] & (ad <= reach) & (grid_x >= region_lo[:, None]) & (grid_x <= region_hi[:, None])
            map_x = np.where(active, xs_new, map_x).astype(np.float32)

        has_all, L_all, R_all = _extents(gm)
        L_all, R_all = _smooth(L_all), _smooth(R_all)
        valid_t = has_all[src_row] & (ys_vec >= y_top) & (ys_vec <= y_bot_t)
        if route.canonical_category == "lower_body" and route.sub_category == "pants":
            crotch_y = 0.5 * (lm[23].y + lm[24].y) * h + 0.14 * max(
                0.5 * (lm[23].y + lm[24].y - lm[11].y - lm[12].y) * h, 40.0
            )
            mid_x = float(np.median(0.5 * (L_all[has_all] + R_all[has_all])))
            upper_rows = valid_t & (src_y <= crotch_y)
            _apply_run(upper_rows, L_all, R_all, np.zeros(h, np.float32), np.full(h, w - 1, np.float32))
            for side in (0, 1):
                half = gm.copy()
                if side == 0:
                    half[:, int(mid_x):] = False
                else:
                    half[:, : int(mid_x)] = False
                has_h, L_h, R_h = _extents(half)
                L_h, R_h = _smooth(L_h, 15), _smooth(R_h, 15)
                leg_rows = valid_t & (src_y > crotch_y) & has_h[src_row]
                lo = np.zeros(h, np.float32) if side == 0 else np.full(h, mid_x, np.float32)
                hi = np.full(h, mid_x, np.float32) if side == 0 else np.full(h, w - 1, np.float32)
                _apply_run(leg_rows, L_h, R_h, lo, hi)
        else:
            _apply_run(valid_t, L_all, R_all, np.zeros(h, np.float32), np.full(h, w - 1, np.float32))

        map_y = np.where(valid_t[:, None] | ((ys_vec > y_pivot) & (ys_vec <= y_bot_t + 4))[:, None], src_y[:, None], ys_vec[:, None])
        map_y = np.broadcast_to(map_y, (h, w)).astype(np.float32)

        warped = cv2.remap(hd_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = cv2.remap(g_mask, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        warped_mask = np.where(warped_mask > 127, 255, 0).astype(np.uint8)
        warped_mask[min(h, int(y_bot_t) + 2) :, :] = 0  # kısalan bedende eski etek ucu kalmasın

        # Taban: kıyafetin eski yeri temiz plakayla doldurulur (daralmada açığa çıkan alan eski kıyafet göstermesin).
        # Difüzyon çıktısının ton/ışık kaymasını gidermek için plaka, kıyafet çevresindeki halkada HD'ye
        # düşük frekanslı (normalize konvolüsyon) renk eşlemesiyle uyarlanır → görünür dikiş/şerit oluşmaz.
        plate_f = plate_bgr.astype(np.float32)
        ring = (cv2.dilate(g_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0) & (
            cv2.dilate(g_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) == 0
        )
        ring &= ~np.isin(seg, [2, 11, 14, 15])  # saç/yüz/kol hariç: yalnızca arka plan referansı
        if np.count_nonzero(ring) > 200:
            rf = ring.astype(np.float32)
            sig = max(15.0, w * 0.035)
            diff = (hd_bgr.astype(np.float32) - plate_f) * rf[..., None]
            num = cv2.GaussianBlur(diff, (0, 0), sig)
            den = np.maximum(cv2.GaussianBlur(rf, (0, 0), sig), 1e-3)[..., None]
            offset = np.clip(num / den, -60.0, 60.0)
            plate_f = np.clip(plate_f + offset, 0, 255)
        old_a = cv2.GaussianBlur(
            cv2.dilate(g_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32) / 255.0, (11, 11), 3.0
        )[..., None]  # kenar gölgesi/hayalet siluet de temizlensin
        base = hd_bgr.astype(np.float32) * (1.0 - old_a) + plate_f * old_a
        new_a = cv2.GaussianBlur(warped_mask.astype(np.float32) / 255.0, (5, 5), 1.2)[..., None]
        out = base * (1.0 - new_a) + warped.astype(np.float32) * new_a

        # Z-index: kıyafetin dışında kalan kollar/eller her zaman üstte (bol kıyafet kolun ARKASINA uzanır)
        arms = cv2.erode(np.isin(seg, [14, 15]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (g_mask == 0)
        if np.any(arms):
            arm_a = cv2.GaussianBlur(arms.astype(np.float32), (5, 5), 1.2)[..., None]
            out = out * (1.0 - arm_a) + hd_bgr.astype(np.float32) * arm_a
            warped_mask = np.where(arms, 0, warped_mask).astype(np.uint8)

        return np.clip(out, 0, 255).astype(np.uint8), warped_mask

    def _build_verifiable_anthropometric_report(
        self,
        garment_type: str,
        gender: str,
        fit_type: str,
        fabric_stretch: str,
        desired_size: str,
        model_worn_size: str,
        user_measurements: Dict[str, float],
        user_cm_per_pixel: float,
        scale_spec: AsymmetricScaleSpec,
        d_inputs: Dict[str, object],
        heatmap_stats: Dict[str, object],
        user_image_path: str,
        garment_image_path: str,
        user_shape: Tuple[int, int],
        landmarks,
        render_status_msg: str,
    ) -> str:
        """
        Generates the verifiable & diagnostic report for 'Detaylı Antropometrik & Kalıp Analiz Raporu':
        1. Regional 3D/2D/Pixel Measurement & Fit Table (Chest, Waist, Hips, Length)
        2. Full XS - S - M - L - XL - XXL Grading Progression Table (verifies unmistakable size differentiation)
        3. De-Clothing & Clean-Plate Verification (verifies old dress/leggings erasure)
        4. Heatmap Body Contour & Comfort Verification
        5. Copy-Pasteable [DIAGNOSTIC_TELEMETRY] block for instant debugging if needed.
        """
        route = CategoryRouter.resolve_route(garment_type)
        em = getattr(scale_spec, "extra_metrics", None) or {}
        norm_size = CategoryRouter.normalize_size_label(desired_size)

        u_h = float(user_measurements.get("height", 170.0))
        u_chest = float(user_measurements.get("chest", 92.0))
        u_waist = float(user_measurements.get("waist", 74.0))
        u_hips = float(user_measurements.get("hips", 96.0))

        b_chest_2d = float(em.get("user_chest_2d_cm", u_chest * 0.36))
        b_waist_2d = float(em.get("user_waist_2d_cm", u_waist * 0.35))
        b_hips_2d = float(em.get("user_hips_2d_cm", u_hips * 0.37))

        g_chest_3d = float(em.get("garment_chest_3d_cm", 98.0))
        g_waist_3d = float(em.get("garment_waist_3d_cm", 82.0))
        g_hips_3d = float(em.get("garment_hips_3d_cm", 102.0))

        g_chest_2d = float(em.get("garment_chest_2d_cm", b_chest_2d + 3.0))
        g_waist_2d = float(em.get("garment_waist_2d_cm", b_waist_2d + 3.0))
        g_hips_2d = float(em.get("garment_hips_2d_cm", b_hips_2d + 3.0))

        b_chest_px = int(round(float(em.get("body_chest_px", b_chest_2d / max(user_cm_per_pixel, 0.05)))))
        b_waist_px = int(round(float(em.get("body_waist_px", b_waist_2d / max(user_cm_per_pixel, 0.05)))))
        b_hips_px = int(round(float(em.get("body_hips_px", b_hips_2d / max(user_cm_per_pixel, 0.05)))))

        g_chest_px = int(round(float(em.get("garment_chest_px", g_chest_2d / max(user_cm_per_pixel, 0.05)))))
        g_waist_px = int(round(float(em.get("garment_waist_px", g_waist_2d / max(user_cm_per_pixel, 0.05)))))
        g_hips_px = int(round(float(em.get("garment_hips_px", g_hips_2d / max(user_cm_per_pixel, 0.05)))))

        def _zone_status(g_3d: float, u_3d: float) -> str:
            diff = g_3d - u_3d
            if diff < -1.5:
                return "🔴 DAR / GERGIN"
            if diff <= 4.5:
                return "🟡 TAM UYUM / SARAN"
            return "🟢 RAHAT / BOLLUK PAYI"

        # 1. Size Chart Progression Table (XS -> XXL)
        size_chart = self.router.compute_size_chart_comparison(
            category_or_garment_type=garment_type,
            fit_type=fit_type,
            fabric_stretch=fabric_stretch,
            gender=gender,
            user_measurements=user_measurements,
            user_cm_per_pixel=user_cm_per_pixel,
            base_length_cm=getattr(self, "last_garment_length_cm", 66.0),
            model_worn_size=model_worn_size,
            selected_size=norm_size,
        )
        size_lines = []
        widths_px_prog = []
        is_lower_cat = route.canonical_category == "lower_body"
        for sz in ("XS", "S", "M", "L", "XL", "XXL"):
            sr = size_chart[sz]
            marker = "👉 [SECILEN]" if sz == norm_size else "   "
            prim_3d = float(sr["hips_3d_cm"] if is_lower_cat else sr["chest_3d_cm"])
            prim_2d = float(sr["hips_2d_cm"] if is_lower_cat else sr["chest_2d_cm"])
            prim_px = float(sr["hips_px"] if is_lower_cat else sr["chest_px"])
            user_prim_px = b_hips_px if is_lower_cat else b_chest_px
            w_px = int(round(prim_px))
            widths_px_prog.append(w_px)
            ease_px_val = w_px - user_prim_px
            size_lines.append(
                f"  {sz:<3} | 3D Çevre: {prim_3d:>5.1f}cm | "
                f"2D İzdüşüm: {prim_2d:>4.1f}cm ({w_px:>3d}px) | "
                f"Bolluk Farkı: {sr['primary_diff_3d_cm']:+5.1f}cm ({ease_px_val:+4d}px) | "
                f"Boy: {sr['length_cm']:>4.1f}cm {marker}"
            )
        is_monotonic = all(widths_px_prog[i] < widths_px_prog[i + 1] for i in range(len(widths_px_prog) - 1))
        xs_to_xxl_span_px = (widths_px_prog[-1] - widths_px_prog[0]) if len(widths_px_prog) >= 2 else 0

        # 2. De-Clothing & Geometry Stats
        decloth = d_inputs.get("declothing_stats", {}) or {}
        geom = d_inputs.get("geometry_stats", {}) or {}
        hm_zones = (heatmap_stats or {}).get("zones", {})
        hm_zone_str = " | ".join(
            f"{zk}: Vücut={zv['body_px']}px, Kıyafet={zv['garment_px']}px (Fark={zv['ease_px']:+d}px / {zv['ease_cm']:+.1f}cm)"
            for zk, zv in hm_zones.items()
        )

        # 3. Landmark Telemetry
        uh, uw = user_shape[:2]
        lm_str = "N/A"
        if landmarks is not None and hasattr(landmarks, "landmark"):
            lm = landmarks.landmark
            lm_str = (
                f"SH_L(11)=({int(lm[11].x*uw)},{int(lm[11].y*uh)}) "
                f"SH_R(12)=({int(lm[12].x*uw)},{int(lm[12].y*uh)}) "
                f"HIP_L(23)=({int(lm[23].x*uw)},{int(lm[23].y*uh)}) "
                f"HIP_R(24)=({int(lm[24].x*uw)},{int(lm[24].y*uh)}) "
                f"KNEE_L(25)=({int(lm[25].x*uw)},{int(lm[25].y*uh)}) "
                f"KNEE_R(26)=({int(lm[26].x*uw)},{int(lm[26].y*uh)}) "
                f"ANK_L(27)=({int(lm[27].x*uw)},{int(lm[27].y*uh)}) "
                f"ANK_R(28)=({int(lm[28].x*uw)},{int(lm[28].y*uh)})"
            )

        lines = [
            "================================================================================",
            f"📐 DETAYLI ANTROPOMETRİK & KALIP ANALİZ RAPORU ({garment_type} | Beden: {norm_size})",
            "================================================================================",
            f"• Kategori & Rota   : {garment_type} -> {route.key} ({route.canonical_category}/{route.sub_category})",
            f"• Demografi & Kalıp : {gender} | Boy: {u_h:.0f}cm | Kalıp: {fit_type} | Kumaş: {fabric_stretch}",
            f"• Piksel Kalibrasyon: 1 px = {user_cm_per_pixel:.4f} cm ({1.0/max(user_cm_per_pixel, 1e-4):.2f} px/cm) | Yön: {d_inputs.get('orientation', 'front').upper()}",
            f"• Kıyafet Ölçü Kaynağı: {self._dims_source_text(scale_spec)}",
            "",
            "--- [1] BÖLGESEL GERÇEK ÖLÇÜ & 3D->2D UYUM TABLOSU (ANSUR II) ---",
            f"  • GÖĞÜS : Kullanıcı 3D={u_chest:>5.1f}cm (2D:{b_chest_2d:>4.1f}cm / {b_chest_px:>3d}px) | Kıyafet 3D={g_chest_3d:>5.1f}cm (2D:{g_chest_2d:>4.1f}cm / {g_chest_px:>3d}px) | Fark: {g_chest_3d-u_chest:+5.1f}cm ({g_chest_px-b_chest_px:+3d}px) -> {_zone_status(g_chest_3d, u_chest)}",
            f"  • BEL   : Kullanıcı 3D={u_waist:>5.1f}cm (2D:{b_waist_2d:>4.1f}cm / {b_waist_px:>3d}px) | Kıyafet 3D={g_waist_3d:>5.1f}cm (2D:{g_waist_2d:>4.1f}cm / {g_waist_px:>3d}px) | Fark: {g_waist_3d-u_waist:+5.1f}cm ({g_waist_px-b_waist_px:+3d}px) -> {_zone_status(g_waist_3d, u_waist)}",
            f"  • BASEN : Kullanıcı 3D={u_hips:>5.1f}cm (2D:{b_hips_2d:>4.1f}cm / {b_hips_px:>3d}px) | Kıyafet 3D={g_hips_3d:>5.1f}cm (2D:{g_hips_2d:>4.1f}cm / {g_hips_px:>3d}px) | Fark: {g_hips_3d-u_hips:+5.1f}cm ({g_hips_px-b_hips_px:+3d}px) -> {_zone_status(g_hips_3d, u_hips)}",
            f"  • BOY   : Ürün Boyu={float(em.get('garment_length_cm', self.last_garment_length_cm)):.1f}cm ({scale_spec.target_height_px}px) | Yerçekimi Dökümü=+{scale_spec.gravity_drop_px:.1f}px (+{scale_spec.gravity_drop_px*user_cm_per_pixel:.1f}cm)",
            "",
            "--- [2] XS – XXL TAM BEDEN SKALASI FARK KONTROLÜ ---",
            *size_lines,
            f"  ✅ Beden Skalası Doğrulaması: {'BAŞARILI (XS->XXL Monotonik Artış)' if is_monotonic else 'UYARI'} | XS-XXL Toplam Genişlik Farkı: +{xs_to_xxl_span_px} px",
            "",
            "--- [3] ESKİ KIYAFET SİLME (DE-CLOTHING) & ISI HARİTASI KONTROLÜ ---",
            f"  • Algılanan Eski Kıyafet Sınıfları : {decloth.get('detected_old_classes', 'Yok')}",
            f"  • Silinen Eski Kıyafet Alanı       : Toplam {decloth.get('old_clothes_px', 0)} px -> Ten Rekonstrüksiyonu: {decloth.get('erased_to_skin_px', 0)} px | Arka Plan Temizleme: {decloth.get('erased_to_bg_px', 0)} px",
            f"  • Isı Haritası Vücut Sınırı (Mavi) : Vücut Alanı={heatmap_stats.get('body_mask_px', 0)} px | Kıyafet Alanı={heatmap_stats.get('garment_mask_px', 0)} px | Bolluk Taşması={heatmap_stats.get('overhang_px', 0)} px | Konfor=%{heatmap_stats.get('comfort_score', 90)}",
            f"  • Isı Haritası Bölgesel Kesitler   : {hm_zone_str if hm_zone_str else 'Standart'}",
            f"  • Render Durumu                    : {render_status_msg}",
            "",
            "--- [4] HATA AYIKLAMA TELEMETRİ BLOĞU (Sorun Olursa Bu Bloğu Kopyalayıp Gönderin) ---",
            f"[DIAGNOSTIC_TELEMETRY] user={os.path.basename(user_image_path)} ({uw}x{uh}) | garment={os.path.basename(garment_image_path)} | "
            f"route={route.key} | size={norm_size} (step={em.get('size_step', 0)}) | fit={fit_type} | "
            f"mask_bbox={geom.get('bbox')} | spans_px(top/mid/bot)={geom.get('top_span_px', 0):.0f}/{geom.get('mid_span_px', 0):.0f}/{geom.get('bot_span_px', 0):.0f} | "
            f"decloth(old={decloth.get('old_clothes_px', 0)},skin={decloth.get('erased_to_skin_px', 0)},bg={decloth.get('erased_to_bg_px', 0)}) | "
            f"landmarks={lm_str}",
        ]
        return "\n".join(lines)

    def _apply_fit_effects(self, dressed_bgr, worn_mask, route, user_bgr, landmarks, user_measurements,
                           fabric_stretch, cm_per_px, orientation, product_name: str = ""):
        """Bol bel: pantolonun kemerle tutulduğu varsayılarak fazla çevre görünür kılınır (`fit_effects`).
        Karar (`last_waist_verdict`) rapora ve ısı haritasına gider."""
        from .fit_effects import adjustable_waist, apply_waist_gap, band_body_circumference, waist_verdict

        self.last_waist_verdict = None
        if route.canonical_category != "lower_body" or not user_measurements or worn_mask is None:
            return dressed_bgr, worn_mask
        em = getattr(self.last_scale_spec, "extra_metrics", None) or {}
        g_waist = em.get("garment_waist_3d_cm")
        if not g_waist:
            return dressed_bgr, worn_mask
        h = dressed_bgr.shape[0]
        lm = landmarks.landmark
        sh_y = 0.5 * (lm[11].y + lm[12].y) * h
        hip_y = 0.5 * (lm[23].y + lm[24].y) * h
        waist_y = sh_y + 0.62 * (hip_y - sh_y)
        mask_u8 = worn_mask if worn_mask.ndim == 2 else worn_mask[..., 0]
        mask_u8 = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
        rows = np.flatnonzero(mask_u8.any(axis=1))
        if rows.size == 0:
            return dressed_bgr, worn_mask
        u_waist = float(user_measurements.get("waist", 70.0))
        u_hip = float(user_measurements.get("hips", 95.0))
        rise = self._waistband_rise(route, fabric_stretch)
        if rise is not None:   # kemerin oturduğu hiza üründen: mankende bel→kalça arasında nereye oturuyorsa
            band_body = u_waist + rise * (u_hip - u_waist)
        else:                  # yedek: render'daki kemer satırının iskelete göre konumu
            band_body = band_body_circumference(u_waist, u_hip, float(rows[0]), waist_y, hip_y)
        verdict = waist_verdict(float(g_waist), band_body, u_hip, CategoryRouter.stretch_tolerance_cm(fabric_stretch),
                                adjustable=adjustable_waist(product_name))
        verdict["garment_waist_cm"] = round(float(g_waist), 1)
        verdict["body_at_band_cm"] = round(band_body, 1)
        verdict["rise"] = None if rise is None else round(rise, 2)
        self.last_waist_verdict = verdict
        if verdict["code"] not in ("slides", "falls") or orientation == "side" or getattr(self, "_hd_replayed", False):
            return dressed_bgr, worn_mask
        seg = self._get_user_seg_map(user_bgr)
        protect = None
        if seg is not None and seg.shape[:2] == mask_u8.shape:
            protect = cv2.dilate(np.isin(seg, (14, 15)).astype(np.uint8), np.ones((5, 5), np.uint8))
        r = apply_waist_gap(dressed_bgr, mask_u8, verdict["excess_cm"], cm_per_px, protect=protect)
        print(f"[FitEffects] {verdict['text']}")
        return r["image"], r["mask"]

    def recommend_for_product(self, garment_type, fit_type, fabric_stretch, gender, um, model_worn_size,
                              cm_per_px, desired_size):
        """Tasarlanan bolluğa eşleme: mankenin giydiği beden, tasarımcının amaçladığı oturuşu temsil eder.
        Bölge başına amaçlanan bolluk = kıyafet(manken bedeni) − manken vücudu. Kullanıcı için her bedenin
        bolluğu bu hedefe ne kadar yakın? Darlık 3 kat cezalı. Manken ölçüsü/ürün ölçüsü yoksa None (genel tablo).
        Mantık `fit_zones.recommend_from_chart`'ta (web 3B Uyum ekranı aynı fonksiyonu kullanır)."""
        from .fit_zones import recommend_from_chart, sold_sizes

        resolver = getattr(self, "last_dims_resolver", None)
        meta = (resolver.model_meta if resolver is not None else {}) or {}
        if resolver is None or not resolver.active:
            return None
        if not meta.get("worn_size") and not resolver.size_table:
            return None
        route = CategoryRouter.resolve_route(garment_type)
        chart = self.router.compute_size_chart_comparison(
            garment_type, fit_type, fabric_stretch, gender, um, cm_per_px,
            base_length_cm=getattr(self, "last_garment_length_cm", 66.0), model_worn_size=model_worn_size,
            selected_size=CategoryRouter.normalize_size_label(desired_size))
        std = self.router.recommend_size(um, gender, garment_type, fabric_stretch)[0]
        rec = recommend_from_chart(chart, garment_type, fit_type, fabric_stretch, gender, um, meta,
                                   resolver.waist_at_worn(route), std, sold=sold_sizes(resolver.size_table),
                                   has_table=bool(resolver.size_table))
        if not rec:
            return None
        self.last_model_look = ({"size": rec["look_size"], "worn": CategoryRouter.normalize_size_label(meta["worn_size"]),
                                 "model_chest": meta.get("chest_cm")} if rec["look_size"] else None)
        self.last_design_stretch = float(rec["design_stretch"])
        print(f"[Öneri] {rec['basis']} → önerilen beden: {rec['size']} | maliyetler: {rec['costs']}"
              + (f" | mankendeki görünüm: {rec['look_size']}" if rec["look_size"] else ""))
        return rec["size"], rec["costs"]

    def _waistband_rise(self, route, fabric_stretch) -> Optional[float]:
        """Kemerin oturduğu yükseklik (0 = doğal bel, 1 = kalça). Mankenin giydiği bedenin kemer çevresi mankene
        tam oturur varsayımıyla: rise = (kemer − manken beli) / (manken kalçası − manken beli). Düşük bel jean
        → ~0,6; yüksek bel → ~0. Manken ölçüsü yoksa None."""
        resolver = getattr(self, "last_dims_resolver", None)
        if resolver is None:
            return None
        from .fit_zones import waistband_rise   # tek kaynak (web 3B Uyum ekranı da bunu kullanır)

        return waistband_rise(resolver.waist_at_worn(route), resolver.model_meta, fabric_stretch)

    def _build_dims_resolver(self, product_record, use_ml: bool, scraped: bool, original_on_jpg_path: str,
                             model_worn_size: str):
        """Kıyafet ölçü kaynağı. Manken ölçüleri: DeFacto ürün kaydı ya da Trendyol kalibrasyon belleği
        (`kazilan_gercek_olculer`). Elle yüklenen kıyafette manken/fotoğraf bilgisi kullanılmaz."""
        from .garment_dims import GarmentDimsResolver

        meta, ref = None, None
        if scraped:
            if not product_record:
                self.load_calibration(str(CALIBRATION_JSON))
                gt = (self.calibration_data or {}).get("kazilan_gercek_olculer", {}) if isinstance(
                    self.calibration_data, dict) else {}
                if gt:
                    meta = {"height_cm": gt.get("manken_boy"), "chest_cm": gt.get("manken_gogus"),
                            "waist_cm": gt.get("manken_bel"), "hip_cm": gt.get("manken_kalca"),
                            "worn_size": model_worn_size}
            folder = os.path.dirname(os.path.abspath(original_on_jpg_path or ""))
            cand = os.path.join(folder, "olcu_ref.jpg")
            ref = cand if os.path.exists(cand) else None
        return GarmentDimsResolver(product_record if scraped else None, use_ml=use_ml, model_meta=meta, ref_photo=ref)

    def fit_summary(self, desired_size: str, user_measurements: Dict[str, float], garment_type: str,
                    fabric_stretch: str) -> List[Dict[str, object]]:
        """Arayüz özeti: ölçü başına ürünün GERÇEK ölçüsü (tablo varsa), bizim tahminimiz, fark ve kullanıcının
        vücuduna göre uyum. Değerler düz serili (yarım çevre) cm; boy doğrudan."""
        resolver = getattr(self, "last_dims_resolver", None)
        size = CategoryRouter.normalize_size_label(desired_size)
        bd = (getattr(resolver, "last_breakdown", {}) or {}).get(size, {})
        if not bd:
            return []
        route = CategoryRouter.resolve_route(garment_type)
        from .garment_dims import ANCHOR_MEASURES

        names = {"chest_3d": ("Göğüs", "chest"), "waist_3d": ("Bel", "waist"), "hips_3d": ("Basen", "hips"),
                 "length_cm": ("Boy", None)}
        tol = CategoryRouter.stretch_tolerance_cm(fabric_stretch)
        rows = []
        for key in ANCHOR_MEASURES.get(route.canonical_category, ("chest_3d", "length_cm")):
            b = bd.get(key)
            if not b:
                continue
            label, body_key = names[key]
            half = (lambda v: None if v is None else round(float(v) / (1.0 if key == "length_cm" else 2.0), 1))
            real, est, used = half(b["table"]), half(b["estimate"]), half(b["used"])
            row = {"measure": label, "real": real, "estimate": est, "estimate_src": b["estimate_src"],
                   "used": used, "used_src": b["used_src"]}
            if real is not None and est is not None:
                row["err_cm"] = round(est - real, 1)
                row["err_pct"] = round(abs(est - real) / real * 100.0, 1)
            if body_key:
                body_half = float(user_measurements.get(body_key, 0.0)) / 2.0
                ease = (used - body_half) * 2.0  # çevre farkı
                row["body"] = round(body_half, 1)
                row["ease_cm"] = round(ease, 1)
                row["status"] = ("🔴 Dar" if ease < -tol else "🟡 Tam / saran" if ease <= 6.0
                                 else "🟢 Rahat" if ease <= 16.0 else "🟢 Bol / oversize")
            rows.append(row)
        return rows

    def _dims_source_text(self, scale_spec) -> str:
        resolver = getattr(self.router, "garment_dims_resolver", None)
        if resolver is None or not resolver.active:
            return "fizik tahmini (beden referans vücudu + kalıp bolluğu)"
        names = {"chest_3d": "göğüs", "waist_3d": "bel", "hips_3d": "basen", "length_cm": "boy"}
        used = ", ".join(f"{names[k]}={v}" for k, v in (getattr(scale_spec, "dims_source", {}) or {}).items())
        return f"{resolver.describe()} | Bu beden: {used or 'fizik'}"

    def run(
        self,
        user_image_path: str,
        garment_image_path: str,
        original_on_jpg_path: str,
        output_name: str,
        user_measurements: Optional[Dict[str, float]] = None,
        desired_size: str = "M",
        model_worn_size: str = "M",
        garment_type: str = "Üst Giyim",
        use_ai_render: bool = True,
        colab_url: str = "",
        fit_type: str = "Oversize / Rahat Kalıp",
        fabric_stretch: str = "Az Esnek (%2-3 Likra/Süprem)",
        gender: str = "Kadın",
        product_record: Optional[Dict] = None,
        use_ml_correction: bool = True,
        scraped_garment: bool = True,
    ) -> str:
        """product_record: kazınan ürünün kaydı (DeFacto `size_table` içerir) → seçilen bedenin gerçek ölçüleri kullanılır.
        use_ml_correction: tabloda olmayan ölçüler için öğrenilmiş tahmin (Manken Bedeni + Beden Farkı, ML düzeltme).
        scraped_garment: kıyafet kazınan üründen mi (manken ölçüsü + referans fotoğraf geçerli) yoksa elle mi yüklendi."""
        resolver = self._build_dims_resolver(product_record, use_ml_correction, scraped_garment,
                                             original_on_jpg_path, model_worn_size)
        self.router.garment_dims_resolver = resolver if resolver.active else None
        self.last_dims_resolver = resolver
        print(
            f"\n--- [VTON] GİYDİRME BAŞLIYOR: {user_image_path} "
            f"(Beden: {desired_size} | Kalıp: {fit_type} | Kategori: {garment_type}) ---"
        )
        user_bgr = cv2.imread(user_image_path)
        garment_bgra = cv2.imread(garment_image_path, cv2.IMREAD_UNCHANGED)
        if garment_bgra is None:
            from .paths import goruntu

            for fallback_g in [
                goruntu("temp_garment_extracted_yan.png"),
                goruntu("temp_garment_extracted_on.png"),
                goruntu("ayiklanmis_on.png"),
            ]:
                if os.path.exists(fallback_g):
                    garment_bgra = cv2.imread(fallback_g, cv2.IMREAD_UNCHANGED)
                    if garment_bgra is not None:
                        break

        if user_bgr is None or garment_bgra is None:
            return "Hata: Fotoğraflar okunamadı."

        if garment_bgra.ndim == 2:
            garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_GRAY2BGRA)
        elif garment_bgra.shape[2] == 3:
            diff_from_white = np.max(255 - garment_bgra, axis=2)
            if np.mean(diff_from_white < 15) > 0.05:
                alpha = np.where(diff_from_white < 15, 0, 255).astype(np.uint8)
                garment_bgra = np.dstack([garment_bgra, alpha])
            else:
                garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_BGR2BGRA)

        user_results = self.models.detect_pose(user_bgr, is_rgb=False)
        if not user_results.pose_landmarks:
            return "Hata: Kullanıcı pozisyonu bulunamadı."

        user_h, user_w = user_bgr.shape[:2]
        body_tensor = self.node_02.generate_body_tensor(user_results.pose_landmarks, user_w, user_h)
        is_side_profile = body_tensor.get("is_side_profile", False)
        is_back_view = body_tensor.get("is_back_view", False)

        l_sh = user_results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = user_results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]

        u_height = user_measurements.get("height") if user_measurements else None
        user_cm_per_pixel = self.calculate_scale_from_person(
            user_h, user_w, user_results.pose_landmarks, u_height
        )
        body_tensor["px_per_cm"] = 1.0 / max(user_cm_per_pixel, 1e-4)
        user_shoulder_px = math.hypot((l_sh.x - r_sh.x) * user_w, (l_sh.y - r_sh.y) * user_h)

        garment_cm_width, base_cm, modifier, hesap_raporu = self.calculate_garment_cm(
            user_shoulder_px,
            user_cm_per_pixel,
            garment_bgra,
            original_on_jpg_path,
            desired_size=desired_size,
            model_worn_size=model_worn_size,
            garment_type=garment_type,
            fit_type=fit_type,
            fabric_stretch=fabric_stretch,
            gender=gender,
        )

        route = CategoryRouter.resolve_route(garment_type)

        scaled_garment = self.resize_garment_for_user(
            garment_bgra,
            garment_cm_width,
            user_cm_per_pixel,
            is_side_profile,
            garment_length_cm=getattr(self, "last_garment_length_cm", 66.0),
            garment_type=garment_type,
            user_measurements=user_measurements,
            fit_type=fit_type,
            fabric_stretch=fabric_stretch,
            gender=gender,
            desired_size=desired_size,
        )

        # Build unified diffusion inputs, clean de-clothed plate & photorealistic category synthesis
        from .nodes.segmentation import load_anchors

        user_seg = self._get_user_seg_map(user_bgr)
        d_inputs = self.mask_generator.build_diffusion_inputs(
            user_bgr=user_bgr,
            garment_bgra=scaled_garment,
            pose_landmarks=user_results.pose_landmarks,
            scale_spec=self.last_scale_spec,
            seg_map=user_seg,
            is_side_profile=is_side_profile,
            is_back_view=is_back_view,
            # mankenli ürün fotoğrafının omuz noktaları (SegFormerNode → *_anchors.json); düz zeminde yok
            garment_anchors=load_anchors(garment_image_path),
        )
        diffusion_mask_u8 = d_inputs["mask_u8"]
        final_image = d_inputs["init_bgr"]
        declothed_plate = d_inputs.get("declothed_bgr", user_bgr)

        mask_output_name = output_name.replace(".jpg", "_mask.png")
        mask_rgba = np.zeros((user_h, user_w, 4), dtype=np.uint8)
        mask_rgba[diffusion_mask_u8 > 0] = [255, 255, 255, 255]
        mask_image = mask_rgba
        cv2.imwrite(output_name, final_image)
        cv2.imwrite(mask_output_name, mask_rgba)

        hd_output_name = output_name.replace(".jpg", "_HD_RENDER.jpg")
        has_dedicated_gpu_url = bool(colab_url and colab_url.strip())

        live_hd_success = False
        diffusion_person_path = output_name.replace(".jpg", "_dinit.jpg")
        diffusion_mask_path = output_name.replace(".jpg", "_dmask.png")
        cv2.imwrite(diffusion_mask_path, diffusion_mask_u8)
        cv2.imwrite(diffusion_person_path, final_image, [int(cv2.IMWRITE_JPEG_QUALITY), 97])

        def _paste_back(region_u8: Optional[np.ndarray] = None, base_bgr: Optional[np.ndarray] = None) -> None:
            # yalnız kıyafet bölgesi (+ kenar payı) difüzyondan alınır: ~2,5× büyütülen VAE çıktısı yüz, saç
            # ve arka planı yumuşatmasın / değiştirmesin
            # Geçiş bandı maskenin tamamen DIŞINDA kalır: maske içinde yerel ön çizim (eski TPS kıyafeti) yarı
            # saydam sızıp yen/omuz çevresinde koyu "hayalet" kenar bırakmasın.
            diff_bgr = cv2.imread(hd_output_name)
            if diff_bgr is None:
                return
            # kendi CatVTON maskemiz verildiyse maske dışındaki model çıktısı güvenilmez (kenar bulanıklığı): dar pay
            region = diffusion_mask_u8 if region_u8 is None else region_u8
            k = 31 if region_u8 is None else 9
            grow = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            base = final_image if base_bgr is None else base_bgr
            cv2.imwrite(hd_output_name, self._composite_diffusion_into_original(base, diff_bgr, grow, 13),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 97])

        def _idm(url: str) -> bool:
            try:
                ok = render_with_idm_vton(
                    person_img_path=user_image_path,
                    garment_img_path=garment_image_path,
                    output_path=hd_output_name,
                    mask_img_path=diffusion_mask_path,
                    colab_url=url,
                    is_side_profile=is_side_profile,
                    is_back_view=is_back_view,
                    landmarks=user_results.pose_landmarks,
                    garment_type=garment_type,
                    fit_type=fit_type,
                    init_person_img_path=diffusion_person_path,
                )
            except Exception as e:
                print(f"[HD] IDM-VTON hatası: {e}")
                return False
            if ok:
                _paste_back()
            return ok

        def _catvton() -> bool:
            # CatVTON maskenin içini tamamen yeniden çizer. Üst giyimde maske kullanıcının gövdesi + üst kolu +
            # beden silüetidir (hd_mask); kişi görseli orijinal fotoğraf (yerel çizim maske dışında görünmesin).
            person_path, mask_path, region = diffusion_person_path, diffusion_mask_path, None
            cloth_path = garment_image_path
            if is_side_profile:
                # yan manken fotoğrafından ayıklanan parça (kol/el/başka kıyafet karışık) yerine temiz ön kıyafet
                front_g = os.path.join(os.path.dirname(garment_image_path), "temp_garment_extracted_on.png")
                if os.path.exists(front_g):
                    cloth_path = front_g
            cloth = cv2.imread(cloth_path, cv2.IMREAD_UNCHANGED)
            if cloth is None:
                cloth = garment_bgra
            is_skirt = route.key == "lower_body_skirt"
            has_alpha = cloth.ndim == 3 and cloth.shape[2] == 4
            fill_kind = None   # render sonrası doluluk denetimi için hedef kıyafet türü (hd_mask.FILL_LABELS)
            garment_med = None
            skin_below = None   # kısa kalıpta etek ucu (y): altındaki kendi tayt/pantolonu HD sonrası tene döner
            if user_seg is not None and (route.canonical_category in ("upper_body", "full_body", "lower_body")):
                from .hd_mask import catvton_dress_mask, catvton_pants_mask, catvton_skirt_mask, catvton_upper_mask

                from .hd_mask import (catvton_jumpsuit_mask, hem_y_from_anchors, hem_y_from_table, leg_flare_of,
                                      resolve_sleeve)
                from .nodes.segmentation import load_anchors

                pname = str((product_record or {}).get("product_name") or "")
                table = (product_record or {}).get("size_table") or {}
                length_anchors = load_anchors(os.path.join(os.path.dirname(garment_image_path), "temp_garment_length.png"))
                sleeve = resolve_sleeve(pname, table, desired_size,
                                        length_anchors or load_anchors(garment_image_path))
                long_sleeve = sleeve == "long"
                # boy: ürün ölçü tablosu (elbise/etek) → ürünün mankenli fotoğrafı (kalça–diz oranı) → yerel tahmin
                d_rows = np.flatnonzero((diffusion_mask_u8 > 127).any(axis=1))
                low = pname.lower()
                is_jumpsuit = route.canonical_category == "full_body" and "tulum" in low
                # tulum tablosundaki 'Önden uzunluk' yakadan değil (107 cm tam boy tulum): tabloyla boy verilmez
                hem_y = None if is_jumpsuit else hem_y_from_table(
                    table, desired_size, route.key, user_results.pose_landmarks, user_w, user_h, user_cm_per_pixel,
                    waist_y=float(d_rows[0]) if d_rows.size else None,
                    user_height_cm=(user_measurements or {}).get("height"))
                if hem_y is None:
                    hem_y = hem_y_from_anchors(length_anchors, user_results.pose_landmarks, user_w, user_h)
                if hem_y is None and is_jumpsuit:
                    lmk = user_results.pose_landmarks.landmark
                    hem_y = 0.5 * (lmk[27].y + lmk[28].y) * user_h      # tulum: bilek hizası
                is_shorts = ("şort" in low or "sort " in low) and "etek" not in low
                if is_shorts:
                    is_skirt = False   # şort iki bacaklıdır: pantolon maskesi (etek maskesi bol etek çiziyordu)
                if route.canonical_category == "lower_body" and not (is_skirt and has_alpha):
                    from .hd_mask import LEG_EASE_BY_FIT

                    cmask = catvton_pants_mask(user_seg, diffusion_mask_u8, user_results.pose_landmarks, user_w, user_h,
                                               hem_y=hem_y, leg_flare=leg_flare_of(pname),
                                               leg_ease_frac=LEG_EASE_BY_FIT.get(CategoryRouter.fit_key_of(fit_type)))
                    fill_kind = "lower_body"
                elif is_skirt:
                    cmask = catvton_skirt_mask(user_seg, diffusion_mask_u8, cloth[:, :, 3],
                                               user_results.pose_landmarks, user_w, user_h, hem_y=hem_y,
                                               side=bool(is_side_profile))
                    fill_kind = "lower_body_skirt"
                elif is_jumpsuit:
                    cmask = catvton_jumpsuit_mask(user_seg, diffusion_mask_u8, user_results.pose_landmarks, user_w,
                                                  user_h, long_sleeve, sleeve=sleeve, hem_y=hem_y,
                                                  leg_flare=leg_flare_of(pname))
                    fill_kind = "jumpsuit"
                elif route.canonical_category == "full_body" and has_alpha:
                    cmask = catvton_dress_mask(user_seg, diffusion_mask_u8, cloth[:, :, 3],
                                               user_results.pose_landmarks, user_w, user_h, long_sleeve, hem_y=hem_y,
                                               sleeve=sleeve)   # elbise yandan A-kesim açılır: poz kestirimi
                    fill_kind = "full_body"
                else:
                    # boy: ürün tablosu (Önden uzunluk), yoksa ön mankenli fotoğrafın omuz→kalça oranı
                    upper_hem = hem_y_from_table(
                        table, desired_size, "upper_body", user_results.pose_landmarks, user_w, user_h,
                        user_cm_per_pixel, user_height_cm=(user_measurements or {}).get("height"))
                    if upper_hem is None:
                        # tabloda boy yok: ön mankenli fotoğraftaki omuz→kalça oranı (tüm görünümlerde aynı)
                        from .hd_mask import upper_hem_from_anchors

                        on_png = os.path.join(os.path.dirname(garment_image_path), "temp_garment_extracted_on.png")
                        on_img = cv2.imread(on_png, cv2.IMREAD_UNCHANGED)
                        upper_hem = upper_hem_from_anchors(
                            load_anchors(on_png), user_results.pose_landmarks, user_w, user_h,
                            garment_alpha=(on_img[:, :, 3] if on_img is not None and on_img.ndim == 3
                                           and on_img.shape[2] == 4 else None))
                    cmask = catvton_upper_mask(user_seg, diffusion_mask_u8, user_results.pose_landmarks, user_w,
                                               user_h, long_sleeve, sleeve=sleeve, hem_y=upper_hem)
                    fill_kind = "upper_body"
                # kısa etek / şort / elbise: etek ucunun altındaki kendi tayt/pantolonu HD sonrası yerelde tene döner
                # (bacak CatVTON maskesine girince model ten değil kıyafet çizdi: çorap / çizgili tayt, 3440993)
                if fill_kind in ("lower_body", "lower_body_skirt", "full_body"):
                    from .hd_mask import bare_legs_region

                    rows_c = np.flatnonzero(cmask.any(axis=1))
                    hem_eff = hem_y if hem_y is not None else (float(rows_c[-1]) if rows_c.size else None)
                    legs = bare_legs_region(user_seg, hem_eff, user_results.pose_landmarks, user_w, user_h)
                    if legs.any():
                        skin_below = hem_eff
                        print(f"[CatVTON] Etek ucu altındaki eski alt giyim HD sonrası tene dönecek ({int(legs.sum())} px)")
                from .hd_mask import absorb_hand_gaps

                cmask = absorb_hand_gaps(cmask, user_seg, user_bgr)   # parmak arasındaki eski kıyafet lekesi
                region = np.where(cmask, 255, 0).astype(np.uint8)
                # CatVTON maskeyi bulanıklaştırıp 0,5'ten eşikler: kenar içe kayınca içerideki dolgu (ten/gri) sızıp
                # kenarda renkli şerit çiziliyordu. Modele biraz genişletilmiş maske gider; geri yapıştırma dar maskeyle.
                pad = max(3, int(round(0.006 * max(user_h, user_w))))
                sent = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
                mask_path = output_name.replace(".jpg", "_cmask.png")
                cv2.imwrite(mask_path, sent)
                # maske içi: eski kıyafeti silinmiş temiz görüntü (maske kenarındaki eski kıyafet parçasını model
                # yeni kıyafetin yakası gibi sürdürmesin); dışı: orijinal fotoğraf (silme dolgusu görünmesin)
                from .hd_mask import catvton_person

                fill_bgr = None
                if has_alpha:
                    fab = cloth[:, :, 3] > 200
                    if fab.sum() > 500:   # ürünün baskın rengi (alt giyim dolgusu + bacak kompozitinde tayt ayrımı)
                        garment_med = np.median(cloth[:, :, :3][fab], axis=0).astype(np.uint8)
                        if route.canonical_category == "lower_body":
                            fill_bgr = garment_med
                person = catvton_person(user_bgr, declothed_plate, sent, user_seg,
                                        "jumpsuit" if is_jumpsuit else route.canonical_category, fill_bgr=fill_bgr)
                person_path = output_name.replace(".jpg", "_dclean.jpg")
                cv2.imwrite(person_path, person, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            render_kw = dict(person_img_path=person_path, garment_img_path=cloth_path, mask_img_path=mask_path,
                             server_url=colab_url, fill_holes=(route.canonical_category == "lower_body"),
                             crop=(route.canonical_category == "upper_body"))   # kırpma: baskı/doku netliği
            ok = render_with_catvton(output_path=hd_output_name, **render_kw)
            if ok and region is not None and fill_kind:
                self._retry_if_underfilled(hd_output_name, region, fill_kind, render_kw)
            from .inference_api import color_match_applies

            if ok and color_match_applies(route.canonical_category, str((product_record or {}).get("product_name") or "")):
                # difüzyon tonu ürün fotoğrafının rengine çekilir (bordo turuncuya kayıyordu). Kotta (desenli/
                # yıkamalı kumaş) ortanca renk eşleme dokuyu düzleştirip yeşile çekti: kotta uygulanmaz.
                from .inference_api import match_garment_color

                labels = {"upper_body": (4,), "full_body": (7, 4, 5),
                          "lower_body": (5, 7) if is_skirt else (6, 5)}[route.canonical_category]
                hd = cv2.imread(hd_output_name)
                g = cv2.imread(cloth_path, cv2.IMREAD_UNCHANGED)
                if hd is not None and g is not None:
                    cv2.imwrite(hd_output_name, match_garment_color(hd, g, labels=labels, region=region),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            if ok:
                # kendi maskemiz varsa (üst giyim / elbise) eski kıyafetin tamamı maskede: dışı orijinal fotoğraf
                _paste_back(region, user_bgr if region is not None else None)
            if ok and skin_below is not None and user_seg is not None:
                from .hd_mask import composite_bare_legs

                hd = cv2.imread(hd_output_name)
                if hd is not None and hd.shape[:2] == user_seg.shape[:2]:
                    garment = (region > 0) if region is not None else np.zeros(user_seg.shape[:2], bool)
                    cv2.imwrite(hd_output_name, composite_bare_legs(hd, user_bgr, user_seg, skin_below, garment,
                                                                       garment_bgr=garment_med),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            return ok

        render_status_msg = "Hızlı Mod (Anatomik Fotogerçekçi Vektörel + De-Clothing & Beden Uyarlaması)"
        catvton_url = bool(use_ai_render and has_dedicated_gpu_url and is_catvton_server(colab_url))
        replay = hd_replay_path(hd_output_name) if use_ai_render else None
        self._hd_replayed = replay is not None
        if replay:
            # kayıtlı HD (bel efekti zaten uygulanmış): yeniden çizilmez, ikinci kez efekt uygulanmaz
            import shutil

            if os.path.abspath(replay) != os.path.abspath(hd_output_name):
                shutil.copyfile(replay, hd_output_name)
            live_hd_success = True
            render_status_msg = "♻️ Kayıtlı HD render yeniden kullanıldı (VTON_HD_REPLAY_DIR)"
        elif catvton_url:
            # Kendi GPU sunucumuz (Kaggle) verildiyse yalnız o kullanılır; Hugging Face'e gidilmez (kota, gizlilik).
            live_hd_success = _catvton()
            if live_hd_success:
                render_status_msg = "✨ CatVTON HD AI Render Başarılı (Kaggle GPU, beden duyarlı maske)"
            else:
                render_status_msg = "⚠️ Kaggle GPU sunucusuna ulaşılamadı; Anatomik Hibrit Motor kullanıldı."
        elif use_ai_render:
            live_hd_success = _idm(colab_url)
            if live_hd_success:
                if has_dedicated_gpu_url:
                    render_status_msg = "✨ Google Colab / IDM-VTON HD AI Render Başarılı"
                else:
                    render_status_msg = "✨ Hugging Face (yisol/IDM-VTON) HD AI Render Başarılı"
            else:
                from .inference_api import hf_quota_note

                note = hf_quota_note()
                if has_dedicated_gpu_url:   # Kaggle/Colab adresi verildi: Hugging Face'e gidilmedi
                    render_status_msg = "⚠️ GPU sunucusuna (Kaggle) ulaşılamadı; yerel motor kullanıldı."
                else:
                    render_status_msg = (f"⚠️ {note}; yerel motor kullanıldı." if note else
                                         "⚠️ IDM-VTON (Hugging Face) yanıt vermedi; yerel motor kullanıldı.")

        dressed_source = final_image.copy()
        worn_mask_for_heatmap = mask_image[:, :, 0] if mask_image.ndim == 3 else mask_image
        hd_candidate = None
        ref_size_for_hd = desired_size
        if live_hd_success and os.path.exists(hd_output_name):
            # Canlı difüzyon zaten seçilen bedenin maskesiyle üretildi → yalnızca kıyafet maskesi çıkarılır
            hd_candidate = cv2.imread(hd_output_name)
            ref_size_for_hd = desired_size

        if hd_candidate is not None:
            if hd_candidate.shape[:2] != (user_h, user_w):
                hd_candidate = cv2.resize(hd_candidate, (user_w, user_h), interpolation=cv2.INTER_LANCZOS4)
            ref_spec = self.router.compute_asymmetric_drape_scaling(
                garment_bgra=garment_bgra,
                garment_cm_width=garment_cm_width,
                garment_length_cm=max(30.0, self.last_garment_length_cm - (
                    CategoryRouter.STANDARD_SIZE_TABLES["female"][CategoryRouter.normalize_size_label(desired_size)]["step"]
                    - CategoryRouter.STANDARD_SIZE_TABLES["female"][CategoryRouter.normalize_size_label(ref_size_for_hd)]["step"]
                ) * 1.5),
                user_cm_per_pixel=user_cm_per_pixel,
                user_measurements=user_measurements,
                category_or_garment_type=garment_type,
                fit_type=fit_type,
                fabric_stretch=fabric_stretch,
                is_side_profile=is_side_profile,
                gender=gender,
                desired_size=ref_size_for_hd,
            )
            dressed_source, worn_mask_for_heatmap = self._retarget_hd_to_size(
                hd_bgr=hd_candidate,
                plate_bgr=declothed_plate,
                route=route,
                landmarks=user_results.pose_landmarks,
                sel_spec=self.last_scale_spec,
                ref_spec=ref_spec,
                user_cm_per_pixel=user_cm_per_pixel,
            )
        dressed_source, worn_mask_for_heatmap = self._apply_fit_effects(
            dressed_source, worn_mask_for_heatmap, route, user_bgr, user_results.pose_landmarks,
            user_measurements, fabric_stretch, user_cm_per_pixel, d_inputs.get("orientation", "front"),
            product_name=str((product_record or {}).get("product_name") or ""))
        cv2.imwrite(output_name, dressed_source)
        cv2.imwrite(hd_output_name, dressed_source)

        heatmap_stats = {}
        self.last_recommendation = None
        self.last_model_look = None
        self.last_design_stretch = 0.0
        if user_measurements:
            try:
                self.last_recommendation = self.recommend_for_product(
                    garment_type, fit_type, fabric_stretch, gender, user_measurements, model_worn_size,
                    user_cm_per_pixel, desired_size)
            except Exception as e:  # öneri hatası giydirmeyi durdurmaz
                print(f"[Öneri] Ürüne özgü öneri atlandı: {e}")
        if user_measurements:
            heatmap_image = self.node_03.apply_heatmap_overlay(
                dressed_source,
                body_tensor,
                garment_cm_width,
                user_measurements,
                garment_type,
                user_original_bgr=user_bgr,
                segformer_node=getattr(self, "segformer_node", None),
                landmarks=user_results.pose_landmarks,
                warped_garment_mask=worn_mask_for_heatmap,
                fabric_stretch=fabric_stretch,
                fit_type=fit_type,
                desired_size=desired_size,
                scale_spec=self.last_scale_spec,
                gender=gender,
                orientation=d_inputs.get("orientation", "front"),
                waist_verdict=getattr(self, "last_waist_verdict", None),
                recommendation=self.last_recommendation,
                product_name=str((product_record or {}).get("product_name") or ""),
                design_stretch=float(getattr(self, "last_design_stretch", 0.0) or 0.0),
            )
            heatmap_stats = getattr(self.node_03, "last_heatmap_stats", {}) or {}
            heatmap_output_name = output_name.replace(".jpg", "_heatmap.jpg")
            cv2.imwrite(heatmap_output_name, heatmap_image)

        mesaj = self._build_verifiable_anthropometric_report(
            garment_type=garment_type,
            gender=gender,
            fit_type=fit_type,
            fabric_stretch=fabric_stretch,
            desired_size=desired_size,
            model_worn_size=model_worn_size,
            user_measurements=user_measurements or {"height": 170.0, "chest": 92.0, "waist": 74.0, "hips": 96.0},
            user_cm_per_pixel=user_cm_per_pixel,
            scale_spec=self.last_scale_spec,
            d_inputs=d_inputs,
            heatmap_stats=heatmap_stats,
            user_image_path=user_image_path,
            garment_image_path=garment_image_path,
            user_shape=(user_h, user_w),
            landmarks=user_results.pose_landmarks,
            render_status_msg=render_status_msg,
        )
        return mesaj


def run_vton_pipeline(
    person_img_path: str,
    garment_img_path: str,
    output_dir: str,
    garment_type: str = "Üst Giyim",
    fit_type: str = "Oversize / Rahat Kalıp",
    fabric_stretch: str = "Orta Esnek",
    user_measurements: Optional[dict] = None,
    gender: str = "Kadın",
    is_side_profile: bool = False,
    is_back_view: bool = False,
    colab_url: str = "",
) -> Optional[str]:
    """
    Tüm süreci birleştiren Ana Motor Köprüsü:
    1. Yön algılama ve maske oluşturma (build_diffusion_inputs üzerinden).
    2. Bipedal TPS warping (alt giyim) veya anatomik TPS warping (üst giyim) ile init_bgr üretimi.
    3. Difüzyon modeline (IDM-VTON) aktarım.
    4. Postprocess (Baskı kurtarma).
    """
    os.makedirs(output_dir, exist_ok=True)

    models = get_global_models()
    user_bgr = cv2.imread(person_img_path)
    garment_bgra = cv2.imread(garment_img_path, cv2.IMREAD_UNCHANGED)

    if user_bgr is None or garment_bgra is None:
        raise ValueError("Kullanıcı veya Kıyafet fotoğrafı okunamadı!")

    if garment_bgra.ndim == 2:
        garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_GRAY2BGRA)
    elif garment_bgra.shape[2] == 3:
        diff_from_white = np.max(255 - garment_bgra, axis=2)
        if np.mean(diff_from_white < 15) > 0.05:
            alpha = np.where(diff_from_white < 15, 0, 255).astype(np.uint8)
            garment_bgra = np.dstack([garment_bgra, alpha])
        else:
            garment_bgra = cv2.cvtColor(garment_bgra, cv2.COLOR_BGR2BGRA)

    pose = models.detect_pose(user_bgr, is_rgb=False)
    if not pose.pose_landmarks:
        raise ValueError("Kullanıcı vücut iskeleti tespit edilemedi!")

    seg_map = models.get_semantic_map(user_bgr)

    router = CategoryRouter(gender=gender)
    scale_spec = router.compute_asymmetric_drape_scaling(
        garment_bgra=garment_bgra,
        garment_cm_width=50.0,
        garment_length_cm=70.0,
        user_cm_per_pixel=0.3,
        user_measurements=user_measurements,
        category_or_garment_type=garment_type,
        fit_type=fit_type,
        fabric_stretch=fabric_stretch,
        is_side_profile=is_side_profile,
    )

    mask_gen = AnatomicalMaskGenerator(gender=gender)
    diff_inputs = mask_gen.build_diffusion_inputs(
        user_bgr=user_bgr,
        garment_bgra=garment_bgra,
        pose_landmarks=pose.pose_landmarks,
        scale_spec=scale_spec,
        seg_map=seg_map,
        is_side_profile=is_side_profile,
        is_back_view=is_back_view,
    )

    mask_u8 = diff_inputs["mask_u8"]
    init_bgr = diff_inputs["init_bgr"]

    mask_path = os.path.join(output_dir, "temp_diffusion_mask.png")
    cv2.imwrite(mask_path, mask_u8)

    init_person_path = os.path.join(output_dir, "temp_init_person.jpg")
    cv2.imwrite(init_person_path, init_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    hd_out_path = os.path.join(output_dir, "final_vton_result.jpg")

    success = render_with_idm_vton(
        person_img_path=person_img_path,
        garment_img_path=garment_img_path,
        output_path=hd_out_path,
        mask_img_path=mask_path,
        is_side_profile=is_side_profile,
        is_back_view=is_back_view,
        landmarks=pose.pose_landmarks,
        garment_type=garment_type,
        fit_type=fit_type,
        colab_url=colab_url,
        init_person_img_path=init_person_path,
    )

    if not success or not os.path.exists(hd_out_path):
        print("[UYARI] IDM-VTON aşamasında sorun oluştu veya kota aşıldı; fotogerçekçi TPS init_bgr döndürülüyor.")
        cv2.imwrite(hd_out_path, init_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    return hd_out_path
