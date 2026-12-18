"""RTMDet-nano + RTMW3D-L ONNX 3D pose inference engine for NobodyHere workbench."""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image

WORKBENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = WORKBENCH_DIR / ".models"

DET_MODEL_URL = "https://huggingface.co/bukuroo/RTMDet-ONNX/resolve/main/rtmdet-n-person.onnx"
POSE_MODEL_URL = "https://huggingface.co/RabbitDaisuke/rtmw3d-webgpu-onnx/resolve/main/onnx/rtmw3d-l-fp16.onnx"

DET_MODEL_PATH = MODELS_DIR / "rtmdet-n-person.onnx"
POSE_MODEL_PATH = MODELS_DIR / "rtmw3d-l-fp16.onnx"

DET_SIZE = 320
POSE_W = 288
POSE_H = 384

DET_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)  # BGR
DET_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)
POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
POSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

DET_SCORE_MIN = 0.40
KP_MIN = 0.25


def ensure_model(path: Path, url: str) -> Path:
    """Download ONNX weight into .models cache if missing."""
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _kp_inside(kp: dict[str, float], margin: float = 24.0, kp_min: float = KP_MIN) -> bool:
    return kp["c"] > kp_min and margin < kp["x"] < (512.0 - margin) and margin < kp["y"] < (512.0 - margin)


def _is_lower_valid(kp: dict[str, float], bbox512: dict[str, float], kp_min: float = KP_MIN) -> bool:
    """Reject lower-body landmarks hallucinated along the bottom edge of half-body crops."""
    if not _kp_inside(kp, 24.0, kp_min):
        return False
    if bbox512["y2"] >= 496.0 and kp["y"] >= bbox512["y2"] - 22.0:
        return False
    return True


def _compute_anchor(
    kp2d: list[dict[str, float]],
    bbox512: dict[str, float],
    kp_min: float = KP_MIN,
) -> tuple[dict[str, float], float, float, bool, bool]:
    """Compute isotropic AR anchor box (rabbit scale), human metric scale, and limb-visibility flags."""
    nose, l_eye, r_eye = kp2d[0], kp2d[1], kp2d[2]
    l_ear, r_ear = kp2d[3], kp2d[4]
    l_sh, r_sh = kp2d[5], kp2d[6]
    l_hip, r_hip = kp2d[11], kp2d[12]
    l_ank, r_ank = kp2d[15], kp2d[16]

    bw = max(bbox512["x2"] - bbox512["x1"], 8.0)
    bh = max(bbox512["y2"] - bbox512["y1"], 12.0)
    bcx = 0.5 * (bbox512["x1"] + bbox512["x2"])
    bcy = 0.5 * (bbox512["y1"] + bbox512["y2"])

    has_l_sh = l_sh["c"] > kp_min
    has_r_sh = r_sh["c"] > kp_min
    have_sh = has_l_sh and has_r_sh

    l_hip_ok = _is_lower_valid(l_hip, bbox512, kp_min)
    r_hip_ok = _is_lower_valid(r_hip, bbox512, kp_min)
    hips_valid = l_hip_ok or r_hip_ok
    have_hip_pair = l_hip_ok and r_hip_ok

    l_ank_ok = _is_lower_valid(l_ank, bbox512, kp_min)
    r_ank_ok = _is_lower_valid(r_ank, bbox512, kp_min)

    sh_mid_x = 0.5 * (l_sh["x"] + r_sh["x"]) if have_sh else (l_sh["x"] if has_l_sh else (r_sh["x"] if has_r_sh else bcx))
    sh_mid_y = 0.5 * (l_sh["y"] + r_sh["y"]) if have_sh else (l_sh["y"] if has_l_sh else (r_sh["y"] if has_r_sh else bcy - 0.18 * bh))
    hip_mid_x = 0.5 * (l_hip["x"] + r_hip["x"]) if have_hip_pair else (l_hip["x"] if l_hip_ok else (r_hip["x"] if r_hip_ok else bcx))
    hip_mid_y = 0.5 * (l_hip["y"] + r_hip["y"]) if have_hip_pair else (l_hip["y"] if l_hip_ok else (r_hip["y"] if r_hip_ok else bcy + 0.14 * bh))

    ankles_valid = l_ank_ok or r_ank_ok
    if ankles_valid and hips_valid:
        cand_ank_y = 0.5 * (l_ank["y"] + r_ank["y"]) if (l_ank_ok and r_ank_ok) else (l_ank["y"] if l_ank_ok else r_ank["y"])
        if cand_ank_y <= hip_mid_y + 15.0:
            ankles_valid = False

    torso_roll = 0.0
    spine_dx = sh_mid_x - hip_mid_x
    spine_up = hip_mid_y - sh_mid_y
    torso_h = math.hypot(spine_dx, spine_up)
    if have_sh and have_hip_pair and spine_up > 8.0:
        torso_roll = _clamp(-math.atan2(spine_dx, spine_up), -0.50, 0.50)

    vis_sh_y = sh_mid_y if (has_l_sh or has_r_sh) else -1.0
    px_per_unit = 0.0
    human_px_per_m = 0.0

    # Tier 1: uncropped ankles + shoulder (rabbit=1.070m, human=1.30m)
    if vis_sh_y > 0.0 and ankles_valid:
        ank_y = 0.5 * (l_ank["y"] + r_ank["y"]) if (l_ank_ok and r_ank_ok) else (l_ank["y"] if l_ank_ok else r_ank["y"])
        if (ank_y - vis_sh_y) > max(20.0, 0.35 * bh):
            px_per_unit = (ank_y - vis_sh_y) / 1.070
            human_px_per_m = (ank_y - vis_sh_y) / 1.30

    # Tier 2: uncropped hip + shoulder (rabbit=0.541m, human=0.56m)
    if px_per_unit <= 0.0 and vis_sh_y > 0.0 and hips_valid:
        hip_y = 0.5 * (l_hip["y"] + r_hip["y"]) if have_hip_pair else (l_hip["y"] if l_hip_ok else r_hip["y"])
        if hip_y - vis_sh_y > 15.0:
            px_per_unit = (hip_y - vis_sh_y) / 0.541
            human_px_per_m = (hip_y - vis_sh_y) / 0.56

    # Tier 3: chest-up / face + shoulders (reject hallucinated half-body lower joints)
    cos_yaw = 1.0
    if have_sh:
        ref_span = 0.46 * torso_h if (have_hip_pair and torso_h > 12.0) else 0.36 * bh
        if ref_span > 8.0:
            cos_yaw = _clamp((l_sh["x"] - r_sh["x"]) / ref_span, -1.0, 1.0)

    if px_per_unit <= 0.0 and vis_sh_y > 0.0:
        head_scale_r, head_scale_h = 0.0, 0.0
        if _kp_inside(l_eye, 24.0, kp_min) or _kp_inside(r_eye, 24.0, kp_min):
            eye_y = (
                0.5 * (l_eye["y"] + r_eye["y"])
                if (_kp_inside(l_eye, 24.0, kp_min) and _kp_inside(r_eye, 24.0, kp_min))
                else (l_eye["y"] if _kp_inside(l_eye, 24.0, kp_min) else r_eye["y"])
            )
            if vis_sh_y - eye_y > 8.0:
                head_scale_r = (vis_sh_y - eye_y) / 0.224
                head_scale_h = (vis_sh_y - eye_y) / 0.26
        elif _kp_inside(nose, 24.0, kp_min) and vis_sh_y - nose["y"] > 6.0:
            head_scale_r = (vis_sh_y - nose["y"]) / 0.165
            head_scale_h = (vis_sh_y - nose["y"]) / 0.19

        sh_scale_r, sh_scale_h = 0.0, 0.0
        if _kp_inside(l_sh, 24.0, kp_min) and _kp_inside(r_sh, 24.0, kp_min) and abs(l_sh["x"] - r_sh["x"]) > 8.0:
            sh_span = abs(l_sh["x"] - r_sh["x"])
            denom = max(0.50, abs(cos_yaw))
            sh_scale_r = sh_span / (denom * 0.36)
            sh_scale_h = sh_span / (denom * 0.38)

        if head_scale_r > 0.0 and sh_scale_r > 0.0:
            px_per_unit = 0.55 * head_scale_r + 0.45 * sh_scale_r
            human_px_per_m = 0.55 * head_scale_h + 0.45 * sh_scale_h
        elif head_scale_r > 0.0:
            px_per_unit, human_px_per_m = head_scale_r, head_scale_h
        elif sh_scale_r > 0.0:
            px_per_unit, human_px_per_m = sh_scale_r, sh_scale_h

    # Tier 4: head-only or bbox height fallback
    if px_per_unit <= 0.0:
        if _kp_inside(l_eye, 24.0, kp_min) and _kp_inside(r_eye, 24.0, kp_min) and abs(l_eye["x"] - r_eye["x"]) > 6.0:
            px_per_unit = abs(l_eye["x"] - r_eye["x"]) / (max(0.50, abs(cos_yaw)) * 0.085)
            human_px_per_m = px_per_unit * 1.10
        elif _kp_inside(l_ear, 24.0, kp_min) and _kp_inside(r_ear, 24.0, kp_min) and abs(l_ear["x"] - r_ear["x"]) > 10.0:
            px_per_unit = abs(l_ear["x"] - r_ear["x"]) / (max(0.50, abs(cos_yaw)) * 0.17)
            human_px_per_m = px_per_unit * 1.10
        else:
            px_per_unit = bh / 1.80
            human_px_per_m = bh / 1.72

    px_per_unit = _clamp(px_per_unit, 20.0, 900.0)
    human_px_per_m = _clamp(human_px_per_m if human_px_per_m > 0.0 else px_per_unit * 1.10, 20.0, 1000.0)
    out_w = (0.88 * px_per_unit) / 1.18
    out_h = (1.80 * px_per_unit) / 1.12
    out_cx, out_cy = bcx, bcy

    if has_l_sh or has_r_sh:
        if have_sh:
            sh_cx = 0.5 * (l_sh["x"] + r_sh["x"])
        elif _kp_inside(l_eye, 24.0, kp_min) and _kp_inside(r_eye, 24.0, kp_min):
            sh_cx = 0.5 * (l_eye["x"] + r_eye["x"])
        elif nose["c"] > kp_min:
            sh_cx = nose["x"]
        elif have_hip_pair:
            sh_cx = 0.5 * (l_hip["x"] + r_hip["x"])
        else:
            vis_sh_x = l_sh["x"] if has_l_sh else r_sh["x"]
            sh_cx = vis_sh_x + (-1.0 if has_l_sh else 1.0) * 0.18 * px_per_unit * cos_yaw
        out_cx = sh_cx + math.sin(torso_roll) * 0.44 * px_per_unit
        out_cy = vis_sh_y + math.cos(torso_roll) * 0.44 * px_per_unit
    elif _kp_inside(l_eye, 24.0, kp_min) or _kp_inside(r_eye, 24.0, kp_min):
        eye_cx = (
            0.5 * (l_eye["x"] + r_eye["x"])
            if (_kp_inside(l_eye, 24.0, kp_min) and _kp_inside(r_eye, 24.0, kp_min))
            else (l_eye["x"] if _kp_inside(l_eye, 24.0, kp_min) else r_eye["x"])
        )
        eye_cy = (
            0.5 * (l_eye["y"] + r_eye["y"])
            if (_kp_inside(l_eye, 24.0, kp_min) and _kp_inside(r_eye, 24.0, kp_min))
            else (l_eye["y"] if _kp_inside(l_eye, 24.0, kp_min) else r_eye["y"])
        )
        est_sh_x = eye_cx + math.sin(torso_roll) * 0.224 * px_per_unit
        est_sh_y = eye_cy + math.cos(torso_roll) * 0.224 * px_per_unit
        out_cx = est_sh_x + math.sin(torso_roll) * 0.44 * px_per_unit
        out_cy = est_sh_y + math.cos(torso_roll) * 0.44 * px_per_unit

    return {"cx": out_cx, "cy": out_cy, "w": out_w, "h": out_h}, px_per_unit, human_px_per_m, hips_valid, ankles_valid


class Rtmw3dEngine:
    """Two-stage RTMDet-nano (person detector) + RTMW3D-L (3D wholebody pose) ONNX engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        det_path = ensure_model(DET_MODEL_PATH, DET_MODEL_URL)
        pose_path = ensure_model(POSE_MODEL_PATH, POSE_MODEL_URL)
        self._provider = "CPUExecutionProvider"
        self._det_sess = ort.InferenceSession(str(det_path), providers=[self._provider])
        self._pose_sess = ort.InferenceSession(str(pose_path), providers=[self._provider])
        self._det_in = self._det_sess.get_inputs()[0].name
        self._pose_in = self._pose_sess.get_inputs()[0].name

    def infer(self, image_bytes: bytes) -> dict:
        t_start = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as raw:
            img = raw.convert("RGB")
        w0, h0 = img.size

        # Stage 1: RTMDet-nano 320x320 letterbox (BGR)
        t_det0 = time.perf_counter()
        det_scale = min(DET_SIZE / w0, DET_SIZE / h0)
        nw, nh = max(1, int(round(w0 * det_scale))), max(1, int(round(h0 * det_scale)))
        letterbox = Image.new("RGB", (DET_SIZE, DET_SIZE), (114, 114, 114))
        letterbox.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
        det_bgr = np.asarray(letterbox, dtype=np.float32)[..., ::-1]
        det_inp = np.transpose((det_bgr - DET_MEAN) / DET_STD, (2, 0, 1))[None, ...]

        with self._lock:
            dets, labels = self._det_sess.run(None, {self._det_in: det_inp})
        det_ms = (time.perf_counter() - t_det0) * 1000.0

        best = None
        best_rank = -1.0
        for box, cls_id in zip(dets[0], labels[0]):
            sc = float(box[4])
            if int(cls_id) != 0 or sc < DET_SCORE_MIN or not math.isfinite(sc):
                continue
            bx1 = _clamp(float(box[0]) / det_scale, 0.0, float(w0))
            by1 = _clamp(float(box[1]) / det_scale, 0.0, float(h0))
            bx2 = _clamp(float(box[2]) / det_scale, 0.0, float(w0))
            by2 = _clamp(float(box[3]) / det_scale, 0.0, float(h0))
            area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            rank = sc * math.sqrt(max(area, 1.0))
            if area > 64.0 and rank > best_rank:
                best_rank = rank
                best = (bx1, by1, bx2, by2, sc)

        if best is None:
            return {
                "detected": False,
                "provider": self._provider,
                "detMs": round(det_ms, 2),
                "poseMs": 0.0,
                "inferMs": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        x1, y1, x2, y2, det_score = best

        # Stage 2: 288x384 (3:4) ROI crop + RTMW3D-L
        t_pose0 = time.perf_counter()
        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        crop_w = max(x2 - x1, 16.0) * 1.25
        crop_h = max(y2 - y1, 24.0) * 1.25
        aspect = POSE_W / POSE_H
        if crop_w / crop_h > aspect:
            crop_h = crop_w / aspect
        else:
            crop_w = crop_h * aspect
        crop_x1 = bcx - crop_w * 0.5
        crop_y1 = bcy - crop_h * 0.5

        roi = img.transform(
            (POSE_W, POSE_H),
            Image.AFFINE,
            (crop_w / POSE_W, 0.0, crop_x1, 0.0, crop_h / POSE_H, crop_y1),
            resample=Image.BILINEAR,
        )
        pose_rgb = np.asarray(roi, dtype=np.float32)
        pose_inp = np.transpose((pose_rgb - POSE_MEAN) / POSE_STD, (2, 0, 1))[None, ...]

        with self._lock:
            kps_raw, scores_raw = self._pose_sess.run(None, {self._pose_in: pose_inp})
        pose_ms = (time.perf_counter() - t_pose0) * 1000.0

        sx_512 = 512.0 / w0
        sy_512 = 512.0 / h0
        bbox512 = {
            "x1": x1 * sx_512,
            "y1": y1 * sy_512,
            "x2": x2 * sx_512,
            "y2": y2 * sy_512,
            "score": det_score,
        }

        kp2d: list[dict[str, float]] = []
        raw_z: list[float] = []
        for idx in range(17):
            px_img = crop_x1 + float(kps_raw[0, idx, 0]) * (crop_w / POSE_W)
            py_img = crop_y1 + float(kps_raw[0, idx, 1]) * (crop_h / POSE_H)
            sc = float(scores_raw[0, idx])
            kp2d.append({
                "x": px_img * sx_512,
                "y": py_img * sy_512,
                "c": sc,
            })
            raw_z.append(float(kps_raw[0, idx, 2]))

        anchor, px_per_unit, human_px_per_m, hips_valid, ankles_valid = _compute_anchor(kp2d, bbox512)

        # Pelvis root in 512px and human meters for 3D Three.js coordinates (+X right, +Y up, +Z toward viewer).
        l_hip, r_hip = kp2d[11], kp2d[12]
        l_hip_ok = _is_lower_valid(l_hip, bbox512)
        r_hip_ok = _is_lower_valid(r_hip, bbox512)
        if l_hip_ok and r_hip_ok:
            root_x = 0.5 * (l_hip["x"] + r_hip["x"])
            root_y = 0.5 * (l_hip["y"] + r_hip["y"])
            root_z = 0.5 * (raw_z[11] + raw_z[12])
        elif l_hip_ok or r_hip_ok:
            hi = 11 if l_hip_ok else 12
            root_x, root_y, root_z = kp2d[hi]["x"], kp2d[hi]["y"], raw_z[hi]
        else:
            l_sh, r_sh = kp2d[5], kp2d[6]
            sh_ok = l_sh["c"] > KP_MIN and r_sh["c"] > KP_MIN
            sh_x = 0.5 * (l_sh["x"] + r_sh["x"]) if sh_ok else anchor["cx"]
            sh_y = 0.5 * (l_sh["y"] + r_sh["y"]) if sh_ok else (anchor["cy"] - 0.44 * px_per_unit)
            root_x = sh_x
            root_y = sh_y + 0.56 * human_px_per_m
            root_z = 0.5 * (raw_z[5] + raw_z[6])

        kp3d: list[dict[str, float]] = []
        for idx in range(17):
            kp3d.append({
                "x": (kp2d[idx]["x"] - root_x) / human_px_per_m,
                "y": -(kp2d[idx]["y"] - root_y) / human_px_per_m,
                "z": -(raw_z[idx] - root_z),
                "c": kp2d[idx]["c"],
            })

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "detected": True,
            "score": det_score,
            "provider": self._provider,
            "detMs": round(det_ms, 2),
            "poseMs": round(pose_ms, 2),
            "inferMs": round(total_ms, 2),
            "pxPerUnit": round(px_per_unit, 2),
            "humanPxPerM": round(human_px_per_m, 2),
            "hipsValid": hips_valid,
            "anklesValid": ankles_valid,
            "bbox": bbox512,
            "anchor": anchor,
            "kp2d": kp2d,
            "kp3d": kp3d,
        }
