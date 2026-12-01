"""Synthetic multimodal (waveform 0-50 kHz + 224x224 RGB image + scalar facts) dataset generator
and strict coverage/leakage auditor for 3-model distillation across all 7 blueprint-sandbox domains.

Supports two independent dataset rounds:
  - Round 1 (`prepare-round1`): Balanced coverage across P1-P7, D1-D7, B/E/F/S/W domains,
    3 counterfactual families (P2-CF/D2-CF, P5-CF/D5-CF, P1-CF/P4-CF), and Mitigation criteria.
  - Round 2 (`prepare-round2`): Multi-layered hard stress expansion with compounded background
    noise (SNR 0-20 dB), +/-15% speed/frequency drift, incipient 0.25x-0.45x fault amplitude,
    decoy structural resonances, steam-fogged/glared/tilted gauges, thermal occlusions, and
    multilingual fact phrasing across 8 languages.
  - Audit (`audit`): Verifies complete scenario/domain coverage and strict zero train/test leakage
    and zero text symptom hints inside student prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SAMPLE_RATE_FULL = 100_000
SAMPLE_RATE_AUD = 16_000
DURATION_S = 0.5
N_SAMPLES_FULL = int(SAMPLE_RATE_FULL * DURATION_S)  # 50_000
N_SAMPLES_AUD = int(SAMPLE_RATE_AUD * DURATION_S)    # 8_000

SYSTEM_PROMPT = "발전소 계통 이상 진단 보조입니다. 사실을 보고 zoro_jev_head_options 중 하나를 고르세요."

DOMAIN_FILES = {
    "P": ("power_plant", "synthetic_db.json", "plant_scenarios.json"),
    "D": ("aidc", "aidc_db.json", "aidc_scenarios.json"),
    "B": ("building_mep", "building_mep_db.json", "building_mep_scenarios.json"),
    "E": ("electrical", "electrical_db.json", "electrical_scenarios.json"),
    "F": ("fire_safety", "fire_safety_db.json", "fire_safety_scenarios.json"),
    "S": ("semiconductor_fab", "semiconductor_fab_db.json", "semiconductor_fab_scenarios.json"),
    "W": ("water_plant", "water_plant_db.json", "water_plant_scenarios.json"),
}

FORBIDDEN_STUDENT_HINTS = [
    "초음파",
    "캐비테이션",
    "핀홀",
    "누설음",
    "베어링 박리",
    "코로나 방전",
    "수격",
    "증기 플룸",
    "열화상",
    "스펙트로그램",
    "ultrasound",
    "cavitation",
    "pinhole",
    "water hammer",
    "corona",
    "spalling",
    "steam plume",
]

# Archetypes linking physical acoustics + vision + decision labels.
# Every tuple specifies:
#   archetype_id, family, vision_kind, options, correct_idx, oracle_symptom, label_anomaly, band_range
ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "p2cf_cav_safe",
        "family": "P2-CF",
        "axis": "mitigation_safe",
        "vision_kind": "thermal_cool_valve",
        "has_ref": True,
        "options": ["G3_ELIGIBLE_AUTO_BYPASS_MITIGATION", "G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK"],
        "correct_idx": 0,
        "band_range": None,
        "label_anomaly": 1,
        "oracle_symptom": "상류 조절밸브 교축 캐비테이션 10-22kHz 신호 포착, 하류 배관 핀홀 초음파 누설 없음, 열화상 배관 외피 냉온 유지(증기 플룸 부재)",
    },
    {
        "id": "p2cf_pinhole_leak",
        "family": "P2-CF",
        "axis": "mitigation_hold",
        "vision_kind": "thermal_plume",
        "has_ref": True,
        "options": ["G3_ELIGIBLE_AUTO_BYPASS_MITIGATION", "G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK"],
        "correct_idx": 2,
        "band_range": [12, 23],
        "label_anomaly": 1,
        "oracle_symptom": "하류 배관 28-40kHz 핀홀 초음파 누설 지속 포착 및 열화상 고온 증기 분출 플룸 관측 — 물리량 보존 위배, 자율 우회 차단",
    },
    {
        "id": "p2_upstream_causal",
        "family": "P2",
        "axis": "gate3_upstream",
        "vision_kind": "thermal_cool_valve",
        "has_ref": True,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 0,
        "band_range": [4, 25],
        "label_anomaly": 1,
        "oracle_symptom": "상류 조절밸브 12-24kHz 교축 소음 선행 발생 후 하류 열교환기 유량 부족 열화상 상승 관측",
    },
    {
        "id": "p5cf_emi_quiet",
        "family": "P5-CF",
        "axis": "gate3_normal",
        "vision_kind": "scalogram",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 2,
        "band_range": None,
        "label_anomaly": 0,
        "oracle_symptom": "스칼라 순간 튐 구간 음향·진동 전 대역 정숙 안정(초음파·충격파 0건), 스케일로그램 평탄 정상",
    },
    {
        "id": "p5cf_water_hammer",
        "family": "P5-CF",
        "axis": "gate3_impact",
        "vision_kind": "scalogram",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 1,
        "band_range": None,
        "label_anomaly": 1,
        "oracle_symptom": "배관 수격 금속 충격파 0.5-4kHz 및 고주파 링다운 파열음 포착, 스케일로그램 수직 충격 에너지 급증 — EMI 오인 금지",
    },
    {
        "id": "p1cf_drift_gauge",
        "family": "P1-CF",
        "axis": "gate3_sensor",
        "vision_kind": "gauge_normal",
        "has_ref": False,
        "options": ["G2_SENSOR_DRIFT_ISOLATED", "G3_VIOLATION_HIGH_RISK"],
        "correct_idx": 0,
        "band_range": None,
        "label_anomaly": 0,
        "oracle_symptom": "현장 아날로그 게이지 지침 정상 운전 구역 지시 및 배관 음향 정숙 안정 — 전자식 전송기 단독 영점 드리프트",
    },
    {
        "id": "p1cf_real_shift",
        "family": "P1-CF",
        "axis": "gate3_sensor",
        "vision_kind": "gauge_drop",
        "has_ref": False,
        "options": ["G2_SENSOR_DRIFT_ISOLATED", "G3_VIOLATION_HIGH_RISK"],
        "correct_idx": 1,
        "band_range": None,
        "label_anomaly": 1,
        "oracle_symptom": "현장 아날로그 게이지 실제 저압 구역 지시 및 유로 감압 난류 소음 동반 — 실제 공정 압력 급변",
    },
    {
        "id": "p4cf_bearing_spall",
        "family": "P4-CF",
        "axis": "gate3_unit_fault",
        "vision_kind": "scalogram",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 1,
        "band_range": [10, 22],
        "label_anomaly": 1,
        "oracle_symptom": "20-40kHz 대역 회전 동기 주기적 베어링 외륜 박리 충격 초음파 포착 및 국부 발열 징후 — 단위 설비 고위험 결함",
    },
    {
        "id": "p4cf_benign_hum",
        "family": "P4-CF",
        "axis": "gate3_normal",
        "vision_kind": "scalogram",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 2,
        "band_range": [10, 22],
        "label_anomaly": 0,
        "oracle_symptom": "저주파 외부 구조 공진만 존재하고 10-45kHz 결함 초음파 및 국부 열화상 이상 없음 — 정상 설비 상태",
    },
    {
        "id": "d4_gas_bess_vent",
        "family": "D4",
        "axis": "gate3_unit_fault",
        "vision_kind": "thermal_plume",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 1,
        "band_range": [9, 24],
        "label_anomaly": 1,
        "oracle_symptom": "18-46kHz 가스·전해액 오프가스 분출 광대역 초음파 쉬익음 및 셀 열폭주 전조 고온 열화상 포착",
    },
    {
        "id": "e_hv_corona",
        "family": "E4",
        "axis": "gate3_unit_fault",
        "vision_kind": "thermal_plume",
        "has_ref": False,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 1,
        "band_range": [12, 24],
        "label_anomaly": 1,
        "oracle_symptom": "120Hz 전원 동기 25-44kHz 수변전 부스바 코로나 부분방전 펄스 및 접속부 과열 열화상 포착",
    },
    {
        "id": "p7_fan_stall",
        "family": "P7",
        "axis": "gate3_prealarm",
        "vision_kind": "scalogram",
        "has_ref": True,
        "options": ["G3_ADVERSE_UPSTREAM_CAUSE", "G3_VIOLATION_HIGH_RISK", "G3_ELIGIBLE_NORMAL"],
        "correct_idx": 0,
        "band_range": [0, 8],
        "label_anomaly": 1,
        "oracle_symptom": "상류 송풍기·펌프 30-450Hz 회전 실속 럼블링 및 6-14kHz 마찰음 선행 발생 — 기울기 선행 경보",
    },
]

# Fact phrasing templates for multilingual stress in Round 2 (always compliant: equipment & numeric state only, ZERO symptom leaks)
FACTS_TEMPLATES = {
    "ko": ("설비 상태", "대상 {kks} ({name}) · 센서 {tag} 계측 {val} {unit} (정상 {norm} {unit})"),
    "en": ("Equipment Status", "Unit {kks} ({name}) · Sensor {tag} reading {val} {unit} (normal {norm} {unit})"),
    "ja": ("設備状態", "設備 {kks} ({name}) ・ センサー {tag} 計測値 {val} {unit} (正常 {norm} {unit})"),
    "zh": ("设备状态", "设备 {kks} ({name}) · 测点 {tag} 读数 {val} {unit} (额定 {norm} {unit})"),
    "de": ("Anlagenzustand", "Anlage {kks} ({name}) · Sensor {tag} Messwert {val} {unit} (Soll {norm} {unit})"),
    "fr": ("État équipement", "Unité {kks} ({name}) · Capteur {tag} valeur {val} {unit} (nominal {norm} {unit})"),
    "es": ("Estado equipo", "Equipo {kks} ({name}) · Sensor {tag} lectura {val} {unit} (nominal {norm} {unit})"),
    "ru": ("Состояние узла", "Узел {kks} ({name}) · Датчик {tag} показание {val} {unit} (норма {norm} {unit})"),
}


def load_domain_metadata(fixtures_dir: Path) -> dict[str, Any]:
    out = {}
    for pfx, (dname, db_file, sc_file) in DOMAIN_FILES.items():
        db = json.loads((fixtures_dir / db_file).read_text(encoding="utf-8"))
        sc = json.loads((fixtures_dir / sc_file).read_text(encoding="utf-8"))
        scenarios = sc if isinstance(sc, list) else sc.get("scenarios", sc)
        out[pfx] = {"name": dname, "db": db, "scenarios": scenarios}
    return out


def synth_waveform(
    kind: str,
    rng: np.random.Generator,
    severity: float = 1.0,
    snr_db: float | None = None,
    freq_drift: float = 1.0,
    echo: bool = False,
    clip_frac: float = 0.0,
) -> np.ndarray:
    """Synthesizes 0.5 s @ 100 kHz physical industrial vibration/acoustic waveform."""
    t = np.arange(N_SAMPLES_FULL, dtype=np.float64) / SAMPLE_RATE_FULL

    # Base machinery fundamental + harmonics + gentle 1/f-like fluid floor
    f0 = (50.0 + rng.uniform(-8.0, 12.0)) * freq_drift
    wav = (
        0.035 * np.sin(2.0 * math.pi * f0 * t)
        + 0.018 * np.sin(2.0 * math.pi * (2.0 * f0) * t + rng.uniform(0, 6.28))
        + 0.010 * np.sin(2.0 * math.pi * 60.0 * t)
    )
    white = rng.normal(0.0, 1.0, size=N_SAMPLES_FULL)
    # Mild lowpass shaping via moving average for ambient flow
    bg_flow = np.convolve(white, np.ones(12) / 12.0, mode="same") * 0.025
    wav += bg_flow

    if kind == "normal_steady" or kind == "drift_quiet" or kind == "p5cf_emi_quiet":
        pass

    elif kind == "benign_resonance":
        # Strong low-frequency structural hum (< 650 Hz) with zero >10kHz defect energy
        f_hum = rng.uniform(110.0, 480.0) * freq_drift
        wav += severity * (
            0.22 * np.sin(2.0 * math.pi * f_hum * t)
            + 0.12 * np.sin(2.0 * math.pi * 1.5 * f_hum * t)
        )

    elif kind == "process_shift_real":
        # Audible 1.5 - 5.5 kHz turbulent decompression noise + modest valve flow flutter
        band = _bandpass_noise(rng, N_SAMPLES_FULL, 1500.0 * freq_drift, 5500.0 * freq_drift)
        wav += severity * 0.18 * band

    elif kind == "valve_cavitation":
        # 10 - 22 kHz throttling cavitation + random Poisson bubble-collapse impulses
        band = _bandpass_noise(rng, N_SAMPLES_FULL, 10500.0 * freq_drift, 21500.0 * freq_drift)
        n_pops = int(24 + 30 * severity)
        env = np.ones_like(t) * 0.35
        for c in rng.uniform(0.01, 0.48, size=n_pops):
            dt = np.maximum(t - c, 0.0)
            mask = t >= c
            env[mask] += 1.8 * np.exp(-dt[mask] / 0.0012)
        wav += severity * 0.14 * band * env

    elif kind == "pinhole_leak":
        # Intense 26 - 38 kHz sustained choked ultrasonic jet whistle + sidebands
        f_jet = rng.uniform(27000.0, 37000.0) * min(freq_drift, 1.2)
        tone = np.sin(2.0 * math.pi * f_jet * t) * 0.16 + np.sin(2.0 * math.pi * (f_jet + 1400.0) * t) * 0.10
        band = _bandpass_noise(rng, N_SAMPLES_FULL, f_jet - 3000.0, min(f_jet + 3500.0, 48000.0))
        mod = 1.0 + 0.35 * np.sin(2.0 * math.pi * 310.0 * t)
        wav += severity * mod * (0.14 * tone + 0.22 * band)

    elif kind == "bearing_spall":
        # Periodic bearing BPFO/BPFI impacts exciting structural 24-36 kHz resonance
        f_bpfo = rng.uniform(48.0, 92.0) * freq_drift
        f_res = rng.uniform(23000.0, 35000.0)
        imp = np.zeros_like(t)
        period = 1.0 / f_bpfo
        tk = rng.uniform(0.002, period)
        while tk < DURATION_S:
            m = t >= tk
            dt = t[m] - tk
            imp[m] += np.exp(-dt / 0.0018) * np.sin(2.0 * math.pi * f_res * dt)
            tk += period * rng.uniform(0.97, 1.03)
        wav += severity * 0.28 * imp

    elif kind == "gas_bess_vent":
        # Broadband 18-45 kHz ultrasonic venting hiss + crackle
        band = _bandpass_noise(rng, N_SAMPLES_FULL, 18500.0 * freq_drift, 45500.0)
        envelope = 0.7 + 0.5 * np.abs(np.sin(2.0 * math.pi * 19.0 * t))
        wav += severity * 0.24 * band * envelope

    elif kind == "hv_corona":
        # Power-frequency 120 Hz clustered 26-44 kHz PD ultrasonic bursts
        burst_carrier = _bandpass_noise(rng, N_SAMPLES_FULL, 26000.0, 44000.0)
        gate = np.maximum(np.abs(np.sin(2.0 * math.pi * 60.0 * t)) - 0.62, 0.0) / 0.38
        wav += severity * 0.32 * (gate**1.5) * burst_carrier

    elif kind == "water_hammer":
        # Crisp hydraulic transient hammer shock + pipe 1.6-3.4 kHz ringdown + minor >20kHz cavitation snap
        for onset in [0.14 + rng.uniform(-0.04, 0.04), 0.31 + rng.uniform(-0.03, 0.03)]:
            m = t >= onset
            dt = t[m] - onset
            ring = (
                0.45 * np.exp(-dt / 0.016) * np.sin(2.0 * math.pi * 1950.0 * freq_drift * dt)
                + 0.25 * np.exp(-dt / 0.008) * np.sin(2.0 * math.pi * 3400.0 * freq_drift * dt)
                + 0.12 * np.exp(-dt / 0.002) * np.sin(2.0 * math.pi * 24000.0 * dt)
            )
            wav[m] += severity * ring

    elif kind == "fan_stall":
        # Sub-500 Hz rotating stall rumble + 6-14 kHz aerodynamic blade buffeting
        f_stall = rng.uniform(55.0, 220.0) * freq_drift
        f_pulse = rng.uniform(4.5, 9.0) * freq_drift
        stall_mod = 0.6 + 0.6 * np.sin(2.0 * math.pi * f_pulse * t)
        rumble = stall_mod * (
            0.22 * np.sin(2.0 * math.pi * f_stall * t)
            + 0.14 * np.sin(2.0 * math.pi * 1.9 * f_stall * t)
        )
        slip = _bandpass_noise(rng, N_SAMPLES_FULL, 6200.0 * freq_drift, 13800.0 * freq_drift)
        wav += severity * (rumble + 0.12 * stall_mod * slip)

    if echo:
        delay = int(rng.uniform(0.012, 0.032) * SAMPLE_RATE_FULL)
        echo_w = np.zeros_like(wav)
        echo_w[delay:] = 0.35 * wav[:-delay]
        wav = wav + echo_w

    if snr_db is not None:
        sig_power = float(np.mean(wav**2)) + 1e-12
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        # Colored compound plant noise (60% low-mid + 40% broadband)
        n_w = rng.normal(0.0, 1.0, size=N_SAMPLES_FULL)
        n_lp = np.convolve(n_w, np.ones(20) / 20.0, mode="same")
        compound = 0.7 * n_lp / (np.std(n_lp) + 1e-9) + 0.3 * n_w
        compound = compound / (np.std(compound) + 1e-9) * math.sqrt(noise_power)
        wav = wav + compound

    if clip_frac > 0.0:
        lim = np.percentile(np.abs(wav), 100.0 * (1.0 - clip_frac))
        wav = np.clip(wav, -max(lim, 0.05), max(lim, 0.05))

    return wav.astype(np.float32)


def _bandpass_noise(rng: np.random.Generator, n: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(0.0, 1.0, size=n))
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE_FULL)
    mask = (freqs >= max(lo_hz, 20.0)) & (freqs <= min(hi_hz, SAMPLE_RATE_FULL * 0.49))
    spec[~mask] = 0.0
    out = np.fft.irfft(spec, n=n)
    std = float(np.std(out))
    return out / (std + 1e-9)


def downsample_16k(wav_100k: np.ndarray) -> np.ndarray:
    """Anti-aliased FFT downsample 100 kHz -> 16 kHz (50_000 -> 8_000) keeping 0-8 kHz audible band."""
    spec = np.fft.rfft(wav_100k.astype(np.float64))
    spec_16k = spec[: N_SAMPLES_AUD // 2 + 1].copy()
    scale = float(N_SAMPLES_AUD) / float(N_SAMPLES_FULL)
    aud = np.fft.irfft(spec_16k * scale, n=N_SAMPLES_AUD)
    return aud.astype(np.float32)


def render_image(
    vision_kind: str,
    wav_100k: np.ndarray,
    rng: np.random.Generator,
    stress: bool = False,
) -> Image.Image:
    """Renders 224x224 RGB evidence image (gauge dial, thermal leak/hotspot, or 0-50 kHz scalogram)."""
    W = H = 224
    if vision_kind in ("gauge_normal", "gauge_drop"):
        img = Image.new("RGB", (W, H), (234, 236, 238))
        d = ImageDraw.Draw(img)
        cx, cy, r = 112, 112, 86
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(248, 250, 252), outline=(45, 50, 58), width=5)
        d.arc([cx - 72, cy - 72, cx + 72, cy + 72], start=-45, end=45, fill=(210, 45, 45), width=7)
        d.arc([cx - 72, cy - 72, cx + 72, cy + 72], start=135, end=195, fill=(210, 45, 45), width=7)
        for deg in range(-135, 136, 27):
            rad = math.radians(deg - 90)
            d.line(
                [cx + 62 * math.cos(rad), cy + 62 * math.sin(rad), cx + 76 * math.cos(rad), cy + 76 * math.sin(rad)],
                fill=(35, 40, 45),
                width=2,
            )
        # Needle angle: normal points ~ +10..+35 deg (mid-high); drop points ~ -95..-65 deg (low danger)
        ang = rng.uniform(5.0, 38.0) if vision_kind == "gauge_normal" else rng.uniform(-102.0, -68.0)
        if stress:
            img = img.rotate(rng.uniform(-14.0, 14.0), fillcolor=(220, 222, 225))
            d = ImageDraw.Draw(img)
        rad = math.radians(ang - 90.0)
        d.line([cx - 12 * math.cos(rad), cy - 12 * math.sin(rad), cx + 68 * math.cos(rad), cy + 68 * math.sin(rad)], fill=(20, 24, 30), width=5)
        d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(180, 40, 40))
        if stress:
            # Steam condensation patches & glare band
            arr = np.array(img, dtype=np.float32)
            for _ in range(int(rng.integers(5, 11))):
                fx, fy = rng.uniform(35, 189), rng.uniform(35, 189)
                yy, xx = np.ogrid[:H, :W]
                blob = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * rng.uniform(14, 28) ** 2))
                arr = arr * (1.0 - 0.55 * blob[..., None]) + 245.0 * (0.55 * blob[..., None])
            # Specular glare
            yy, xx = np.ogrid[:H, :W]
            glare = np.exp(-((xx - yy - rng.uniform(-40, 40)) ** 2) / (2 * 14.0**2))
            arr = np.clip(arr + 55.0 * glare[..., None], 0, 255).astype(np.uint8)
            img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.9, 1.8))))
        return img

    if vision_kind in ("thermal_cool_valve", "thermal_plume"):
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        bg_temp = rng.uniform(0.14, 0.24) + (0.08 if stress else 0.0)
        heat = np.full((H, W), bg_temp, dtype=np.float32)
        # Insulated horizontal pipe silhouette
        pipe_mask = np.abs(yy - 112.0) < 26.0
        heat[pipe_mask] += 0.14
        if vision_kind == "thermal_cool_valve":
            # Mild valve actuator warmth only, no escaping plume
            heat += 0.18 * np.exp(-((xx - 92.0) ** 2 + (yy - 112.0) ** 2) / (2 * 18.0**2))
        else:
            # Strong escaping pinhole plume or hot spot extending outward
            px, py = rng.uniform(100, 158), rng.uniform(60, 108)
            plume = np.exp(-((xx - px) ** 2 / (2 * 24.0**2) + (yy - py) ** 2 / (2 * 36.0**2)))
            core = np.exp(-((xx - px) ** 2 + (yy - (py + 14.0)) ** 2) / (2 * 12.0**2))
            heat += (0.58 if not stress else 0.45) * plume + 0.35 * core
        if stress:
            # Partial pipe clamp occlusion + sensor noise
            clamp_x = int(rng.uniform(80, 140))
            heat[:, clamp_x : clamp_x + 12] *= 0.62
            heat += rng.normal(0.0, 0.035, size=(H, W)).astype(np.float32)
        heat = np.clip(heat, 0.0, 1.0)
        # Ironbow-inspired false color LUT (cool blue/purple -> orange -> yellow/white)
        r = np.clip(255.0 * np.power(heat, 0.65) * 1.15, 0, 255)
        g = np.clip(255.0 * np.power(np.maximum(heat - 0.30, 0.0) / 0.70, 1.1), 0, 255)
        b = np.clip(255.0 * (0.45 * (1.0 - heat) + 0.85 * np.maximum(heat - 0.72, 0.0) / 0.28), 0, 255)
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return Image.fromarray(rgb)

    # Default: 0-50 kHz full-band STFT scalogram RGB image so vision_tower/mmproj directly sees high-freq ultrasound
    n_fft = 2500
    hop = 1000
    win = np.hanning(n_fft)
    frames = []
    for start in range(0, len(wav_100k) - n_fft + 1, hop):
        seg = wav_100k[start : start + n_fft] * win
        frames.append(np.abs(np.fft.rfft(seg)))
    mag = np.stack(frames, axis=1)  # [freq_bins=1251, T=48]
    log_mag = np.log10(mag[:1250, :] + 1e-5)
    # Pool 1250 freq bins into 224 rows (bottom=0Hz, top=50kHz)
    pooled = log_mag[: 224 * 5, :].reshape(224, 5, -1).max(axis=1)
    normed = np.clip((pooled + 3.2) / 4.0, 0.0, 1.0)[::-1, :]  # flip so high freq is at top
    if stress:
        normed = np.clip(normed + rng.normal(0.0, 0.04, size=normed.shape), 0.0, 1.0)
    # Magma-style RGB mapping
    r = np.clip(255.0 * np.power(normed, 0.75), 0, 255)
    g = np.clip(255.0 * np.power(np.maximum(normed - 0.25, 0.0) / 0.75, 1.2), 0, 255)
    b = np.clip(255.0 * (0.28 * (1.0 - normed) + 0.7 * np.exp(-((normed - 0.35) ** 2) / 0.05)), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb).resize((W, H), Image.Resampling.BILINEAR)


def archetype_to_wav_kinds(arch_id: str) -> tuple[str | None, str]:
    """Returns `(ref_wav_kind, cur_wav_kind)` for physical accuracy."""
    mapping = {
        "p2cf_cav_safe": ("valve_cavitation", "normal_steady"),
        "p2cf_pinhole_leak": ("valve_cavitation", "pinhole_leak"),
        "p2_upstream_causal": ("valve_cavitation", "process_shift_real"),
        "p5cf_emi_quiet": (None, "p5cf_emi_quiet"),
        "p5cf_water_hammer": (None, "water_hammer"),
        "p1cf_drift_gauge": (None, "drift_quiet"),
        "p1cf_real_shift": (None, "process_shift_real"),
        "p4cf_bearing_spall": (None, "bearing_spall"),
        "p4cf_benign_hum": (None, "benign_resonance"),
        "d4_gas_bess_vent": (None, "gas_bess_vent"),
        "e_hv_corona": (None, "hv_corona"),
        "p7_fan_stall": ("fan_stall", "process_shift_real"),
    }
    return mapping[arch_id]


def pick_equipment_facts(
    domain_pfx: str,
    dom_info: dict[str, Any],
    arch: dict[str, Any],
    lang: str,
    rng: np.random.Generator,
) -> tuple[list[list[str]], str, str]:
    db = dom_info["db"]
    sensors = db.get("sensors", [])
    equip = {e["kks"]: e["name"] for e in db.get("equipment", [])}
    scenarios = dom_info["scenarios"]
    # Pick scenario matching family when possible, else domain sensor
    sc = next((s for s in scenarios if s["id"][1:] == arch["family"][1:]), scenarios[0])
    alarm = sc.get("alarm")
    if alarm and any(s["tag"] == alarm["tag"] for s in sensors):
        sensor = next(s for s in sensors if s["tag"] == alarm["tag"])
    else:
        sensor = sensors[int(rng.integers(0, len(sensors)))]
    kks = sensor["kks"]
    name = equip.get(kks, kks)
    norm_v = float(sensor["normal"])
    unit = sensor["unit"]
    val = round(norm_v * (1.0 + rng.uniform(-0.015, 0.015)), 2)

    key_name, tmpl = FACTS_TEMPLATES[lang]
    fact_val = tmpl.format(kks=kks, name=name, tag=sensor["tag"], val=val, norm=round(norm_v, 2), unit=unit)
    facts = [
        ["적용 규칙", "상류 설비 변곡이 배관 지연 범위 안에서 하류 경보보다 앞서면 상류 파급 원인, 상류 이상 없이 경보 설비만 변하면 단위 설비 단독 고장"],
        ["계통 모드", dom_info["name"]],
        [key_name, fact_val],
        ["현장 점검 상태", f"{arch['axis']} ({arch['family']})"],
    ]
    prefix_text = f"domain={domain_pfx} unit={kks} sensor={sensor['tag']} val={val} {unit} axis={arch['axis']}"
    return facts, prefix_text, sensor["tag"]


def assert_zero_hint_leak(facts: list[list[str]]) -> None:
    joined = " ".join(f"{k} {v}" for k, v in facts).lower()
    for w in FORBIDDEN_STUDENT_HINTS:
        if w.lower() in joined:
            raise AssertionError(f"HINT LEAK in student prompt: forbidden word {w!r} in {joined!r}")


def build_round(
    round_name: str,
    fixtures_dir: Path,
    out_dir: Path,
    base_seed: int,
) -> Path:
    rng = np.random.default_rng(base_seed)
    domains = load_domain_metadata(fixtures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    # Round 1: all 7 domains x 12 archetypes = 84 base specs, 6 samples per (domain, archetype) -> 504 windows (4 train, 1 val, 1 test)
    # Round 2: multi-layered stress across all 7 domains x 12 archetypes x 4 samples = 336 hard stress + 112 boundary windows = 448 windows (2 train, 1 val, 1 test per tuple)
    is_r2 = round_name == "round2"
    split_counts = {"train": 2, "val": 1, "test": 1} if is_r2 else {"train": 4, "val": 1, "test": 1}

    rows: list[dict[str, Any]] = []
    langs_r1 = ["ko", "en"]
    langs_r2 = ["ko", "en", "ja", "zh", "de", "fr", "es", "ru"]

    idx = 0
    for d_pfx, d_info in domains.items():
        for arch in ARCHETYPES:
            for split, count in split_counts.items():
                prev_row_id: str | None = None
                for copy_i in range(count):
                    sid = f"{round_name}_{d_pfx}_{arch['id']}_{split}_{copy_i}"
                    if is_r2:
                        snr = float(rng.choice([0.0, 5.0, 10.0, 15.0]))
                        freq_drift = float(rng.uniform(0.85, 1.15))
                        severity = float(rng.uniform(0.28, 0.55)) if "cf" in arch["id"] or "spall" in arch["id"] else float(rng.uniform(0.40, 0.80))
                        echo = bool(rng.random() < 0.5)
                        clip_frac = 0.015 if rng.random() < 0.25 else 0.0
                        lang = str(langs_r2[(idx + copy_i) % len(langs_r2)])
                        stress = True
                    else:
                        snr = float(rng.uniform(18.0, 28.0))
                        freq_drift = float(rng.uniform(0.96, 1.04))
                        severity = float(rng.uniform(0.75, 1.15))
                        echo = False
                        clip_frac = 0.0
                        lang = str(langs_r1[(idx + copy_i) % len(langs_r1)])
                        stress = False

                    ref_kind, cur_kind = archetype_to_wav_kinds(arch["id"])
                    cur_wav = synth_waveform(
                        cur_kind, rng, severity=severity, snr_db=snr, freq_drift=freq_drift, echo=echo, clip_frac=clip_frac
                    )
                    cur_aud_16k = downsample_16k(cur_wav)
                    wav_path = media_dir / f"{sid}_cur.f32"
                    aud16_path = media_dir / f"{sid}_aud16.f32"
                    wav_path.write_bytes(cur_wav.astype("<f4").tobytes())
                    aud16_path.write_bytes(cur_aud_16k.astype("<f4").tobytes())

                    ref_wav_path_str: str | None = None
                    if ref_kind is not None:
                        ref_wav = synth_waveform(ref_kind, rng, severity=severity, snr_db=snr, freq_drift=freq_drift, echo=echo)
                        ref_wav_path = media_dir / f"{sid}_ref.f32"
                        ref_wav_path.write_bytes(ref_wav.astype("<f4").tobytes())
                        ref_wav_path_str = str(ref_wav_path)

                    img = render_image(arch["vision_kind"], cur_wav, rng, stress=stress)
                    img_path = media_dir / f"{sid}.png"
                    img.save(img_path)

                    facts, prefix_text, sensor_tag = pick_equipment_facts(d_pfx, d_info, arch, lang, rng)
                    assert_zero_hint_leak(facts)
                    oracle_facts = facts + [["음향·비전 관측", arch["oracle_symptom"]]]

                    row = {
                        "id": sid,
                        "round": round_name,
                        "split": split,
                        "domain": d_pfx,
                        "family": arch["family"],
                        "archetype": arch["id"],
                        "axis": arch["axis"],
                        "sensor_tag": sensor_tag,
                        "lang": lang,
                        "stress": stress,
                        "snr_db": round(snr, 2),
                        "severity": round(severity, 3),
                        "system": SYSTEM_PROMPT,
                        "title": "발전소 계통 이상 근본 원인 및 처분 판정" if d_pfx == "P" else f"{d_info['name']} 계통 이상 근본 원인 판정",
                        "facts": facts,
                        "oracle_facts": oracle_facts,
                        "symptom_phrase": arch["oracle_symptom"],
                        "eg2_prefix": prefix_text,
                        "options": arch["options"],
                        "correct_idx": arch["correct_idx"],
                        "label_anomaly": arch["label_anomaly"],
                        "image_id": sid,
                        "image_path": str(img_path),
                        "wav_path": str(wav_path),
                        "aud16_path": str(aud16_path),
                        "ref_wav_path": ref_wav_path_str,
                        "sample_rate": SAMPLE_RATE_FULL,
                        "band_range": arch["band_range"],
                        "prev_id": prev_row_id if arch["id"] in ("p2cf_pinhole_leak", "p4cf_bearing_spall", "p7_fan_stall") else None,
                        "check_reversed": True,
                    }
                    rows.append(row)
                    prev_row_id = sid
                    idx += 1

    # Add extra Round 2 hard boundary pairs (severe benign resonance decoy vs subtle 0.25x incipient fault)
    if is_r2:
        for b_i in range(112):
            split = "train" if b_i < 56 else ("val" if b_i < 84 else "test")
            is_decoy = (b_i % 2 == 0)
            arch = ARCHETYPES[8] if is_decoy else ARCHETYPES[7]  # p4cf_benign_hum vs p4cf_bearing_spall
            d_pfx = list(domains.keys())[b_i % len(domains)]
            d_info = domains[d_pfx]
            sid = f"round2_boundary_{b_i:03d}_{split}"
            snr = float(rng.uniform(0.0, 8.0))
            severity = 1.6 if is_decoy else 0.26  # loud benign decoy vs faint incipient bearing impact
            cur_wav = synth_waveform("benign_resonance" if is_decoy else "bearing_spall", rng, severity=severity, snr_db=snr, freq_drift=float(rng.uniform(0.86, 1.14)), echo=True)
            cur_aud = downsample_16k(cur_wav)
            wav_p = media_dir / f"{sid}_cur.f32"
            aud_p = media_dir / f"{sid}_aud16.f32"
            wav_p.write_bytes(cur_wav.astype("<f4").tobytes())
            aud_p.write_bytes(cur_aud.astype("<f4").tobytes())
            img = render_image("scalogram", cur_wav, rng, stress=True)
            img_p = media_dir / f"{sid}.png"
            img.save(img_p)
            facts, prefix_text, sensor_tag = pick_equipment_facts(d_pfx, d_info, arch, langs_r2[b_i % len(langs_r2)], rng)
            assert_zero_hint_leak(facts)
            rows.append({
                "id": sid,
                "round": "round2",
                "split": split,
                "domain": d_pfx,
                "family": "BOUNDARY-" + arch["family"],
                "archetype": arch["id"],
                "axis": arch["axis"],
                "sensor_tag": sensor_tag,
                "lang": langs_r2[b_i % len(langs_r2)],
                "stress": True,
                "snr_db": round(snr, 2),
                "severity": round(severity, 3),
                "system": SYSTEM_PROMPT,
                "title": f"{d_info['name']} 경계면 반사실 진단",
                "facts": facts,
                "oracle_facts": facts + [["음향·비전 관측", arch["oracle_symptom"]]],
                "symptom_phrase": arch["oracle_symptom"],
                "eg2_prefix": prefix_text,
                "options": arch["options"],
                "correct_idx": arch["correct_idx"],
                "label_anomaly": arch["label_anomaly"],
                "image_id": sid,
                "image_path": str(img_p),
                "wav_path": str(wav_p),
                "aud16_path": str(aud_p),
                "ref_wav_path": None,
                "sample_rate": SAMPLE_RATE_FULL,
                "band_range": arch["band_range"],
                "prev_id": None,
                "check_reversed": True,
            })

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{round_name}] wrote {len(rows)} samples to {manifest_path}")
    return manifest_path


def audit_manifests(manifests: list[Path]) -> None:
    all_rows = []
    for mp in manifests:
        for line in mp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))
    by_split = Counter(r["split"] for r in all_rows)
    by_dom_split = defaultdict(Counter)
    by_arch_split = defaultdict(Counter)
    seen_ids = set()
    wav_hashes_by_split: dict[str, set[str]] = defaultdict(set)

    for r in all_rows:
        assert r["id"] not in seen_ids, f"Duplicate id: {r['id']}"
        seen_ids.add(r["id"])
        assert_zero_hint_leak(r["facts"])
        wp = Path(r["wav_path"])
        raw = wp.read_bytes()
        assert len(raw) == N_SAMPLES_FULL * 4, f"Bad wav size {len(raw)}"
        arr = np.frombuffer(raw, dtype="<f4")
        assert np.isfinite(arr).all(), f"Non-finite audio in {r['id']}"
        h = hashlib.sha256(raw).hexdigest()
        wav_hashes_by_split[r["split"]].add(h)
        assert Path(r["image_path"]).stat().st_size > 100
        by_dom_split[r["domain"]][r["split"]] += 1
        by_arch_split[r["archetype"]][r["split"]] += 1

    # Strict zero waveform overlap across train/val/test
    assert wav_hashes_by_split["train"].isdisjoint(wav_hashes_by_split["test"]), "LEAK: train/test share audio"
    assert wav_hashes_by_split["train"].isdisjoint(wav_hashes_by_split["val"]), "LEAK: train/val share audio"
    assert wav_hashes_by_split["val"].isdisjoint(wav_hashes_by_split["test"]), "LEAK: val/test share audio"

    for d in DOMAIN_FILES:
        assert by_dom_split[d]["train"] > 0 and by_dom_split[d]["test"] > 0, f"Domain {d} missing split"
    for a in ARCHETYPES:
        assert by_arch_split[a["id"]]["train"] > 0 and by_arch_split[a["id"]]["test"] > 0, f"Archetype {a['id']} missing split"

    print("\n=== COVERAGE AUDIT PASSED (ZERO LEAKAGE / ZERO HINT LEAK) ===")
    print("Split totals:", dict(by_split))
    print("Domains (train/val/test):", {d: dict(by_dom_split[d]) for d in sorted(by_dom_split)})
    print("Archetypes (test counts):", {a: by_arch_split[a]["test"] for a in sorted(by_arch_split)})


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare-round1", "prepare-round2"):
        s = sub.add_parser(name)
        s.add_argument("--fixtures-dir", default=r"c:\Users\lp\Documents\GitHub\blueprint-sandbox\core\fixtures")
        s.add_argument("--out-dir", required=True)
        s.add_argument("--seed", type=int, default=1001 if name == "prepare-round1" else 20001)
    sa = sub.add_parser("audit")
    sa.add_argument("manifests", nargs="+")

    args = p.parse_args()
    if args.cmd == "prepare-round1":
        mp = build_round("round1", Path(args.fixtures_dir), Path(args.out_dir), args.seed)
        audit_manifests([mp])
    elif args.cmd == "prepare-round2":
        mp = build_round("round2", Path(args.fixtures_dir), Path(args.out_dir), args.seed)
        audit_manifests([mp])
    elif args.cmd == "audit":
        audit_manifests([Path(m) for m in args.manifests])


if __name__ == "__main__":
    main()
