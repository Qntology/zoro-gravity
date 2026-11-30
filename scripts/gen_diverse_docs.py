"""다양한 도면 · 산업 · 업무 문서 및 증강 심볼 합성 생성기 (학습/평가 엄격 분리).

분류:
  1. Drawings (도면 문서):
     - sld_drawing     전기 단선결선도 / 분전반 결선도 (title, table, value, sign, guide)
     - mech_assembly   기계 조립도 / 부품표 BOM (title, table, value, sign, guide)
     - floor_piping    공정/설비 평면배관도 (title, table, value, sign, guide)
  2. Industrial Docs (산업 문서):
     - spec_sheet      설비 사양서 / 데이터시트 (title, table, label, value, guide)
     - inspect_check   현장 설비 정기점검표 / LOTO 안전작업허가서 (title, table, label, value, sign, guide)
     - test_report     계측·품질 시험성적서 (title, table, label, value, sign, guide)
  3. Business Docs (업무 문서):
     - tax_invoice     세금계산서 / 견적서 (title, table, label, value, sign, guide)
     - purchase_order  구매 발주서 PO (title, table, label, value, sign, guide)
     - biz_contract    품의서 / 업무 계약서 (title, label, value, sign, guide)

주의: `--split train` 과 `--split eval` 은 템플릿 배치, 문구/회사명/품목 어휘, 시드(train=20260101, eval=9090909)가 완전히 다릅니다.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = r"C:\Windows\Fonts"
GOTHIC = os.path.join(FONT_DIR, "malgun.ttf")
BOLD = os.path.join(FONT_DIR, "malgunbd.ttf")
SERIF = os.path.join(FONT_DIR, "batang.ttc")
GULIM = os.path.join(FONT_DIR, "gulim.ttc")

INK = (20, 22, 26)
LINE = (45, 50, 58)
GRID_LT = (195, 200, 208)
BLUE = (24, 48, 136)
RED = (196, 28, 32)
TEAL = (20, 95, 110)

# Strictly split vocabularies so eval templates/phrases never match train memorization
TRAIN_VOCAB = {
    "companies": ["(주)대한중공업", "한빛엔지니어링", "태양기계(주)", "서해플랜트", "신성전력기술", "삼일정밀공업"],
    "sites": ["울산 제2공장", "당진 화력 1호기", "여수 NCC 동", "평택 반도체 유틸리티", "창원 터빈조립동"],
    "engineers": ["김철수", "이영희", "박민준", "정서연", "강도윤", "윤지아"],
    "items": ["원심펌프 ASSY", "고압차단기 VCB", "판형 열교환기", "전동 제어밸브", "압력전송기 PT", "스테인리스 배관"],
    "notes": [
        "1. 모든 용접부는 KS B 0845 비파괴 방사선 투과검사를 실시할 것.",
        "2. 운전 전 LOTO 잠금장치 및 접지 상태(접지저항 10옴 이하) 확인 필수.",
        "3. 도면 치수 단위는 특별 명기가 없는 한 mm 기준으로 제작하며 공차는 IT7급.",
        "4. 납품 지연 시 지체상금은 계약금액의 1000분의 1.5를 일할 적용한다.",
    ],
}

EVAL_VOCAB = {
    "companies": ["(주)동방테크", "케이원파워", "유진메카닉스", "남부산업개발", "그린그리드코리아", "미래소재(주)"],
    "sites": ["광양 제강 3라인", "보령 복합 4호기", "서산 석유화학단지", "구미 제4공단 B동", "인천 LNG 인수기지"],
    "engineers": ["홍성민", "송유진", "안현우", "오수빈", "임재현", "권나연"],
    "items": ["터보 송풍기 FAN", "유입 변압기 TR", "역지 밸브 CHK", "초고압 개폐기 GIS", "온도지시계 TI", "인코넬 플랜지"],
    "notes": [
        "A. 작업 개시 전 산소농도 19.5~23.5% 및 유해가스 잔류 여부를 측정 기록한다.",
        "B. 모든 고압반 단로기 및 피뢰기는 현장 시운전 체크리스트 서명 후 가압할 것.",
        "C. 견적 유효기간은 발행일로부터 30일이며 검수 완료 후 익월 말 현금 결제.",
        "D. 본 성적서의 시험 결과는 의뢰 시료에 한하며 부분 발췌 복제를 금한다.",
    ],
}

# Strictly disjoint pure-English vocabularies (zero Hangul characters)
EN_TRAIN_VOCAB = {
    "companies": ["Apex Heavy Industries", "Vertex Power Systems", "Meridian Flow Corp.", "Northstar Engineering", "Titan Controls LLC"],
    "sites": ["Houston Thermal Unit 2", "Rotterdam Terminal B", "Antwerp Utility Block", "Midwest Substation #4", "Baytown Reactor Hall"],
    "engineers": ["J. Miller", "R. Carter", "S. Patel", "L. Chen", "D. Brooks"],
    "items": ["Centrifugal Pump Assy", "Vacuum Circuit Breaker", "Shell & Tube Exchanger", "Globe Control Valve", "Pressure Transmitter"],
    "notes": [
        "1. All butt welds shall undergo 100% radiographic NDE inspection per ASME Sec VIII.",
        "2. Verify LOTO isolation tags and grounding continuity (< 10 ohm) prior to energization.",
        "3. Unless otherwise specified, all dimensions are in millimeters with IT7 tolerance.",
        "4. Liquidated damages for delayed delivery shall accrue at 0.15% per calendar day.",
    ],
}

EN_EVAL_VOCAB = {
    "companies": ["Solstice Turbines Inc.", "Cascadia Grid Solutions", "Vanguard Petrochem", "Cobalt Process Ltd.", "Harbor Mechanical Co."],
    "sites": ["Louisiana LNG Train 3", "Hamburg Dockyard West", "Alberta Upgrading Unit 7", "Oregon Switchyard C", "Dunkirk Compressor Bldg"],
    "engineers": ["E. Thompson", "M. Alvarez", "K. O'Connor", "T. Nguyen", "B. Foster"],
    "items": ["Induced Draft Fan", "Oil-Immersed Transformer", "Swing Check Valve", "SF6 Gas Switchgear", "Thermowell Assembly"],
    "notes": [
        "A. Measure ambient O2 concentration (19.5-23.5%) and LEL gas levels before entry.",
        "B. Energization is strictly prohibited until pre-commissioning checklists are countersigned.",
        "C. This quotation remains valid for 30 days from issuance; net 30 settlement terms.",
        "D. Certified test results apply solely to the submitted sample serial lot above.",
    ],
}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, name: str, rng: random.Random) -> list[float]:
    f = load_font(SERIF, 18)
    r = rng.randint(24, 30)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED, width=3)
    draw.ellipse([cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4], outline=RED, width=1)
    short = name[:3]
    draw.text((cx - 18, cy - 11), short, fill=RED, font=f)
    return [float(cx - r), float(cy - r), float(cx + r), float(cy + r)]


def draw_signature(draw: ImageDraw.ImageDraw, x0: int, y0: int, name: str, rng: random.Random) -> list[float]:
    f = load_font(GOTHIC, 22)
    ox = x0
    for ch in name:
        dy = rng.randint(-3, 3)
        draw.text((ox, y0 + dy), ch, fill=BLUE, font=f)
        ox += 22
    pts = [(x0 - 4, y0 + 28), (x0 + 35, y0 + 23 + rng.randint(-3, 3)), (x0 + 78, y0 + 27)]
    draw.line(pts, fill=BLUE, width=2)
    return [float(x0 - 6), float(y0 - 4), float(max(ox, x0 + 82)), float(y0 + 34)]


def apply_scan_fx(img: Image.Image, gt: list[dict], rng: random.Random, rotate_max: float = 1.4):
    w, h = img.size
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85)))
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * rng.uniform(0.92, 1.04) + rng.uniform(-8.0, 6.0)
    if rng.random() < 0.7:
        arr = arr + np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, rng.uniform(2.5, 7.5), arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    deg = rng.uniform(-rotate_max, rotate_max)
    if abs(deg) > 0.2:
        img = img.rotate(deg, resample=Image.BICUBIC, fillcolor=(248, 248, 246))
        rad = math.radians(-deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        cx, cy = w / 2.0, h / 2.0
        for g in gt:
            bx = g["box"]
            xs, ys = [], []
            for x in (bx[0], bx[2]):
                for y in (bx[1], bx[3]):
                    dx, dy = x - cx, y - cy
                    xs.append(cx + dx * cos_a - dy * sin_a)
                    ys.append(cy + dx * sin_a + dy * cos_a)
            g["box"] = [max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))]
    return img


def render_drawing_sld(rng: random.Random, vocab: dict, eval_mode: bool):
    w, h = 1754, 1240  # Landscape engineering drawing
    img = Image.new("RGB", (w, h), (252, 252, 250))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 28)
    flabel = load_font(BOLD, 17)
    fval = load_font(GOTHIC, 16)
    fsmall = load_font(GULIM, 13)

    # Outer border
    d.rectangle([30, 30, w - 30, h - 30], outline=LINE, width=3)
    d.rectangle([42, 42, w - 42, h - 42], outline=LINE, width=1)

    # Schematic busbars & feeders (drawing graphics + tag values)
    y_bus = 180 if not eval_mode else 230
    d.line([(120, y_bus), (w - 480, y_bus)], fill=INK, width=5)
    d.text((130, y_bus - 30), "22.9kV MAIN BUSBAR (A-PHASE)", fill=INK, font=flabel)
    gt.append({"kind": "value", "box": [125.0, float(y_bus - 32), 410.0, float(y_bus - 8)], "text": "22.9kV MAIN BUSBAR"})

    for i in range(4):
        fx = 200 + i * 260 + rng.randint(-15, 15)
        d.line([(fx, y_bus), (fx, y_bus + 110)], fill=INK, width=2)
        # Breaker square symbol
        d.rectangle([fx - 18, y_bus + 110, fx + 18, y_bus + 146], outline=INK, width=2)
        d.line([(fx - 18, y_bus + 110), (fx + 18, y_bus + 146)], fill=INK, width=2)
        d.line([(fx, y_bus + 146), (fx, y_bus + 230)], fill=INK, width=2)
        # Transformer circles
        d.ellipse([fx - 22, y_bus + 230, fx + 22, y_bus + 274], outline=INK, width=2)
        d.ellipse([fx - 22, y_bus + 258, fx + 22, y_bus + 302], outline=INK, width=2)
        d.line([(fx, y_bus + 302), (fx, y_bus + 390)], fill=INK, width=2)

        tag = f"CB-{rng.randint(10, 99)}A / TR-{i+1}0{rng.randint(1,9)}"
        d.text((fx + 28, y_bus + 120), tag, fill=BLUE, font=fval)
        gt.append({"kind": "value", "box": [float(fx + 26), float(y_bus + 116), float(fx + 215), float(y_bus + 144)], "text": tag})

        # Optional redline callout on some drawings
        if rng.random() < 0.45:
            d.rectangle([fx - 40, y_bus + 95, fx + 210, y_bus + 320], outline=RED, width=2)

    # BOM / Feeder Schedule Table (left bottom)
    tx0, ty0 = 70, 680 if not eval_mode else 640
    cols = [90, 220, 150, 140, 160]
    rh = 36
    headers = ["NO", "설비 품명 (ITEM)", "용량 RATING", "TAG NO", "비고 REMARK"]
    cur_x = tx0
    for cw, hd in zip(cols, headers):
        d.rectangle([cur_x, ty0, cur_x + cw, ty0 + rh], outline=LINE, fill=(235, 238, 242))
        d.text((cur_x + 8, ty0 + 8), hd, fill=INK, font=flabel)
        cur_x += cw
    for r_idx in range(6):
        ry = ty0 + (r_idx + 1) * rh
        cur_x = tx0
        item_name = rng.choice(vocab["items"])
        vals = [f"{r_idx + 1:02d}", item_name, f"{rng.choice([500, 750, 1250, 2000])} kVA", f"10BBA{r_idx+1}0GS", rng.choice(["운전중", "예비", "신설"])]
        for cw, val in zip(cols, vals):
            d.rectangle([cur_x, ry, cur_x + cw, ry + rh], outline=LINE)
            d.text((cur_x + 8, ry + 8), val, fill=INK, font=fval)
            cur_x += cw
    gt.append({"kind": "table", "box": [float(tx0), float(ty0), float(tx0 + sum(cols)), float(ty0 + 7 * rh)], "text": "설비 부하 일람표"})

    # General Notes (guide fine print)
    nx0, ny0 = 70, 975 if not eval_mode else 930
    d.text((nx0, ny0), "일반 주의사항 (GENERAL NOTES)", fill=INK, font=flabel)
    ny = ny0 + 26
    for ln in vocab["notes"]:
        d.text((nx0, ny), ln, fill=INK, font=fsmall)
        ny += 22
    gt.append({"kind": "guide", "box": [float(nx0), float(ny0), float(nx0 + 680), float(ny + 6)], "text": "GENERAL NOTES"})

    # Engineering Title Block (bottom-right standard CAD block)
    bx0, by0, bx1, by1 = w - 650, h - 290, w - 50, h - 50
    d.rectangle([bx0, by0, bx1, by1], outline=INK, width=2)
    d.line([(bx0, by0 + 85), (bx1, by0 + 85)], fill=INK, width=2)
    d.line([(bx0, by0 + 165), (bx1, by0 + 165)], fill=INK, width=1)
    title_str = rng.choice(["고압 수배전 단선결선도", "MCC 동력 분전반 결선도", "발전기 계통 보호결선도"]) if not eval_mode else rng.choice(["주변압기 보호계전 단선도", "소내 전력계통 단선결선도"])
    d.text((bx0 + 20, by0 + 22), title_str, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [float(bx0 + 10), float(by0 + 10), float(bx1 - 10), float(by0 + 80)], "text": title_str})

    site = rng.choice(vocab["sites"])
    comp = rng.choice(vocab["companies"])
    dwg_no = f"DWG-EL-{rng.randint(100,999)}-REV{rng.randint(0,5)}"
    d.text((bx0 + 20, by0 + 100), f"발주처: {comp}  현장: {site}", fill=INK, font=fval)
    d.text((bx0 + 20, by0 + 130), f"도면번호: {dwg_no}", fill=BLUE, font=flabel)
    gt.append({"kind": "value", "box": [float(bx0 + 15), float(by0 + 95), float(bx1 - 15), float(by0 + 158)], "text": dwg_no})

    eng = rng.choice(vocab["engineers"])
    d.text((bx0 + 20, by0 + 185), f"설계/승인: {eng}", fill=INK, font=flabel)
    sb1 = draw_signature(d, bx0 + 180, by0 + 178, eng, rng)
    sb2 = draw_stamp(d, bx1 - 75, by0 + 200, eng, rng)
    gt.append({"kind": "sign", "box": [min(sb1[0], sb2[0]), min(sb1[1], sb2[1]), max(sb1[2], sb2[2]), max(sb1[3], sb2[3])], "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": "drawing_sld", "width": w, "height": h, "gt": gt}


def render_drawing_mech(rng: random.Random, vocab: dict, eval_mode: bool):
    w, h = 1754, 1240
    img = Image.new("RGB", (w, h), (251, 251, 253))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 28)
    flabel = load_font(BOLD, 17)
    fval = load_font(GOTHIC, 16)
    fsmall = load_font(GULIM, 13)

    d.rectangle([30, 30, w - 30, h - 30], outline=INK, width=3)
    # Center-top mechanical assembly cross-section / piping layout
    cx, cy = (540, 420) if not eval_mode else (620, 400)
    d.rectangle([cx - 240, cy - 120, cx + 240, cy + 120], outline=INK, width=3)
    d.ellipse([cx - 100, cy - 100, cx + 100, cy + 100], outline=INK, width=2)
    d.line([(cx - 320, cy), (cx + 320, cy)], fill=TEAL, width=2)
    d.line([(cx, cy - 190), (cx, cy + 190)], fill=TEAL, width=2)
    # Dimension callout
    dim_txt = f"Ø{rng.randint(120, 480)} ±0.05  (L={rng.randint(800, 2400)})"
    d.line([(cx - 240, cy - 150), (cx + 240, cy - 150)], fill=BLUE, width=2)
    d.text((cx - 110, cy - 180), dim_txt, fill=BLUE, font=flabel)
    gt.append({"kind": "value", "box": [float(cx - 115), float(cy - 184), float(cx + 150), float(cy - 154)], "text": dim_txt})

    # Valve & pump schematic callouts
    for k in range(3):
        px = 180 + k * 280
        py = 650
        d.line([(px - 90, py), (px + 90, py)], fill=INK, width=3)
        d.polygon([(px - 22, py - 18), (px, py), (px - 22, py + 18)], outline=INK)
        d.polygon([(px + 22, py - 18), (px, py), (px + 22, py + 18)], outline=INK)
        tag = f"PV-{101+k*10} / DN{rng.choice([80,100,150,250])}"
        d.text((px - 50, py + 26), tag, fill=BLUE, font=fval)
        gt.append({"kind": "value", "box": [float(px - 55), float(py + 22), float(px + 110), float(py + 50)], "text": tag})

    # Right-side Parts List (BOM table)
    bx0, by0 = w - 640, 60
    cols = [60, 230, 130, 80, 90]
    rh = 36
    for idx, (cw, htxt) in enumerate(zip(cols, ["항번", "부품명 PART NAME", "재질 MATL", "수량", "중량(kg)"])):
        rx = bx0 + sum(cols[:idx])
        d.rectangle([rx, by0, rx + cw, by0 + rh], outline=LINE, fill=(236, 240, 244))
        d.text((rx + 6, by0 + 8), htxt, fill=INK, font=flabel)
    for r in range(8):
        ry = by0 + (r + 1) * rh
        row_vals = [str(r + 1), rng.choice(vocab["items"]), rng.choice(["STS316L", "A106-B", "SCM440", "SS400"]), str(rng.randint(1, 16)), f"{rng.uniform(4.5, 185.0):.1f}"]
        for idx, (cw, v) in enumerate(zip(cols, row_vals)):
            rx = bx0 + sum(cols[:idx])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 6, ry + 8), v, fill=INK, font=fval)
    gt.append({"kind": "table", "box": [float(bx0), float(by0), float(bx0 + sum(cols)), float(by0 + 9 * rh)], "text": "부품 명세표 BOM"})

    # Notes bottom-left
    d.text((70, 960), "제작 및 검사 시방 (SPECIFICATION)", fill=INK, font=flabel)
    ny = 990
    for ln in vocab["notes"]:
        d.text((70, ny), ln, fill=INK, font=fsmall)
        ny += 22
    gt.append({"kind": "guide", "box": [70.0, 955.0, 820.0, float(ny + 8)], "text": "제작 및 검사 시방"})

    # Title block bottom-right
    tx0, ty0, tx1, ty1 = w - 650, h - 290, w - 50, h - 50
    d.rectangle([tx0, ty0, tx1, ty1], outline=INK, width=2)
    tstr = rng.choice(["고압 급수펌프 조립도", "주증기 배관 아이소메트릭 도면"]) if not eval_mode else rng.choice(["터빈 감속기 하우징 조립도", "냉각수 열교환기 배관도"])
    d.text((tx0 + 20, ty0 + 20), tstr, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [float(tx0 + 10), float(ty0 + 10), float(tx1 - 10), float(ty0 + 75)], "text": tstr})
    dwg_id = f"MECH-{rng.randint(1000,9999)}"
    d.text((tx0 + 20, ty0 + 95), f"업체: {rng.choice(vocab['companies'])}  도번: {dwg_id}", fill=BLUE, font=flabel)
    gt.append({"kind": "value", "box": [float(tx0 + 15), float(ty0 + 90), float(tx1 - 15), float(ty0 + 130)], "text": dwg_id})
    eng = rng.choice(vocab["engineers"])
    d.text((tx0 + 20, ty0 + 165), f"검토/승인: {eng}", fill=INK, font=flabel)
    sb = draw_stamp(d, tx1 - 80, ty0 + 190, eng, rng)
    gt.append({"kind": "sign", "box": sb, "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": "drawing_mech", "width": w, "height": h, "gt": gt}


def render_industrial_doc(rng: random.Random, vocab: dict, eval_mode: bool, subtype: int):
    w, h = 1240, 1754  # A4 Portrait industrial doc
    img = Image.new("RGB", (w, h), (253, 253, 253))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 34)
    flabel = load_font(BOLD, 18)
    fval = load_font(GOTHIC, 18)
    fsmall = load_font(GULIM, 15)

    titles = (
        ["설비 기술 사양서 (DATASHEET)", "현장 정기점검 및 LOTO 허가서", "품질 · 계측 시험 성적서"]
        if not eval_mode
        else ["주요 설비 운전 규격서", "안전작업허가 및 격리 점검표", "성능 시험 검사 성적서"]
    )
    tstr = titles[subtype % 3]
    d.rectangle([80, 75, w - 80, 150], outline=INK, fill=(240, 243, 248), width=2)
    d.text((120, 93), tstr, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [80.0, 75.0, float(w - 80), 150.0], "text": tstr})

    # Key-value metadata grid
    meta_rows = [
        ("설비명 / 품목", rng.choice(vocab["items"]), "설비번호 TAG", f"10LAB{rng.randint(10,49)}AP00{rng.randint(1,5)}"),
        ("발주 / 제작사", rng.choice(vocab["companies"]), "설치 현장", rng.choice(vocab["sites"])),
        ("점검 / 시험일", f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", "담당 엔지니어", rng.choice(vocab["engineers"])),
    ]
    my = 185
    for k1, v1, k2, v2 in meta_rows:
        d.rectangle([80, my, 270, my + 48], outline=LINE, fill=(242, 244, 247))
        d.rectangle([270, my, 620, my + 48], outline=LINE)
        d.rectangle([620, my, 810, my + 48], outline=LINE, fill=(242, 244, 247))
        d.rectangle([810, my, w - 80, my + 48], outline=LINE)
        d.text((92, my + 13), k1, fill=INK, font=flabel)
        d.text((285, my + 13), v1, fill=BLUE, font=fval)
        d.text((632, my + 13), k2, fill=INK, font=flabel)
        d.text((825, my + 13), v2, fill=BLUE, font=fval)
        gt.append({"kind": "label", "box": [80.0, float(my), 270.0, float(my + 48)], "text": k1})
        gt.append({"kind": "value", "box": [270.0, float(my), 620.0, float(my + 48)], "text": v1})
        gt.append({"kind": "label", "box": [620.0, float(my), 810.0, float(my + 48)], "text": k2})
        gt.append({"kind": "value", "box": [810.0, float(my), float(w - 80), float(my + 48)], "text": v2})
        my += 48

    # Main technical specification / inspection table
    ty = 380
    cols = [80, 310, 220, 210, 260]
    rh = 46
    headers = ["항번", "점검 및 규격 항목", "설계 기준값", "실측 / 확인값", "판정 / 비고"]
    for idx, (cw, hd) in enumerate(zip(cols, headers)):
        rx = 80 + sum(cols[:idx])
        d.rectangle([rx, ty, rx + cw, ty + rh], outline=LINE, fill=(230, 236, 245))
        d.text((rx + 10, ty + 12), hd, fill=INK, font=flabel)

    n_rows = 10
    params = [
        ("토출 압력 Pressure", f"{rng.uniform(12.0, 28.0):.1f} MPa"),
        ("유량 Flow Rate", f"{rng.randint(450, 1800)} m3/h"),
        ("운전 온도 Temp", f"{rng.randint(120, 540)} ℃"),
        ("절연 저항 Insulation", f"{rng.randint(250, 1000)} MΩ"),
        ("진동 진폭 Vibration", f"{rng.uniform(0.4, 2.8):.2f} mm/s"),
        ("모터 전류 Current", f"{rng.randint(42, 320)} A"),
        ("누설량 Leakage", "0.0 LPM (무누설)"),
        ("제어 밸브 개도 Open", f"{rng.randint(45, 92)} %"),
        ("차압 ΔP Drop", f"{rng.uniform(15.0, 85.0):.1f} kPa"),
        ("소음 수준 Noise", f"{rng.randint(68, 84)} dBA"),
    ]
    for r in range(n_rows):
        ry = ty + (r + 1) * rh
        pname, spec = params[r]
        meas = spec if r % 3 != 0 else f"{spec} (실측확인)"
        res = rng.choice(["적합 PASS", "정상 OK"])
        for idx, (cw, val) in enumerate(zip(cols, [f"{r+1:02d}", pname, spec, meas, res])):
            rx = 80 + sum(cols[:idx])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 10, ry + 12), val, fill=BLUE if idx in (3, 4) else INK, font=fval)
    gt.append({"kind": "table", "box": [80.0, float(ty), float(80 + sum(cols)), float(ty + (n_rows + 1) * rh)], "text": tstr})

    # Safety & Compliance Fine Print (guide)
    gy = ty + (n_rows + 1) * rh + 45
    d.text((80, gy), "안전 및 시험 유의사항 (고정 안내문)", fill=INK, font=flabel)
    cy = gy + 32
    for ln in vocab["notes"]:
        d.text((80, cy), ln, fill=INK, font=fsmall)
        cy += 26
    gt.append({"kind": "guide", "box": [80.0, float(gy), float(w - 80), float(cy + 10)], "text": "안전 및 시험 유의사항"})

    # Signature & Stamp box bottom-right
    sx, sy = w - 470, h - 220
    d.rectangle([sx, sy, w - 80, h - 90], outline=LINE, width=2)
    eng = rng.choice(vocab["engineers"])
    d.text((sx + 18, sy + 18), f"검사책임자: {eng}", fill=INK, font=flabel)
    sb1 = draw_signature(d, sx + 40, sy + 62, eng, rng)
    sb2 = draw_stamp(d, w - 135, sy + 68, eng, rng)
    gt.append({"kind": "sign", "box": [float(sx), float(sy), float(w - 80), float(h - 90)], "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"ind_{subtype}", "width": w, "height": h, "gt": gt}


def render_business_doc(rng: random.Random, vocab: dict, eval_mode: bool, subtype: int):
    w, h = 1240, 1754  # A4 Portrait business doc
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 38)
    flabel = load_font(BOLD, 18)
    fval = load_font(GOTHIC, 18)
    fsmall = load_font(GULIM, 15)

    titles = (
        ["물품 공급 견적서 (QUOTATION)", "자재 구매 발주서 (PURCHASE ORDER)", "기계장치 유지보수 품의서"]
        if not eval_mode
        else ["전자 세금계산서 (거래명세표)", "긴급 자재 발주 의뢰서 (PO)", "설비 납품 도급 계약서"]
    )
    tstr = titles[subtype % 3]
    d.text((100, 90), tstr, fill=INK, font=ftitle)
    d.line([(90, 152), (w - 90, 152)], fill=INK, width=3)
    gt.append({"kind": "title", "box": [85.0, 80.0, float(w - 380), 154.0], "text": tstr})

    # Approval grid (top-right 결재란)
    ax0, ay0 = w - 370, 65
    for idx, role in enumerate(["담당", "팀장", "임원"]):
        rx = ax0 + idx * 95
        d.rectangle([rx, ay0, rx + 95, ay0 + 30], outline=LINE, fill=(238, 240, 244))
        d.rectangle([rx, ay0 + 30, rx + 95, ay0 + 100], outline=LINE)
        d.text((rx + 28, ay0 + 5), role, fill=INK, font=flabel)
    eng = rng.choice(vocab["engineers"])
    draw_stamp(d, ax0 + 48, ay0 + 65, eng, rng)
    draw_signature(d, ax0 + 110, ay0 + 48, rng.choice(vocab["engineers"]), rng)
    gt.append({"kind": "sign", "box": [float(ax0), float(ay0), float(ax0 + 285), float(ay0 + 102)], "text": f"결재 {eng}"})

    # Buyer / Supplier / Amount info
    comp = rng.choice(vocab["companies"])
    doc_no = f"PO-2026-{rng.randint(10000, 99999)}"
    total_amt = rng.randint(12, 240) * 1_000_000
    fields = [
        ("수신 / 거래처", comp),
        ("문서 / 발주번호", doc_no),
        ("합계 금액 (VAT별도)", f"₩ {total_amt:,} 원정"),
        ("납품 장소 / 기한", f"{rng.choice(vocab['sites'])} (2026-{rng.randint(1,12):02d}-25)"),
    ]
    fy = 200
    for k, v in fields:
        d.rectangle([90, fy, 330, fy + 46], outline=LINE, fill=(244, 246, 250))
        d.rectangle([330, fy, w - 90, fy + 46], outline=LINE)
        d.text((106, fy + 11), k, fill=INK, font=flabel)
        d.text((348, fy + 11), v, fill=BLUE, font=fval)
        gt.append({"kind": "label", "box": [90.0, float(fy), 330.0, float(fy + 46)], "text": k})
        gt.append({"kind": "value", "box": [330.0, float(fy), float(w - 90), float(fy + 46)], "text": v})
        fy += 46

    if subtype % 3 < 2:
        # Line-item pricing table
        ty = 430
        cols = [70, 360, 130, 90, 190, 220]
        rh = 46
        for idx, (cw, htxt) in enumerate(zip(cols, ["NO", "품명 및 규격", "단위", "수량", "단가 (원)", "공급가액 (원)"])):
            rx = 90 + sum(cols[:idx])
            d.rectangle([rx, ty, rx + cw, ty + rh], outline=LINE, fill=(233, 237, 244))
            d.text((rx + 10, ty + 12), htxt, fill=INK, font=flabel)
        for r in range(8):
            ry = ty + (r + 1) * rh
            qty = rng.randint(1, 12)
            unit = rng.randint(5, 80) * 100_000
            vals = [f"{r+1}", rng.choice(vocab["items"]), "EA", str(qty), f"{unit:,}", f"{qty*unit:,}"]
            for idx, (cw, val) in enumerate(zip(cols, vals)):
                rx = 90 + sum(cols[:idx])
                d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
                d.text((rx + 10, ry + 12), val, fill=BLUE if idx >= 3 else INK, font=fval)
        gt.append({"kind": "table", "box": [90.0, float(ty), float(90 + sum(cols)), float(ty + 9 * rh)], "text": "거래 품목 명세표"})
        gy = ty + 9 * rh + 55
    else:
        # Free narrative prose + clauses (tests dense paragraph guide vs input blocks)
        by = 440
        d.rectangle([90, by, w - 90, by + 230], outline=LINE)
        d.text((110, by + 16), "[기안 / 계약 주요 내용]", fill=INK, font=flabel)
        body = f"{comp} 와 {rng.choice(vocab['sites'])} 에 필요한 {rng.choice(vocab['items'])} 일체를 공급·설치하기로 합의하고, 계약보증금 10%를 납부한다."
        d.text((110, by + 62), body, fill=BLUE, font=fval)
        gt.append({"kind": "value", "box": [90.0, float(by), float(w - 90), float(by + 230)], "text": body[:80]})
        gy = by + 270

    # Standard business terms & boilerplate (guide)
    d.text((90, gy), "일반 계약 조항 및 거래 안내 (고정 안내문)", fill=INK, font=flabel)
    cy = gy + 32
    for ln in vocab["notes"]:
        d.text((90, cy), ln, fill=INK, font=fsmall)
        cy += 26
    gt.append({"kind": "guide", "box": [90.0, float(gy), float(w - 90), float(cy + 10)], "text": "일반 계약 조항"})

    # Bottom company seal (sign)
    sx, sy = 90, h - 220
    d.text((sx, sy + 20), f"공급자 / 계약당사자 대표: {eng}", fill=INK, font=flabel)
    sb = draw_stamp(d, sx + 380, sy + 32, eng, rng)
    gt.append({"kind": "sign", "box": [float(sx), float(sy), float(sb[2] + 10), float(sb[3] + 10)], "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"biz_{subtype}", "width": w, "height": h, "gt": gt}


def gen_augmented_symbols(bp_root: Path, out_dir: Path, rng: random.Random, mult: int = 1):
    """training-only blueprint out/symbols/train.json 에서만 증강 심볼 크롭을 만듭니다 (test/damaged 절대 미접근)."""
    sym_root = bp_root / "out" / "symbols"
    idx_path = sym_root / "train.json"
    if not idx_path.is_file():
        print("[symbols_aug] blueprint out/symbols/train.json 없음 — 건너뜀")
        return
    data = json.loads(idx_path.read_text(encoding="utf8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    aug_samples = []
    list_raw = []
    for i, s in enumerate(data["samples"]):
        src_img = Image.open(sym_root / s["path"]).convert("RGB")
        w, h = src_img.size
        for k in range(mult):
            im = src_img.copy()
            # Small 90/180/270 or slight continuous rotation + brightness/contrast/noise
            deg = rng.choice([0, 0, 90, -90, 180]) + rng.uniform(-7.0, 7.0)
            if abs(deg) > 0.5:
                im = im.rotate(deg, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
            if rng.random() < 0.35:
                im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.7)))
            arr = np.asarray(im, dtype=np.float32)
            arr = arr * rng.uniform(0.88, 1.06) + rng.uniform(-12.0, 8.0)
            arr = arr + np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, rng.uniform(1.5, 6.0), arr.shape).astype(np.float32)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr)
            # Slight center crop/zoom jitter
            if rng.random() < 0.5:
                pad = rng.randint(-4, 5)
                if pad > 0:
                    im = im.crop((pad, pad, w - pad, h - pad)).resize((w, h), Image.BICUBIC)
            name = f"symaug_{i:04d}_{k}.png"
            out_p = out_dir / name
            im.save(out_p)
            sid = f"symaug_{i:04d}_{k}"
            aug_samples.append({"id": sid, "class": s["class"], "path": str(out_p)})
            list_raw.append({"id": sid, "path": str(out_p)})
    (out_dir / "manifest.json").write_text(json.dumps({"classes": data["classes"], "samples": aug_samples}, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[symbols_aug] {len(aug_samples)} training-only augmented symbol crops -> {out_dir}")


def generate_split(out_dir: Path, split: str, per_cat: int):
    eval_mode = split == "eval"
    rng = random.Random(9090909 if eval_mode else 20260101)
    vocab = EVAL_VOCAB if eval_mode else TRAIN_VOCAB
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    list_raw = []
    categories = {}

    renderers = [
        ("drawings", lambda r: render_drawing_sld(r, vocab, eval_mode)),
        ("drawings", lambda r: render_drawing_mech(r, vocab, eval_mode)),
        ("industrial", lambda r: render_industrial_doc(r, vocab, eval_mode, r.randint(0, 2))),
        ("industrial", lambda r: render_industrial_doc(r, vocab, eval_mode, r.randint(0, 2))),
        ("business", lambda r: render_business_doc(r, vocab, eval_mode, r.randint(0, 2))),
        ("business", lambda r: render_business_doc(r, vocab, eval_mode, r.randint(0, 2))),
    ]
    idx = 0
    for cat, fn in renderers:
        for _ in range(per_cat):
            img, meta = fn(rng)
            meta["category"] = cat
            stem = f"div_{split}_{cat}_{idx:04d}"
            img_path = out_dir / f"{stem}.png"
            json_path = out_dir / f"{stem}.json"
            img.save(img_path)
            json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
            list_raw.append({"id": stem, "path": str(img_path)})
            manifest.append(
                {
                    "id": stem,
                    "clean_id": stem,
                    "group": f"{cat}_{meta['doc']}",
                    "category": cat,
                    "path": str(img_path),
                    "width": meta["width"],
                    "height": meta["height"],
                    "gt": meta["gt"],
                }
            )
            categories[cat] = categories.get(cat, 0) + 1
            idx += 1

    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[synth/{split}] {len(manifest)} pages -> {out_dir} | {categories}")


def render_en_drawing(rng: random.Random, vocab: dict, eval_mode: bool, kind_idx: int):
    w, h = 1754, 1240
    img = Image.new("RGB", (w, h), (252, 252, 252))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 28)
    flabel = load_font(BOLD, 17)
    fval = load_font(GOTHIC, 16)
    fsmall = load_font(GULIM, 13)

    d.rectangle([30, 30, w - 30, h - 30], outline=LINE, width=3)
    if kind_idx % 2 == 0:
        d.line([(120, 210), (w - 460, 210)], fill=INK, width=5)
        d.text((130, 178), "22.9kV SWITCHGEAR BUS", fill=INK, font=flabel)
        for i in range(4):
            fx = 210 + i * 250
            d.line([(fx, 210), (fx, 350)], fill=INK, width=2)
            d.rectangle([fx - 18, 350, fx + 18, 386], outline=INK, width=2)
            d.ellipse([fx - 22, 420, fx + 22, 464], outline=INK, width=2)
            tag = f"CB-{i+1}0{rng.randint(1,9)} / XFMR-{rng.randint(10,99)}"
            d.text((fx + 26, 355), tag, fill=BLUE, font=fval)
            gt.append({"kind": "value", "box": [float(fx + 24), 350.0, float(fx + 210), 382.0], "text": tag})
        tstr = "SINGLE LINE DIAGRAM (MAIN SWITCHGEAR)" if not eval_mode else "AUXILIARY POWER DISTRIBUTION SLD"
    else:
        d.rectangle([280, 220, 760, 480], outline=INK, width=3)
        d.ellipse([420, 250, 620, 450], outline=INK, width=2)
        dim = f"OD {rng.randint(150, 450)}mm +/- 0.05"
        d.text((410, 185), dim, fill=BLUE, font=flabel)
        gt.append({"kind": "value", "box": [405.0, 180.0, 650.0, 212.0], "text": dim})
        tstr = "HIGH-PRESSURE PUMP ASSEMBLY DWG" if not eval_mode else "HEAT EXCHANGER PIPING ISOMETRIC"

    # BOM / Schedule Table
    tx0, ty0 = 70, 650
    cols = [70, 260, 150, 160, 140]
    rh = 36
    for idx, (cw, hd) in enumerate(zip(cols, ["NO", "EQUIPMENT DESCRIPTION", "RATING", "TAG NUMBER", "STATUS"])):
        rx = tx0 + sum(cols[:idx])
        d.rectangle([rx, ty0, rx + cw, ty0 + rh], outline=LINE, fill=(235, 238, 242))
        d.text((rx + 8, ty0 + 8), hd, fill=INK, font=flabel)
    for r in range(6):
        ry = ty0 + (r + 1) * rh
        vals = [f"{r+1:02d}", rng.choice(vocab["items"]), f"{rng.choice([480, 750, 1200])} kW", f"10LAB{r+1}0AP", rng.choice(["ACTIVE", "SPARE"])]
        for idx, (cw, v) in enumerate(zip(cols, vals)):
            rx = tx0 + sum(cols[:idx])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 8, ry + 8), v, fill=INK, font=fval)
    gt.append({"kind": "table", "box": [float(tx0), float(ty0), float(tx0 + sum(cols)), float(ty0 + 7 * rh)], "text": "EQUIPMENT SCHEDULE TABLE"})

    ny = 955
    d.text((70, ny), "GENERAL ENGINEERING NOTES", fill=INK, font=flabel)
    cy = ny + 26
    for ln in vocab["notes"]:
        d.text((70, cy), ln, fill=INK, font=fsmall)
        cy += 22
    gt.append({"kind": "guide", "box": [70.0, float(ny), 840.0, float(cy + 6)], "text": "GENERAL ENGINEERING NOTES"})

    bx0, by0, bx1, by1 = w - 660, h - 290, w - 50, h - 50
    d.rectangle([bx0, by0, bx1, by1], outline=INK, width=2)
    d.text((bx0 + 18, by0 + 20), tstr, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [float(bx0 + 10), float(by0 + 10), float(bx1 - 10), float(by0 + 78)], "text": tstr})
    dwg = f"ENG-{rng.randint(100,999)}-R{rng.randint(0,4)}"
    d.text((bx0 + 18, by0 + 98), f"CLIENT: {rng.choice(vocab['companies'])}  DWG NO: {dwg}", fill=BLUE, font=flabel)
    gt.append({"kind": "value", "box": [float(bx0 + 15), float(by0 + 92), float(bx1 - 15), float(by0 + 132)], "text": dwg})
    eng = rng.choice(vocab["engineers"])
    d.text((bx0 + 18, by0 + 175), f"APPROVED BY: {eng}", fill=INK, font=flabel)
    sb = draw_stamp(d, bx1 - 80, by0 + 195, "APP", rng)
    gt.append({"kind": "sign", "box": sb, "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"en_dwg_{kind_idx%2}", "width": w, "height": h, "gt": gt}


def render_en_portrait(rng: random.Random, vocab: dict, eval_mode: bool, cat: str):
    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), (254, 254, 254))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 34)
    flabel = load_font(BOLD, 18)
    fval = load_font(GOTHIC, 18)
    fsmall = load_font(GULIM, 15)

    tstr = (
        rng.choice(["EQUIPMENT TECHNICAL DATASHEET", "LOTO SAFETY WORK PERMIT"])
        if cat == "industrial"
        else rng.choice(["COMMERCIAL INVOICE / QUOTATION", "MATERIAL PURCHASE ORDER (PO)"])
    ) if not eval_mode else (
        rng.choice(["CALIBRATION & TEST CERTIFICATE", "HAZARDOUS ENERGY ISOLATION FORM"])
        if cat == "industrial"
        else rng.choice(["VENDOR SUPPLY AGREEMENT ORDER", "PROFORMA QUOTATION STATEMENT"])
    )
    d.rectangle([80, 75, w - 380, 150], outline=INK, fill=(240, 243, 248), width=2)
    d.text((105, 95), tstr, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [80.0, 75.0, float(w - 380), 150.0], "text": tstr})

    ax0, ay0 = w - 350, 75
    d.rectangle([ax0, ay0, w - 80, 175], outline=LINE, width=2)
    eng = rng.choice(vocab["engineers"])
    d.text((ax0 + 14, ay0 + 12), f"SIGN: {eng}", fill=INK, font=flabel)
    draw_stamp(d, w - 125, ay0 + 60, "CHK", rng)
    gt.append({"kind": "sign", "box": [float(ax0), float(ay0), float(w - 80), 175.0], "text": eng})

    fy = 210
    for k, v in [
        ("Company / Vendor", rng.choice(vocab["companies"])),
        ("Facility / Site", rng.choice(vocab["sites"])),
        ("Ref / Permit No", f"REF-2026-{rng.randint(1000,9999)}"),
        ("Lead Inspector", eng),
    ]:
        d.rectangle([80, fy, 330, fy + 48], outline=LINE, fill=(243, 245, 249))
        d.rectangle([330, fy, w - 80, fy + 48], outline=LINE)
        d.text((94, fy + 12), k, fill=INK, font=flabel)
        d.text((346, fy + 12), v, fill=BLUE, font=fval)
        gt.append({"kind": "label", "box": [80.0, float(fy), 330.0, float(fy + 48)], "text": k})
        gt.append({"kind": "value", "box": [330.0, float(fy), float(w - 80), float(fy + 48)], "text": v})
        fy += 48

    ty = 445
    cols = [70, 350, 210, 210, 240]
    rh = 46
    for idx, (cw, hd) in enumerate(zip(cols, ["ID", "ITEM / PARAMETER", "SPEC / UNIT", "MEASURED / QTY", "RESULT"])):
        rx = 80 + sum(cols[:idx])
        d.rectangle([rx, ty, rx + cw, ty + rh], outline=LINE, fill=(232, 236, 244))
        d.text((rx + 8, ty + 12), hd, fill=INK, font=flabel)
    for r in range(8):
        ry = ty + (r + 1) * rh
        vals = [f"{r+1:02d}", rng.choice(vocab["items"]), f"{rng.uniform(10.0, 99.0):.1f} bar", f"{rng.randint(1, 20)} EA", "PASS / OK"]
        for idx, (cw, v) in enumerate(zip(cols, vals)):
            rx = 80 + sum(cols[:idx])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 8, ry + 12), v, fill=BLUE if idx >= 3 else INK, font=fval)
    gt.append({"kind": "table", "box": [80.0, float(ty), float(80 + sum(cols)), float(ty + 9 * rh)], "text": tstr})

    gy = ty + 9 * rh + 50
    d.text((80, gy), "TERMS, CONDITIONS & SAFETY DISCLAIMER", fill=INK, font=flabel)
    cy = gy + 32
    for ln in vocab["notes"]:
        d.text((80, cy), ln, fill=INK, font=fsmall)
        cy += 26
    gt.append({"kind": "guide", "box": [80.0, float(gy), float(w - 80), float(cy + 10)], "text": "SAFETY DISCLAIMER"})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"en_{cat}", "width": w, "height": h, "gt": gt}


def generate_en_split(out_dir: Path, split: str, per_cat: int):
    eval_mode = split == "eval"
    rng = random.Random(8181818 if eval_mode else 3131313)
    vocab = EN_EVAL_VOCAB if eval_mode else EN_TRAIN_VOCAB
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, list_raw = [], []
    cats = {}
    renderers = [
        ("drawings", lambda r: render_en_drawing(r, vocab, eval_mode, 0)),
        ("drawings", lambda r: render_en_drawing(r, vocab, eval_mode, 1)),
        ("industrial", lambda r: render_en_portrait(r, vocab, eval_mode, "industrial")),
        ("business", lambda r: render_en_portrait(r, vocab, eval_mode, "business")),
    ]
    idx = 0
    for cat, fn in renderers:
        for _ in range(per_cat):
            img, meta = fn(rng)
            meta["category"] = cat
            stem = f"diven_{split}_{cat}_{idx:04d}"
            ip = out_dir / f"{stem}.png"
            jp = out_dir / f"{stem}.json"
            img.save(ip)
            jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
            list_raw.append({"id": stem, "path": str(ip)})
            manifest.append({"id": stem, "clean_id": stem, "group": meta["doc"], "category": cat, "path": str(ip), "width": meta["width"], "height": meta["height"], "gt": meta["gt"]})
            cats[cat] = cats.get(cat, 0) + 1
            idx += 1
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[synth_en/{split}] {len(manifest)} pages -> {out_dir} | {cats}")


def generate_en_pid_field(bp_root: Path, out_dir: Path):
    """held-out 영어 마스터 스캔 열화 평가셋 10장 (eval-only seed=7777777)."""
    en_dir = bp_root / "core" / "fixtures" / "drawings" / "en"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7777777)
    list_raw = []
    for p in sorted(en_dir.glob("*.png")):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        x0, y0 = rng.randint(int(0.2 * w), int(0.6 * w)), rng.randint(int(0.2 * h), int(0.6 * h))
        d.rectangle([x0, y0, x0 + 110, y0 + 55], outline=RED, width=3)
        im = apply_scan_fx(im, [], rng, rotate_max=0.9)
        stem = f"en_scan_{p.stem}"
        ip = out_dir / f"{stem}.png"
        jp = out_dir / f"{stem}.json"
        im.save(ip)
        jp.write_text(json.dumps({"truth": {"drawing": p.stem}}, indent=1), encoding="utf8")
        list_raw.append({"id": stem, "path": str(ip)})
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[en_pid_field] {len(list_raw)} held-out EN P&ID field scans -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-out", default="out/diverse_train/synth")
    ap.add_argument("--eval-out", default="out/diverse_eval/synth")
    ap.add_argument("--train-per-fn", type=int, default=30, help="30 * 6 renderers = 180 train pages")
    ap.add_argument("--eval-per-fn", type=int, default=10, help="10 * 6 renderers = 60 eval pages")
    ap.add_argument("--blueprint-root", default=r"c:\Users\HP\Documents\GitHub\blueprint-sandbox")
    ap.add_argument("--sym-aug-out", default="out/diverse_train/symbols_aug")
    ap.add_argument("--en-train-out", default="out/diverse_train/synth_en")
    ap.add_argument("--en-eval-out", default="out/diverse_eval/synth_en")
    ap.add_argument("--en-pid-eval-out", default="out/diverse_eval/en_pid_field")
    ap.add_argument("--en-only", action="store_true")
    args = ap.parse_args()

    if not args.en_only:
        generate_split(Path(args.train_out), "train", args.train_per_fn)
        generate_split(Path(args.eval_out), "eval", args.eval_per_fn)
        gen_augmented_symbols(Path(args.blueprint_root), Path(args.sym_aug_out), random.Random(20261130), mult=1)
    if args.en_train_out:
        generate_en_split(Path(args.en_train_out), "train", 15)
    if args.en_eval_out:
        generate_en_split(Path(args.en_eval_out), "eval", 8)
    if args.en_pid_eval_out:
        generate_en_pid_field(Path(args.blueprint_root), Path(args.en_pid_eval_out))


if __name__ == "__main__":
    main()
