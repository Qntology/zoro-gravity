"""V3 다층 자가증류 데이터셋 생성기 (교육·시험지 / 의료·기업·법무 / 산업도면 1~3위 / 증강 심볼).

엄격한 학습/평가 분리:
  - `--split train` (seed=301) 과 `--split eval` (seed=909) 은 어휘 · 기관명 · 과목/품목 · 배치 · 시드가 완전히 다릅니다.
  - 심볼 증강 (`symbols_aug_v3`) 은 오직 `blueprint-sandbox/out/symbols/train.json` 만 사용합니다 (test/damaged 절대 미접근).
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
ARIAL = os.path.join(FONT_DIR, "arial.ttf")
TIMES = os.path.join(FONT_DIR, "times.ttf")

INK = (20, 22, 26)
LINE = (45, 50, 58)
BLUE = (24, 48, 136)
RED = (196, 28, 32)
TEAL = (20, 95, 110)

TRAIN_VOCAB = {
    "schools": ["서울중앙고등학교", "한빛과학고등학교", "국립한국대학교", "한국산업인력평가원"],
    "en_schools": ["Northbridge High School", "Pacific Institute of Technology", "Midwest Assessment Board"],
    "subjects_ko": ["국어 영역 (독서 · 문학)", "수학 영역 (미적분)", "물리학 II 평가", "행정법 총론 기출"],
    "subjects_en": ["Calculus & Linear Algebra Midterm", "Applied Physics Final Exam", "Reading Comprehension Assessment"],
    "students_ko": ["김하늘", "이서준", "박지우", "최민서", "정예은", "강태윤"],
    "students_en": ["Hannah Kim", "Daniel Park", "Claire Bennett", "Lucas Meyer", "Nora Sato"],
    "hospitals": ["연세중앙병원", "성모미래의원", "St. Jude Regional Clinic", "Harbor Medical Center"],
    "med_items": ["진찰료 및 처치", "혈액 · 영상검사", "처방 약제비 (7일)", "물리치료 · 재활"],
    "legal_firms": ["법무법인 정의", "한결 세무회계", "Vanguard Legal LLP", "Summit Audit Group"],
    "sites_ind": ["강남 프라임타워", "송도 메디컬센터", "Oakridge Logistics Hub", "Bavaria Tech Campus"],
    "engineers": ["오준석", "한수진", "백현우", "R. Howard", "A. Kowalski"],
}

EVAL_VOCAB = {
    "schools": ["부산해운대고등학교", "대전과학영재학교", "연세대학교 공과대학", "대한자격검정원"],
    "en_schools": ["Westfield Preparatory Academy", "Atlantic State University", "National STEM Examination Council"],
    "subjects_ko": ["영어 영역 (어휘 · 독해)", "수학 영역 (확률과 통계)", "화학 I 중간고사", "헌법 및 행정절차"],
    "subjects_en": ["Thermodynamics & Fluid Exam", "Discrete Mathematics Final", "Academic Writing & Logic Test"],
    "students_ko": ["윤도현", "송채원", "임시우", "조유나", "황준호", "신아린"],
    "students_en": ["Sophia Turner", "Ethan Morales", "Rachel Lin", "Owen Brooks", "Maya Patel"],
    "hospitals": ["고려새빛병원", "대한국민의료원", "Mercy General Hospital", "Cascadia Health System"],
    "med_items": ["응급실 관찰료", "CT 정밀판독", "항생제 주사 처방", "입원 병실료 차액"],
    "legal_firms": ["법무법인 태평", "미래 노무·세무법인", "Beacon Law Partners", "Alder Compliance Corp."],
    "sites_ind": ["여의도 금융센트럴", "인천 바이오플라자", "Rotterdam Cold Storage", "Austin Semiconductor Fab"],
    "engineers": ["남기훈", "서지혜", "권태호", "D. Callahan", "K. Lindqvist"],
}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    for p in (path, GOTHIC, ARIAL):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, name: str, rng: random.Random) -> list[float]:
    f = load_font(SERIF, 18)
    r = rng.randint(24, 30)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED, width=3)
    draw.ellipse([cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4], outline=RED, width=1)
    draw.text((cx - 18, cy - 11), name[:3], fill=RED, font=f)
    return [float(cx - r), float(cy - r), float(cx + r), float(cy + r)]


def draw_signature(draw: ImageDraw.ImageDraw, x0: int, y0: int, name: str, rng: random.Random) -> list[float]:
    f = load_font(GOTHIC, 21)
    ox = x0
    for ch in name[:8]:
        draw.text((ox, y0 + rng.randint(-2, 2)), ch, fill=BLUE, font=f)
        ox += 14 if ch.isascii() else 21
    draw.line([(x0 - 4, y0 + 27), (ox + 10, y0 + 24 + rng.randint(-3, 3))], fill=BLUE, width=2)
    return [float(x0 - 6), float(y0 - 4), float(max(ox + 12, x0 + 90)), float(y0 + 34)]


def apply_scan_fx(img: Image.Image, gt: list[dict], rng: random.Random, rotate_max: float = 1.3):
    w, h = img.size
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85)))
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * rng.uniform(0.92, 1.04) + rng.uniform(-7.0, 5.0)
    if rng.random() < 0.65:
        arr = arr + np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, rng.uniform(2.0, 6.5), arr.shape).astype(np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    deg = rng.uniform(-rotate_max, rotate_max)
    if abs(deg) > 0.2:
        img = img.rotate(deg, resample=Image.BICUBIC, fillcolor=(249, 249, 247))
        rad = math.radians(-deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = w / 2.0, h / 2.0
        for g in gt:
            bx = g["box"]
            xs, ys = [], []
            for x in (bx[0], bx[2]):
                for y in (bx[1], bx[3]):
                    dx, dy = x - cx, y - cy
                    xs.append(cx + dx * ca - dy * sa)
                    ys.append(cy + dx * sa + dy * ca)
            g["box"] = [max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))]
    return img


# ---------------------------------------------------------------------------
# 1. Education / Exam Papers (KO, EN, KO+EN Mixed)
# ---------------------------------------------------------------------------
def render_exam_paper(rng: random.Random, vocab: dict, eval_mode: bool, lang: str, variant: int):
    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), (253, 253, 251))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 34)
    fsub = load_font(BOLD, 20)
    fbody = load_font(SERIF if lang == "ko" else TIMES, 17)
    fval = load_font(GOTHIC if lang != "en" else ARIAL, 16)
    fsmall = load_font(GULIM, 13)

    if variant == 2:
        # Score report / OMR grading summary sheet
        title = (
            "2026학년도 학업성취도 성적통지표" if lang == "ko"
            else ("OFFICIAL ACADEMIC GRADE & OMR REPORT" if lang == "en" else "2026 성적 및 OMR 평가 결과서 (Exam Report)")
        )
        d.rectangle([70, 65, w - 70, 145], outline=INK, fill=(241, 244, 250), width=2)
        d.text((95, 86), title, fill=INK, font=ftitle)
        gt.append({"kind": "title", "box": [70.0, 65.0, float(w - 70), 145.0], "text": title})

        stu = rng.choice(vocab["students_en"] if lang == "en" else vocab["students_ko"])
        sch = rng.choice(vocab["en_schools"] if lang == "en" else vocab["schools"])
        sid = f"2026-{rng.randint(10,39)}-{rng.randint(101,999)}"
        fy = 180
        fields = [
            ("소속 학교 / School", sch) if lang != "en" else ("Institution", sch),
            ("성명 / Student Name", stu) if lang != "en" else ("Student Name", stu),
            ("수험번호 / Exam ID", sid) if lang != "en" else ("Candidate ID", sid),
            ("총점 · 석차등급", f"{rng.randint(365, 492)} / 500 (1등급)") if lang != "en" else ("Total Score / Percentile", f"{rng.randint(365, 492)} / 500 (96.4%)"),
        ]
        for k, v in fields:
            d.rectangle([70, fy, 350, fy + 48], outline=LINE, fill=(244, 246, 250))
            d.rectangle([350, fy, w - 70, fy + 48], outline=LINE)
            d.text((84, fy + 13), k, fill=INK, font=fsub)
            d.text((366, fy + 13), v, fill=BLUE, font=fval)
            gt.append({"kind": "label", "box": [70.0, float(fy), 350.0, float(fy + 48)], "text": k})
            gt.append({"kind": "value", "box": [350.0, float(fy), float(w - 70), float(fy + 48)], "text": v})
            fy += 48

        # Score rubric table
        ty = 415
        cols = [260, 180, 180, 180, 300]
        rh = 48
        headers = ["SUBJECT / 교과목", "SCORE", "MAX", "GRADE", "TEACHER NOTE"] if lang != "ko" else ["과목명", "득점", "만점", "등급", "담당 교사 평가"]
        for i, (cw, hd) in enumerate(zip(cols, headers)):
            rx = 70 + sum(cols[:i])
            d.rectangle([rx, ty, rx + cw, ty + rh], outline=LINE, fill=(232, 236, 244))
            d.text((rx + 10, ty + 13), hd, fill=INK, font=fsub)
        for r in range(6):
            ry = ty + (r + 1) * rh
            subj = rng.choice(vocab["subjects_en"] if lang == "en" else vocab["subjects_ko"])
            sc = rng.randint(78, 100)
            vals = [subj[:18], str(sc), "100", "A / 1등급" if sc >= 90 else "B / 2등급", "서술형 논리 우수" if lang != "en" else "Strong analytical work"]
            for i, (cw, val) in enumerate(zip(cols, vals)):
                rx = 70 + sum(cols[:i])
                d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
                d.text((rx + 10, ry + 13), val, fill=BLUE if i in (1, 3) else INK, font=fval)
        gt.append({"kind": "table", "box": [70.0, float(ty), float(70 + sum(cols)), float(ty + 7 * rh)], "text": "GRADE REPORT TABLE"})

        # OMR answer grid
        oy = ty + 7 * rh + 45
        d.rectangle([70, oy, 760, oy + 260], outline=LINE, fill=(249, 250, 252))
        d.text((88, oy + 12), "OMR RESPONSE SHEET (1~10)" if lang == "en" else "OMR 답안 마킹 확인란", fill=INK, font=fsub)
        for q in range(10):
            qx = 90 + (q % 5) * 130
            qy = oy + 52 + (q // 5) * 95
            d.text((qx, qy), f"{q+1:02d}.", fill=INK, font=fval)
            picked = rng.randint(0, 4)
            for c in range(5):
                cx = qx + 28 + c * 19
                cy = qy + 10
                if c == picked:
                    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=INK)
                else:
                    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline=LINE)
        gt.append({"kind": "table", "box": [70.0, float(oy), 760.0, float(oy + 260)], "text": "OMR ANSWER GRID"})

        # Teacher signature box
        d.rectangle([800, oy, w - 70, oy + 260], outline=LINE, width=2)
        t_name = rng.choice(vocab["engineers"])
        d.text((820, oy + 20), "평가교사 / Proctor Sign" if lang != "en" else "Graded & Certified By", fill=INK, font=fsub)
        sb = draw_signature(d, 825, oy + 85, t_name, rng)
        draw_stamp(d, w - 135, oy + 185, t_name, rng)
        gt.append({"kind": "sign", "box": [800.0, float(oy), float(w - 70), float(oy + 260)], "text": t_name})

        # Notice footer
        ny = h - 220
        note_lines = (
            ["※ 성적 이의신청은 배부일로부터 5일 이내 교과 담당 교사에게 서면 제출합니다.", "※ OMR 판독 오류 의심 시 원본 답안지 대조를 요청할 수 있습니다."]
            if lang != "en"
            else ["NOTE 1. Grade appeals must be submitted in writing within 5 days.", "NOTE 2. Optical OMR marks are verified against physical answer sheets."]
        )
        d.text((70, ny), "안내 및 주의사항" if lang != "en" else "EXAM NOTICE", fill=INK, font=fsub)
        for idx_n, ln in enumerate(note_lines):
            d.text((70, ny + 32 + idx_n * 28), ln, fill=INK, font=fsmall)
        gt.append({"kind": "guide", "box": [70.0, float(ny), float(w - 70), float(ny + 100)], "text": "EXAM NOTICE"})
    else:
        # 2-column or 1-column exam question paper
        subj = rng.choice(vocab["subjects_en"] if lang == "en" else vocab["subjects_ko"])
        title = (
            f"2026학년도 평가 시험 문제지 - {subj}" if lang == "ko"
            else (f"2026 EXAMINATION PAPER : {subj}" if lang == "en" else f"2026 학기말 평가 (Final Exam) - {subj}")
        )
        d.rectangle([60, 55, w - 60, 140], outline=INK, width=2, fill=(244, 246, 250))
        d.text((85, 78), title, fill=INK, font=ftitle)
        gt.append({"kind": "title", "box": [60.0, 55.0, float(w - 60), 140.0], "text": title})

        # Student ID / Time / Teacher Confirm Strip
        sy = 160
        stu = rng.choice(vocab["students_en"] if lang == "en" else vocab["students_ko"])
        sid = f"{rng.randint(1,3)}0{rng.randint(1,9)}-{rng.randint(10,35)}"
        d.rectangle([60, sy, 230, sy + 46], outline=LINE, fill=(238, 240, 244))
        d.rectangle([230, sy, 520, sy + 46], outline=LINE)
        d.rectangle([520, sy, 690, sy + 46], outline=LINE, fill=(238, 240, 244))
        d.rectangle([690, sy, 930, sy + 46], outline=LINE)
        d.text((74, sy + 12), "성명 / Name" if lang != "en" else "Student", fill=INK, font=fsub)
        d.text((244, sy + 12), stu, fill=BLUE, font=fval)
        d.text((534, sy + 12), "학번 / ID" if lang != "en" else "Seat ID", fill=INK, font=fsub)
        d.text((704, sy + 12), sid, fill=BLUE, font=fval)
        gt.append({"kind": "label", "box": [60.0, float(sy), 230.0, float(sy + 46)], "text": "성명"})
        gt.append({"kind": "value", "box": [230.0, float(sy), 520.0, float(sy + 46)], "text": stu})
        gt.append({"kind": "label", "box": [520.0, float(sy), 690.0, float(sy + 46)], "text": "학번"})
        gt.append({"kind": "value", "box": [690.0, float(sy), 930.0, float(sy + 46)], "text": sid})

        d.rectangle([945, sy - 6, w - 60, sy + 64], outline=LINE, width=2)
        t_name = rng.choice(vocab["engineers"])
        d.text((958, sy + 2), "감독확인" if lang != "en" else "PROCTOR", fill=INK, font=fsmall)
        draw_signature(d, 962, sy + 24, t_name, rng)
        gt.append({"kind": "sign", "box": [945.0, float(sy - 6), float(w - 60), float(sy + 64)], "text": t_name})

        # Vertical divider for 2-column exam layout
        cols_x = [65, 635] if variant == 0 else [75]
        if variant == 0:
            d.line([(w // 2, 245), (w // 2, h - 180)], fill=(150, 155, 165), width=2)

        qnum = 1
        for ci, x0 in enumerate(cols_x):
            col_w = 535 if variant == 0 else (w - 150)
            qy = 250
            # Boxed passage or formula diagram in top of column
            if ci == 0:
                bh = 210
                d.rectangle([x0, qy, x0 + col_w, qy + bh], outline=INK, width=2, fill=(248, 249, 252))
                ptxt = (
                    "[자료/보기] 다음은 열역학 제2법칙과 에너지 효율(η = W/Q_H)에 관한 그래프이다.\n표의 조건 t=0~10s 구간에서 상태 변화를 해석하시오."
                    if lang != "en"
                    else "[Exhibit A] Consider f(x) = 3x^2 - 12x + 7 and the thermodynamic efficiency\nratio eta = W / Q_H measured across steps t = 0..10s below."
                )
                d.text((x0 + 16, qy + 14), ptxt, fill=INK, font=fbody)
                # Embedded small reference table inside exam paper
                tx, ty = x0 + 20, qy + 85
                d.rectangle([tx, ty, x0 + col_w - 20, ty + 105], outline=LINE)
                d.line([(tx, ty + 35), (x0 + col_w - 20, ty + 35)], fill=LINE, width=1)
                d.line([(tx, ty + 70), (x0 + col_w - 20, ty + 70)], fill=LINE, width=1)
                d.text((tx + 12, ty + 8), "구간 Step   |   T1 (K)   |   P1 (MPa)   |   η (%)", fill=INK, font=fval)
                d.text((tx + 12, ty + 43), "   (A)           320          1.40         41.2", fill=BLUE, font=fval)
                d.text((tx + 12, ty + 78), "   (B)           480          2.85         54.6", fill=BLUE, font=fval)
                gt.append({"kind": "table", "box": [float(tx), float(ty), float(x0 + col_w - 20), float(ty + 105)], "text": "EXAM DATA TABLE"})
                qy += bh + 28

            # Numbered exam questions + choices
            n_qs = 3 if variant == 0 else 5
            for _ in range(n_qs):
                if qy > h - 340:
                    break
                pts = rng.choice([2, 3, 4, 5])
                q_stem = (
                    f"{qnum}. 위 자료에서 시스템의 엔트로피 변화량과 정량 수치의 관계로 옳은 것은? [{pts}점]"
                    if lang == "ko"
                    else (
                        f"{qnum}. Based on the conditions above, determine the net rate at t = {rng.randint(2,9)}s. [{pts} pts]"
                        if lang == "en"
                        else f"{qnum}. 위 graph에서 Efficiency eta와 ΔP의 옳은 relation은? [{pts}점]"
                    )
                )
                d.text((x0, qy), q_stem, fill=INK, font=fsub if len(q_stem) < 42 else fbody)
                choices = (
                    [f"① {rng.randint(10,30)} kJ/K 증가", f"② {rng.randint(31,55)} kJ/K 일정", f"③ 에너지 손실 0%", f"④ 역전 현상 발생", f"⑤ 조건 불충분"]
                    if lang != "en"
                    else [f"(A) {rng.randint(10,30)} units", f"(B) {rng.randint(31,60)} units", "(C) Remains constant", "(D) Zero net work"]
                )
                cy = qy + 38
                for ch in choices:
                    d.text((x0 + 18, cy), ch, fill=INK, font=fval)
                    cy += 30
                # Student handwritten answer circle / value mark
                ans_y = qy + 38 + rng.randint(0, len(choices) - 1) * 30
                d.ellipse([x0 + 10, ans_y - 2, x0 + 46, ans_y + 24], outline=BLUE, width=2)
                gt.append({"kind": "value", "box": [float(x0), float(qy), float(x0 + col_w - 10), float(cy + 4)], "text": f"Q{qnum} [{pts}점]"})
                qy = cy + 28
                qnum += 1

        # Bottom exam instruction footer (guide)
        ny = h - 145
        note = (
            "※ 문제지의 해당란에 성명과 수험번호를 정확히 기입하시오. 시험 종료령이 울리면 필기도구를 놓아야 합니다."
            if lang != "en"
            else "NOTE: Verify your seat ID and keep all work inside the boxed response area. Stop writing immediately when time expires."
        )
        d.line([(60, ny - 10), (w - 60, ny - 10)], fill=LINE, width=1)
        d.text((65, ny + 6), note, fill=INK, font=fsmall)
        gt.append({"kind": "guide", "box": [60.0, float(ny), float(w - 60), float(ny + 55)], "text": "EXAM INSTRUCTIONS"})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"exam_v{variant}", "category": "education", "width": w, "height": h, "gt": gt}


# ---------------------------------------------------------------------------
# 2. Healthcare & Enterprise Legal/Finance Docs (KO, EN, KO+EN Mixed)
# ---------------------------------------------------------------------------
def render_med_legal_doc(rng: random.Random, vocab: dict, eval_mode: bool, lang: str, subtype: str):
    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), (254, 254, 254))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 34)
    flabel = load_font(BOLD, 18)
    fval = load_font(GOTHIC if lang != "en" else ARIAL, 17)
    fsmall = load_font(GULIM, 14)

    is_med = subtype in ("diagnosis", "med_receipt")
    if is_med:
        org = rng.choice(vocab["hospitals"])
        person = rng.choice(vocab["students_en"] if lang == "en" else vocab["students_ko"])
        title = (
            ("진 단 서 / 소 견 서" if subtype == "diagnosis" else "진료비 계산서 · 영수증") if lang == "ko"
            else ("MEDICAL DIAGNOSIS CERTIFICATE" if subtype == "diagnosis" else "HOSPITAL BILLING STATEMENT") if lang == "en"
            else ("의료 진단서 (Medical Certificate)" if subtype == "diagnosis" else "진료비 영수증 (Medical Receipt)")
        )
        pairs = [
            ("의료기관 / Hospital", org),
            ("환자 성명 / Patient", person),
            ("등록번호 / Chart ID", f"MED-{rng.randint(10000,99999)}"),
            ("진료일자 / Visit Date", f"2026-10-{rng.randint(10,28):02d}"),
            ("상병코드 / ICD-10", f"J{rng.randint(10,45)}.{rng.randint(0,9)}"),
        ]
    else:
        org = rng.choice(vocab["legal_firms"])
        person = rng.choice(vocab["students_en"] if lang == "en" else vocab["students_ko"])
        title = (
            ("전 자 세 금 계 산 서" if subtype == "tax_invoice" else "공 정 거 래  계 약 서") if lang == "ko"
            else ("CORPORATE TAX INVOICE" if subtype == "tax_invoice" else "COMMERCIAL LEGAL CONTRACT") if lang == "en"
            else ("전자 세금계산서 (Tax Invoice)" if subtype == "tax_invoice" else "용역 표준계약서 (Contract)")
        )
        pairs = [
            ("공급자 / Issuer", org),
            ("담당자 / Representative", person),
            ("사업자번호 / Tax ID", f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(10000,99999)}"),
            ("작성일자 / Issue Date", f"2026-11-{rng.randint(10,28):02d}"),
            ("합계금액 / Total Amount", f"{rng.randint(120,980)*10000:,} 원" if lang != "en" else f"USD {rng.randint(1200,9800):,}.00"),
        ]

    d.rectangle([80, 75, w - 370, 152], outline=INK, fill=(240, 243, 249), width=2)
    d.text((102, 95), title, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [80.0, 75.0, float(w - 370), 152.0], "text": title})

    # Approval sign box
    d.rectangle([w - 350, 75, w - 80, 195], outline=LINE, width=2)
    doc_p = rng.choice(vocab["engineers"])
    d.text((w - 335, 86), "확인 직인 / Seal" if lang != "en" else "CERTIFIED SEAL", fill=INK, font=flabel)
    draw_stamp(d, w - 135, 145, org, rng)
    draw_signature(d, w - 332, 125, doc_p, rng)
    gt.append({"kind": "sign", "box": [float(w - 350), 75.0, float(w - 80), 195.0], "text": doc_p})

    fy = 220
    for k, v in pairs:
        d.rectangle([80, fy, 360, fy + 48], outline=LINE, fill=(243, 245, 249))
        d.rectangle([360, fy, w - 80, fy + 48], outline=LINE)
        d.text((94, fy + 13), k, fill=INK, font=flabel)
        d.text((376, fy + 13), v, fill=BLUE, font=fval)
        gt.append({"kind": "label", "box": [80.0, float(fy), 360.0, float(fy + 48)], "text": k})
        gt.append({"kind": "value", "box": [360.0, float(fy), float(w - 80), float(fy + 48)], "text": v})
        fy += 48

    ty = 500
    cols = [70, 380, 170, 210, 250]
    rh = 48
    hds = ["NO", "항목 / DESCRIPTION", "수량 QTY", "단가 UNIT", "금액 AMOUNT"] if lang != "en" else ["NO", "LINE ITEM", "QTY", "UNIT PRICE", "TOTAL"]
    for i, (cw, hd) in enumerate(zip(cols, hds)):
        rx = 80 + sum(cols[:i])
        d.rectangle([rx, ty, rx + cw, ty + rh], outline=LINE, fill=(232, 236, 244))
        d.text((rx + 8, ty + 13), hd, fill=INK, font=flabel)
    for r in range(8):
        ry = ty + (r + 1) * rh
        desc = rng.choice(vocab["med_items"]) if is_med else f"검증·공급 품목 #{r+10}"
        amt = rng.randint(15, 240) * 1000
        vals = [f"{r+1:02d}", desc, f"{rng.randint(1,5)} EA", f"{amt//10:,}", f"{amt:,}"]
        for i, (cw, v) in enumerate(zip(cols, vals)):
            rx = 80 + sum(cols[:i])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 8, ry + 13), v, fill=BLUE if i >= 3 else INK, font=fval)
    gt.append({"kind": "table", "box": [80.0, float(ty), float(80 + sum(cols)), float(ty + 9 * rh)], "text": title})

    # Legal/medical fine print paragraph (guide)
    gy = ty + 9 * rh + 65
    d.text((80, gy), "법적 고지 · 개인정보 및 약관 안내" if lang != "en" else "LEGAL TERMS & PRIVACY NOTICE", fill=INK, font=flabel)
    notes = (
        [
            "1. 본 문서는 관련 법령 및 내부 규정에 의거 적법하게 발행되었으며 위·변조 시 법적 책임을 집니다.",
            "2. 의료·개인정보는 심사 목적 외 제3자 제공이 금지되며 보존기한 경과 후 즉시 파기합니다.",
            "3. 발행일로부터 30일 이내 이의신청 및 재검수 접수가 가능합니다.",
        ]
        if lang != "en"
        else [
            "1. Issued under applicable statutory compliance rules; unauthorized alteration is strictly prohibited.",
            "2. Personal health and financial identifiers are protected and purged upon retention expiry.",
            "3. Disputes or re-audits must be filed with the compliance desk within 30 calendar days.",
        ]
    )
    cy = gy + 32
    for ln in notes:
        d.text((80, cy), ln, fill=INK, font=fsmall)
        cy += 26
    gt.append({"kind": "guide", "box": [80.0, float(gy), float(w - 80), float(cy + 12)], "text": "LEGAL TERMS NOTICE"})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"biz_{subtype}", "category": "med_legal", "width": w, "height": h, "gt": gt}


# ---------------------------------------------------------------------------
# 3. Ranked Industrial Drawings (#1 building_mep, #2 electrical, #3 fire_safety)
# ---------------------------------------------------------------------------
def render_ranked_industrial_drawing(rng: random.Random, vocab: dict, eval_mode: bool, domain: str, lang: str, randomize_layout: bool = False):
    w, h = 1754, 1240
    img = Image.new("RGB", (w, h), (252, 252, 250))
    d = ImageDraw.Draw(img)
    gt = []
    ftitle = load_font(BOLD, 26)
    flabel = load_font(BOLD, 17)
    fval = load_font(GOTHIC if lang != "en" else ARIAL, 15)
    fsmall = load_font(GULIM, 13)

    d.rectangle([28, 28, w - 28, h - 28], outline=LINE, width=3)
    d.rectangle([40, 40, w - 40, h - 40], outline=LINE, width=1)
    site = rng.choice(vocab["sites_ind"])
    eng = rng.choice(vocab["engineers"])

    if domain == "building_mep":
        tstr = (
            "건축 평면 · 공조설비 계통도 (BIM MEP)" if lang == "ko"
            else ("ARCHITECTURAL FLOOR & HVAC MEP PLAN" if lang == "en" else "건축 평면 및 HVAC 공조도 (BIM MEP)")
        )
        prefix, prefix_id = "BM1AHU", "ARC-402"
        # Floor structural grid & AHU duct routing
        for gx in (180, 460, 740, 1020):
            d.line([(gx, 110), (gx, 620)], fill=(175, 180, 190), width=1)
        for gy in (160, 340, 520):
            d.line([(120, gy), (1280, gy)], fill=(175, 180, 190), width=1)
        d.rectangle([180, 160, 1020, 520], outline=INK, width=4)
        d.line([(240, 250), (960, 250)], fill=BLUE, width=4)
        d.line([(240, 420), (960, 420)], fill=TEAL, width=4)
        for i in range(4):
            bx = 220 + i * 220 + (rng.randint(-20, 20) if randomize_layout else 0)
            by = (215 if i % 2 == 0 else 385) + (rng.randint(-35, 35) if randomize_layout else 0)
            d.rectangle([bx, by, bx + 150, by + 70], outline=INK, width=2, fill=(244, 247, 250))
            tag = f"BM1AHU{i+1}0AP01"
            d.text((bx + 12, by + 12), tag, fill=BLUE, font=flabel)
            d.text((bx + 12, by + 38), f"공조기 #{i+1}" if lang != "en" else f"AHU-UNIT-{i+1}", fill=INK, font=fval)
            gt.append({"kind": "value", "box": [float(bx), float(by), float(bx + 150), float(by + 70)], "text": tag})
        sched_hd = ["NO", "EQUIPMENT TAG", "CAPACITY", "FLOOR ZONE", "STATUS"]
        sched_rows = lambda r: [f"{r+1:02d}", f"BM1AHU{r+1}0AP0{r+1}", f"{rng.randint(15,60)*1000} CMH", f"{r+1}F CORE", rng.choice(["RUN", "STBY"])]
        notes = ["1. 건축 구조 중심선 기준 덕트 보온 두께 25mm 이상 시공.", "2. 공조기 차압 센서 BM1AHU10CP01 정상 240 Pa 기준."]
    elif domain == "electrical":
        tstr = (
            "22.9kV 수변전 · 동력 배선 단선결선도" if lang == "ko"
            else ("22.9kV POWER SUBSTATION & WIRING SLD" if lang == "en" else "수변전 · 배선 단선결선도 (IEC SLD)")
        )
        prefix, prefix_id = "EL1SWG", "SLD-201"
        y_bus = rng.randint(145, 265) if randomize_layout else (185 if not eval_mode else 225)
        d.line([(120, y_bus), (1280, y_bus)], fill=INK, width=5)
        d.text((130, y_bus - 30), "MAIN 22.9kV / 380V BUSBAR", fill=INK, font=flabel)
        gt.append({"kind": "value", "box": [125.0, float(y_bus - 32), 410.0, float(y_bus - 6)], "text": "MAIN BUSBAR"})
        for i in range(4):
            fx = 210 + i * 265 + (rng.randint(-30, 30) if randomize_layout else 0)
            d.line([(fx, y_bus), (fx, y_bus + 100)], fill=INK, width=2)
            d.rectangle([fx - 20, y_bus + 100, fx + 20, y_bus + 140], outline=INK, width=2)
            d.line([(fx - 20, y_bus + 100), (fx + 20, y_bus + 140)], fill=INK, width=2)
            d.line([(fx, y_bus + 140), (fx, y_bus + 220)], fill=INK, width=2)
            d.ellipse([fx - 22, y_bus + 220, fx + 22, y_bus + 264], outline=INK, width=2)
            d.ellipse([fx - 22, y_bus + 248, fx + 22, y_bus + 292], outline=INK, width=2)
            tag = f"EL1SWG{i+1}0CB01"
            d.text((fx + 28, y_bus + 112), tag, fill=BLUE, font=flabel)
            d.text((fx + 28, y_bus + 138), f"3C-240SQ CV", fill=INK, font=fval)
            gt.append({"kind": "value", "box": [float(fx + 25), float(y_bus + 108), float(fx + 220), float(y_bus + 162)], "text": tag})
        sched_hd = ["CKT", "CIRCUIT TAG", "RATING (A)", "CABLE SPEC", "PANEL"]
        sched_rows = lambda r: [f"{r+1:02d}", f"EL1MCC{r+1}0CB0{r+1}", f"{rng.choice([250, 400, 630, 1250])} A", "F-CV 3Cx150", f"SWG-{r+1}"]
        notes = ["1. 전 케이블은 난연 F-CV 규격 적용 및 단말 LOTO 접지 확인 필수.", "2. 차단기 EL1SWG10CB01 과전류 트립 설정은 MOC/MOP 원장 승인치 준수."]
    else:  # fire_safety
        tstr = (
            "소방 스프링클러 · 화재감지 계통도 (NFPA)" if lang == "ko"
            else ("FIRE SPRINKLER & ALARM RISER DIAGRAM" if lang == "en" else "소방 설비 · R형 감지기 계통도 (Fire Safety)")
        )
        prefix, prefix_id = "FP1SPR", "FPD-302"
        # Riser piping & red fire lines
        d.line([(160, 170), (1220, 170)], fill=RED, width=4)
        d.line([(160, 170), (160, 560)], fill=RED, width=4)
        d.line([(160, 390), (1220, 390)], fill=RED, width=3)
        for i in range(4):
            sx = 290 + i * 235 + (rng.randint(-20, 20) if randomize_layout else 0)
            y = 270 + (rng.randint(-35, 35) if randomize_layout else 0)
            d.line([(sx, 170), (sx, y)], fill=RED, width=2)
            d.ellipse([sx - 18, y, sx + 18, y + 36], outline=RED, width=2)
            d.text((sx - 8, y + 8), "SP", fill=RED, font=flabel)
            tag = f"FP1SPR{i+1}0VV01"
            d.text((sx + 24, y - 30), tag, fill=BLUE, font=flabel)
            d.text((sx + 24, y - 4), "SPK HEAD 68C" if lang == "en" else "폐쇄형 헤드 68℃", fill=INK, font=fval)
            gt.append({"kind": "value", "box": [float(sx - 20), float(y - 34), float(sx + 205), float(y + 38)], "text": tag})
        sched_hd = ["NO", "FIRE DEVICE TAG", "SET PRESS", "ZONE", "INTERLOCK"]
        sched_rows = lambda r: [f"{r+1:02d}", f"FP1SPR{r+1}0AP0{r+1}", f"{rng.uniform(0.7,1.2):.2f} MPa", f"ZONE-{r+1}", "R-PANEL"]
        notes = ["1. 소방 배관은 배관용 탄소강관(SPP) 적색 도장 및 내진 버팀대 설치.", "2. R형 수신반 연동 제연댐퍼 기동 전 현장 압력스위치 연동 확인."]

    # Equipment Schedule Table (bottom left)
    tx0, ty0 = 68, rng.randint(600, 700) if randomize_layout else (665 if not eval_mode else 640)
    cols = [75, 250, 160, 165, 165]
    rh = 36
    for i, (cw, hd) in enumerate(zip(cols, sched_hd)):
        rx = tx0 + sum(cols[:i])
        d.rectangle([rx, ty0, rx + cw, ty0 + rh], outline=LINE, fill=(235, 238, 244))
        d.text((rx + 8, ty0 + 8), hd, fill=INK, font=flabel)
    for r in range(6):
        ry = ty0 + (r + 1) * rh
        for i, (cw, v) in enumerate(zip(cols, sched_rows(r))):
            rx = tx0 + sum(cols[:i])
            d.rectangle([rx, ry, rx + cw, ry + rh], outline=LINE)
            d.text((rx + 8, ry + 8), v, fill=INK, font=fval)
    gt.append({"kind": "table", "box": [float(tx0), float(ty0), float(tx0 + sum(cols)), float(ty0 + 7 * rh)], "text": "EQUIPMENT SCHEDULE TABLE"})

    # General Notes (guide)
    ny = 955
    d.text((68, ny), "일반 주기사항 / GENERAL NOTES", fill=INK, font=flabel)
    cy = ny + 26
    for ln in notes:
        d.text((68, cy), ln, fill=INK, font=fsmall)
        cy += 22
    gt.append({"kind": "guide", "box": [68.0, float(ny), 860.0, float(cy + 12)], "text": "GENERAL NOTES"})

    # Title Block + Approval Stamp (bottom right)
    bx0, by0, bx1, by1 = w - 670, h - 290, w - 48, h - 48
    d.rectangle([bx0, by0, bx1, by1], outline=INK, width=2)
    d.text((bx0 + 18, by0 + 18), tstr, fill=INK, font=ftitle)
    gt.append({"kind": "title", "box": [float(bx0 + 8), float(by0 + 8), float(bx1 - 8), float(by0 + 74)], "text": tstr})
    dwg_no = f"{prefix_id}-R{rng.randint(1,4)}"
    d.text((bx0 + 18, by0 + 96), f"SITE: {site}   DWG: {dwg_no}", fill=BLUE, font=flabel)
    gt.append({"kind": "value", "box": [float(bx0 + 14), float(by0 + 90), float(bx1 - 14), float(by0 + 132)], "text": dwg_no})
    d.text((bx0 + 18, by0 + 174), f"APPROVED BY: {eng}", fill=INK, font=flabel)
    sb = draw_stamp(d, bx1 - 80, by0 + 195, "APP", rng)
    gt.append({"kind": "sign", "box": sb, "text": eng})

    img = apply_scan_fx(img, gt, rng)
    return img, {"doc": f"ind_{domain}", "category": domain, "width": w, "height": h, "gt": gt}


# ---------------------------------------------------------------------------
# 4. Train-Only Hard-Mined Multi-Domain Symbol Augmentation
# ---------------------------------------------------------------------------
def gen_symbols_aug_v3(bp_root: Path, out_dir: Path, rng: random.Random):
    """training-only out/symbols/train.json 전용 하드마이닝 증강 (test/damaged 절대 미접근).
    특히 turbine 오분류 해소를 위해 turbine 을 3배 오버샘플링합니다.
    """
    sym_root = bp_root / "out" / "symbols"
    idx_path = sym_root / "train.json"
    if not idx_path.is_file():
        print("[symbols_aug_v3] blueprint out/symbols/train.json 없음 — 건너뜀")
        return
    data = json.loads(idx_path.read_text(encoding="utf8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    aug_samples, list_raw = [], []
    cnt_by_cls = {}
    for i, s in enumerate(data["samples"]):
        cls = s["class"]
        mult = 5 if cls == "turbine" else (2 if cls in ("valve", "pump", "exchanger", "breaker", "panel", "none") else 1)
        src_img = Image.open(sym_root / s["path"]).convert("RGB")
        w, h = src_img.size
        for k in range(mult):
            im = src_img.copy()
            if cls == "turbine":
                if rng.random() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                deg = rng.uniform(-6.0, 6.0)
            elif cls in ("valve", "breaker", "transformer"):
                deg = (90.0 if rng.random() < 0.35 else 0.0) + rng.uniform(-6.0, 6.0)
            else:
                deg = rng.uniform(-6.0, 6.0)
            if abs(deg) > 0.5:
                im = im.rotate(deg, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
            if cls != "none" and rng.random() < 0.45:
                d = ImageDraw.Draw(im)
                mode = rng.randrange(3)
                col = (rng.randint(15, 55),) * 3
                lw = rng.choice([2, 3])
                if mode == 0:
                    off = rng.randint(2, 7)
                    side = rng.randrange(4)
                    if side == 0:
                        d.line([(0, off), (w - 1, off)], fill=col, width=lw)
                    elif side == 1:
                        d.line([(0, h - 1 - off), (w - 1, h - 1 - off)], fill=col, width=lw)
                    elif side == 2:
                        d.line([(off, 0), (off, h - 1)], fill=col, width=lw)
                    else:
                        d.line([(w - 1 - off, 0), (w - 1 - off, h - 1)], fill=col, width=lw)
                elif mode == 1:
                    stub = max(4, int(0.15 * min(w, h)))
                    side = rng.randrange(4)
                    if side == 0:
                        d.line([(0, h // 2), (stub, h // 2)], fill=col, width=lw)
                    elif side == 1:
                        d.line([(w - 1 - stub, h // 2), (w - 1, h // 2)], fill=col, width=lw)
                    elif side == 2:
                        d.line([(w // 2, 0), (w // 2, stub)], fill=col, width=lw)
                    else:
                        d.line([(w // 2, h - 1 - stub), (w // 2, h - 1)], fill=col, width=lw)
                else:
                    for _ in range(rng.randint(2, 3)):
                        tx = rng.randint(2, max(3, min(10, w // 4)))
                        ty = rng.randint(2, max(3, min(10, h // 4)))
                        if rng.random() < 0.5:
                            d.line([(tx, ty), (tx + rng.randint(3, 6), ty)], fill=col, width=2)
                        else:
                            d.line([(tx, ty), (tx, ty + rng.randint(3, 6))], fill=col, width=2)
            if rng.random() < 0.4:
                im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.7)))
            arr = np.asarray(im, dtype=np.float32)
            arr = arr * rng.uniform(0.86, 1.07) + rng.uniform(-12.0, 8.0)
            arr = arr + np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, rng.uniform(1.5, 6.5), arr.shape).astype(np.float32)
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            if rng.random() < 0.55:
                pad = rng.randint(1, 5)
                im = im.crop((pad, pad, w - pad, h - pad)).resize((w, h), Image.BICUBIC)
            name = f"v3sym_{i:04d}_{k}.png"
            out_p = out_dir / name
            im.save(out_p)
            sid = f"v3sym_{i:04d}_{k}"
            aug_samples.append({"id": sid, "class": cls, "path": str(out_p)})
            list_raw.append({"id": sid, "path": str(out_p)})
            cnt_by_cls[cls] = cnt_by_cls.get(cls, 0) + 1
    (out_dir / "manifest.json").write_text(json.dumps({"classes": data["classes"], "samples": aug_samples}, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[symbols_aug_v3] {len(aug_samples)} train-only crops -> {out_dir} | {cnt_by_cls}")


def emit_dataset(out_dir: Path, prefix: str, items: list[tuple[Image.Image, dict]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, list_raw, cats = [], [], {}
    for idx, (img, meta) in enumerate(items):
        stem = f"{prefix}_{idx:04d}"
        ip = out_dir / f"{stem}.png"
        jp = out_dir / f"{stem}.json"
        img.save(ip)
        jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
        list_raw.append({"id": stem, "path": str(ip)})
        manifest.append({"id": stem, "clean_id": stem, "group": meta["doc"], "category": meta["category"], "path": str(ip), "width": meta["width"], "height": meta["height"], "gt": meta["gt"]})
        cats[meta["category"]] = cats.get(meta["category"], 0) + 1
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[{prefix}] {len(manifest)} pages -> {out_dir} | {cats}")


def gen_v3_2_aug(zr: Path, br: Path):
    """V3.2 학습 전용 보강: (1) 신규 CAD 시드 20260777 로 2,000건 심볼 생성, (2) 랜덤 배치 산업도면 60장."""
    import importlib.util

    sym_out = zr / "out" / "distill" / "symbols_synth_v3"
    sym_out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("bp_gen_pid", str(br / "scripts" / "gen_pid_drawings.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    db = json.loads(Path(mod.SEED).read_text(encoding="utf8"))
    n_sym = mod.symbol_samples(db, str(sym_out), "synth", 20260777, 160, 400)
    synth_idx = json.loads((sym_out / "synth.json").read_text(encoding="utf8"))
    manifest_samples = []
    list_raw = []
    for i, s in enumerate(synth_idx["samples"]):
        sid = f"synth_{i}"
        p = str(sym_out / s["path"])
        manifest_samples.append({"id": sid, "class": s["class"], "path": p})
        list_raw.append({"id": sid, "path": p})
    (sym_out / "manifest.json").write_text(
        json.dumps({"classes": synth_idx["classes"], "samples": manifest_samples}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    (sym_out / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[symbols_synth_v3] {n_sym} fresh train-only CAD crops (seed=20260777) -> {sym_out}")

    rng = random.Random(3099)
    items = []
    langs = ["ko", "en", "mix"]
    for dom, count in [("electrical", 36), ("building_mep", 12), ("fire_safety", 12)]:
        for k in range(count):
            items.append(render_ranked_industrial_drawing(rng, TRAIN_VOCAB, False, dom, langs[k % 3], randomize_layout=True))
    emit_dataset(zr / "out" / "ind_v3_aug_train", "indv3aug_train", items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoro-root", default=r"c:\Users\HP\Documents\GitHub\zoro-gravity")
    ap.add_argument("--blueprint-root", default=r"c:\Users\HP\Documents\GitHub\blueprint-sandbox")
    ap.add_argument("--symbols-only", action="store_true")
    ap.add_argument("--v3-2-aug", action="store_true")
    args = ap.parse_args()
    zr = Path(args.zoro_root)
    br = Path(args.blueprint_root)

    if args.v3_2_aug:
        gen_v3_2_aug(zr, br)
        return
    if args.symbols_only:
        gen_symbols_aug_v3(br, zr / "out" / "distill" / "symbols_aug_v3", random.Random(777))
        return

    # 1. Education / Exam Papers (train: 90, eval: 32)
    for split, seed, counts in [
        ("train", 3011, [("ko", 30), ("en", 30), ("mix", 30)]),
        ("eval", 9091, [("ko", 12), ("en", 10), ("mix", 10)]),
    ]:
        rng = random.Random(seed)
        vocab = EVAL_VOCAB if split == "eval" else TRAIN_VOCAB
        eval_mode = split == "eval"
        items = []
        for lang, n in counts:
            for k in range(n):
                items.append(render_exam_paper(rng, vocab, eval_mode, lang, k % 3))
        emit_dataset(zr / "out" / f"exam_edu_{split}", f"exam_{split}", items)

    # 2. Healthcare & Enterprise/Legal Docs (train: 80, eval: 30)
    for split, seed, counts in [
        ("train", 3012, [("ko", 30), ("en", 25), ("mix", 25)]),
        ("eval", 9092, [("ko", 10), ("en", 10), ("mix", 10)]),
    ]:
        rng = random.Random(seed)
        vocab = EVAL_VOCAB if split == "eval" else TRAIN_VOCAB
        eval_mode = split == "eval"
        items = []
        subtypes = ["diagnosis", "med_receipt", "tax_invoice", "contract"]
        for lang, n in counts:
            for k in range(n):
                items.append(render_med_legal_doc(rng, vocab, eval_mode, lang, subtypes[k % len(subtypes)]))
        emit_dataset(zr / "out" / f"biz_med_legal_{split}", f"bizmed_{split}", items)

    # 3. Ranked Industrial Drawings (train: 90, eval: 36)
    for split, seed, per_dom in [("train", 3013, 30), ("eval", 9093, 12)]:
        rng = random.Random(seed)
        vocab = EVAL_VOCAB if split == "eval" else TRAIN_VOCAB
        eval_mode = split == "eval"
        items = []
        langs = ["ko", "en", "mix"]
        for dom in ("building_mep", "electrical", "fire_safety"):
            for k in range(per_dom):
                items.append(render_ranked_industrial_drawing(rng, vocab, eval_mode, dom, langs[k % 3]))
        emit_dataset(zr / "out" / f"ind_v3_{split}", f"indv3_{split}", items)

    # 4. Hard-mined train-only symbols
    gen_symbols_aug_v3(br, zr / "out" / "distill" / "symbols_aug_v3", random.Random(777))


if __name__ == "__main__":
    main()
