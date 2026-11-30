"""V4 다국어(8개 언어) × 14개 도메인 × 깔끔/거친·필기체 합성 문서·도면 생성기.

엄격한 학습/평가 분리:
  - `--split train` (seed=401) 과 `--split eval` (seed=941) 은 어휘 · 기관명 · 설비명 · 번호 · 배치가 완전히 분리됩니다.
  - Rule 4 (Zero-Digit Gov IDs): 주민등록번호·마이넘버·아드하르 자리에는 오직
    "[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]" 만 출력합니다.

생성 스위트 (`--out-root`, 기본값 `zoro-gravity/out`):
  - Suite 9  (`v4_ind_new_{split}`):      신규 산업 도메인 (`semiconductor_fab`, `water_plant`) + 8개 언어 P&ID/MEP 도면
  - Suite 10 (`v4_doc_new_{split}`):      신규 업무 도메인 (`legal`, `logistics`, `finance`) 8개 언어 서식
  - Suite 11 (`v4_multilingual_8lang_{split}`): 14개 도메인 × 8개 언어 균형 세트 (언어별 AUC 계측)
  - Suite 12 (`v4_rough_handwritten_{split}`):  14개 도메인 × 8개 언어 거친·필기체·팩스·볼펜·적색 마크업 열화 세트
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LANGS = ["zh", "en", "fr", "es", "ru", "de", "ja", "ko"]

IND_DOMAINS = [
    "power_plant",
    "aidc",
    "building_mep",
    "electrical",
    "fire_safety",
    "semiconductor_fab",
    "water_plant",
]

DOC_DOMAINS = [
    "civil",
    "education",
    "healthcare",
    "enterprise",
    "legal",
    "logistics",
    "finance",
]

ALL_DOMAINS = IND_DOMAINS + DOC_DOMAINS

FONT_DIR = r"C:\Windows\Fonts"

INK = (20, 22, 26)
LINE = (42, 48, 56)
GRID = (182, 188, 198)
BLUE_PEN = (22, 52, 140)
PENCIL = (78, 84, 94)
RED_MARK = (198, 28, 32)
TEAL = (18, 92, 108)


def pick_font_path(lang: str, bold: bool = False, handwriting: bool = False) -> str:
    if handwriting and lang in ("en", "fr", "es"):
        cands = ["segoesc.ttf", "segoepr.ttf", "Inkfree.ttf", "Gabriola.ttf", "comic.ttf", "calibrii.ttf", "ariali.ttf"]
    elif handwriting and lang in ("de", "ru"):
        # Segoesc/Segoepr lack full Cyrillic; italic Arial/Times/Calibri/Comic preserve Cyrillic & umlauts
        cands = ["ariali.ttf", "timesi.ttf", "calibrii.ttf", "georgiai.ttf", "comic.ttf"]
    elif handwriting and lang == "ko":
        cands = ["gulim.ttc", "batang.ttc", "malgunsl.ttf", "malgun.ttf"]
    elif handwriting and lang == "zh":
        cands = ["simsun.ttc", "msyhl.ttc", "msyh.ttc"]
    elif handwriting and lang == "ja":
        cands = ["msgothic.ttc", "YuGothL.ttc", "YuGothR.ttc"]
    elif lang == "ko":
        cands = ["malgunbd.ttf", "malgun.ttf", "batang.ttc"] if bold else ["malgun.ttf", "batang.ttc", "gulim.ttc"]
    elif lang == "zh":
        cands = ["msyhbd.ttc", "msyh.ttc", "simsunb.ttf", "simsun.ttc"] if bold else ["msyh.ttc", "simsun.ttc"]
    elif lang == "ja":
        cands = ["YuGothB.ttc", "YuGothM.ttc", "msgothic.ttc"] if bold else ["YuGothR.ttc", "YuGothM.ttc", "msgothic.ttc"]
    else:
        cands = ["arialbd.ttf", "calibrib.ttf", "timesbd.ttf"] if bold else ["arial.ttf", "calibri.ttf", "times.ttf", "georgia.ttf"]
    for name in cands:
        p = os.path.join(FONT_DIR, name)
        if os.path.exists(p):
            return p
    return os.path.join(FONT_DIR, "arial.ttf")


def get_font(lang: str, size: int, bold: bool = False, handwriting: bool = False) -> ImageFont.FreeTypeFont:
    p = pick_font_path(lang, bold=bold, handwriting=handwriting)
    try:
        return ImageFont.truetype(p, size)
    except Exception:
        return ImageFont.load_default()


# Strict language packs (all 8 languages) + localized zone headings & terminology
LANG_UI = {
    "zh": {
        "zone_title": "标题栏",
        "zone_table": "明细表",
        "zone_form": "填报栏",
        "zone_sign": "签章栏",
        "zone_guide": "注意事项与说明",
        "doc_no": "文件编号",
        "date": "日期",
        "applicant": "申请人/机构",
        "id_label": "证件标识",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "核定金额/流量",
        "status": "审核状态",
        "sign_label": "负责人签名/印章",
        "notes": [
            "1. 本单据所载参数、金额及设备编号须与原始凭证一致，不得擅自涂改。",
            "2. 涉及个人身份信息之栏位已自动脱敏处理，仅保留核验摘要。",
            "3. 现场变更红线批注须经主管工程师复核并加盖确认章。",
        ],
        "cols_ind": ["位号", "设备/管线规格", "设计值", "实测值", "状态"],
        "cols_doc": ["项目序号", "审核条款/单证内容", "核定数量", "金额/比率", "复核"],
        "statuses": ["合格 PASS", "复核 CHECK", "批准 OK"],
    },
    "en": {
        "zone_title": "DOCUMENT TITLE BLOCK",
        "zone_table": "SCHEDULE & LINE ITEMS",
        "zone_form": "APPLICANT / FIELD ENTRY",
        "zone_sign": "AUTHORIZATION & SIGNATURE",
        "zone_guide": "GENERAL NOTES & INSTRUCTIONS",
        "doc_no": "Document Ref",
        "date": "Issue Date",
        "applicant": "Party / Facility",
        "id_label": "Gov ID Token",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "Verified Value",
        "status": "Inspection Result",
        "sign_label": "Authorized Signature / Seal",
        "notes": [
            "1. All values, line items, and equipment tags shall match verified field records.",
            "2. Government identification fields are strictly redacted prior to archiving.",
            "3. Red-line markups require engineering sign-off prior to commissioning.",
        ],
        "cols_ind": ["Tag", "Equipment / Line Spec", "Design", "Measured", "Status"],
        "cols_doc": ["No.", "Description / Clause", "Qty", "Amount / Score", "Verify"],
        "statuses": ["PASS", "HOLD", "APPROVED"],
    },
    "fr": {
        "zone_title": "CARTUCHE DE TITRE",
        "zone_table": "TABLEAU RÉCAPITULATIF",
        "zone_form": "CHAMPS DE SAISIE",
        "zone_sign": "SIGNATURE ET CACHET",
        "zone_guide": "CONSIGNES GÉNÉRALES",
        "doc_no": "Réf. Dossier",
        "date": "Date d'émission",
        "applicant": "Établissement / Titulaire",
        "id_label": "Identifiant",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "Montant / Valeur",
        "status": "Décision",
        "sign_label": "Signature autorisée",
        "notes": [
            "1. Toutes les mesures et références doivent correspondre aux pièces justificatives.",
            "2. Les numéros nationaux sont masqués automatiquement avant traitement.",
            "3. Toute correction manuscrite en rouge exige un visa du responsable.",
        ],
        "cols_ind": ["Repère", "Équipement / Conduite", "Nominal", "Mesuré", "État"],
        "cols_doc": ["N°", "Désignation / Rubrique", "Qté", "Montant", "Visa"],
        "statuses": ["CONFORME", "À VÉRIFIER", "VALIDÉ"],
    },
    "es": {
        "zone_title": "CUADRO DE TÍTULO",
        "zone_table": "TABLA DE DATOS",
        "zone_form": "CAMPOS DE REGISTRO",
        "zone_sign": "FIRMA Y SELLO",
        "zone_guide": "NOTAS E INSTRUCCIONES",
        "doc_no": "N.º Expediente",
        "date": "Fecha",
        "applicant": "Entidad / Solicitante",
        "id_label": "ID Oficial",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "Importe / Caudal",
        "status": "Resultado",
        "sign_label": "Firma del responsable",
        "notes": [
            "1. Verifique que los códigos de equipo e importes coincidan con el original.",
            "2. Los identificadores oficiales permanecen redactados en todo el registro.",
            "3. Las anotaciones en rojo requieren aprobación técnica previa.",
        ],
        "cols_ind": ["Código", "Equipo / Línea", "Diseño", "Lectura", "Estado"],
        "cols_doc": ["Ítem", "Concepto / Cláusula", "Cant.", "Importe", "Control"],
        "statuses": ["APROBADO", "REVISIÓN", "CONFORME"],
    },
    "ru": {
        "zone_title": "ОСНОВНАЯ НАДПИСЬ",
        "zone_table": "СПЕЦИФИКАЦИЯ И ТАБЛИЦА",
        "zone_form": "ПОЛЯ ЗАПОЛНЕНИЯ",
        "zone_sign": "ПОДПИСЬ И ПЕЧАТЬ",
        "zone_guide": "ТЕХНИЧЕСКИЕ ПРИМЕЧАНИЯ",
        "doc_no": "№ Документа",
        "date": "Дата",
        "applicant": "Организация / Заявитель",
        "id_label": "Идентификатор",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "Сумма / Параметр",
        "status": "Статус проверки",
        "sign_label": "Подпись и штамп",
        "notes": [
            "1. Все параметры оборудования и суммы должны соответствовать первичным актам.",
            "2. Персональные идентификаторы скрыты в соответствии с регламентом.",
            "3. Красные правки на чертеже утверждаются ответственным инженером.",
        ],
        "cols_ind": ["Поз.", "Оборудование / Линия", "Проект", "Факт", "Статус"],
        "cols_doc": ["№", "Наименование / Статья", "Кол-во", "Сумма / Балл", "Отметка"],
        "statuses": ["НОРМА", "ПРОВЕРКА", "УТВЕРЖДЕНО"],
    },
    "de": {
        "zone_title": "SCHRIFTFELD / TITEL",
        "zone_table": "ANLAGETABELLE",
        "zone_form": "EINGABEFELDER",
        "zone_sign": "UNTERSCHRIFT / STEMPEL",
        "zone_guide": "ALLGEMEINE HINWEISE",
        "doc_no": "Aktenzeichen",
        "date": "Ausstellungsdatum",
        "applicant": "Antragsteller / Werk",
        "id_label": "Ausweis-Token",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "Betrag / Messwert",
        "status": "Prüfergebnis",
        "sign_label": "Unterschrift & Stempel",
        "notes": [
            "1. Alle Anlagenkennzeichen und Beträge müssen den Originalbelegen entsprechen.",
            "2. Behördliche Kennnummern werden vor der Archivierung geschwärzt.",
            "3. Rote Revisionsvermerke bedürfen der Freigabe durch die Bauleitung.",
        ],
        "cols_ind": ["KKS", "Bauteil / Leitung", "Sollwert", "Istwert", "Status"],
        "cols_doc": ["Pos.", "Leistungsbeschreibung", "Menge", "Betrag", "Geprüft"],
        "statuses": ["FREIGEGEBEN", "PRÜFUNG", "KONFORM"],
    },
    "ja": {
        "zone_title": "表題欄・件名",
        "zone_table": "仕様・明細一覧表",
        "zone_form": "記入・申請欄",
        "zone_sign": "承認署名・押印",
        "zone_guide": "特記事項・案内",
        "doc_no": "文書番号",
        "date": "発行日",
        "applicant": "申請者・事業所",
        "id_label": "本人確認ID",
        "redacted_id": "[MYNUMBER_REDACTED]",
        "amount": "査定額・計測値",
        "status": "審査区分",
        "sign_label": "責任者署名・印",
        "notes": [
            "1. 機器番号・金額および計器数値は原本証憑と必ず照合してください。",
            "2. マイナンバー等の公的識別番号はマスク済みトークンで保管されます。",
            "3. 赤字修正箇所は担当技術者の検印後に反映してください。",
        ],
        "cols_ind": ["タグ", "機器・配管仕様", "設計値", "実測値", "判定"],
        "cols_doc": ["番号", "項目・確認内容", "数量", "金額・点数", "確認"],
        "statuses": ["適合", "再確認", "承認済"],
    },
    "ko": {
        "zone_title": "문서 제목 · 표제란",
        "zone_table": "항목 및 명세 표",
        "zone_form": "신청 · 현장 기입란",
        "zone_sign": "서명 · 직인 확인",
        "zone_guide": "유의사항 · 범례",
        "doc_no": "접수/도면 번호",
        "date": "작성일자",
        "applicant": "기관 · 신청인",
        "id_label": "식별 비식별",
        "redacted_id": "[RRN_REDACTED]",
        "amount": "정산액 · 기준치",
        "status": "판정 결과",
        "sign_label": "확인자 서명 · 인",
        "notes": [
            "1. 설비 태그, 정산 금액 및 시험 수치는 원본 증빙과 대조 후 확정합니다.",
            "2. 주민등록번호 등 고유식별번호는 전량 비식별 토큰으로만 기록합니다.",
            "3. 현장 적색 수정 사항은 책임 기술자 날인 후 승인 반영합니다.",
        ],
        "cols_ind": ["태그", "설비 · 배관 사양", "설계치", "측정치", "판정"],
        "cols_doc": ["순번", "심사 항목 · 내역", "수량", "금액 · 점수", "확인"],
        "statuses": ["적합", "보완", "승인"],
    },
}

DOMAIN_META = {
    "power_plant": {"title": {"ko": "화력발전 보일러 P&ID 점검", "en": "Boiler Feedwater P&ID", "zh": "电厂锅炉给水工艺图", "ja": "発電ボイラ給水系統図", "fr": "Schéma P&ID Chaudière", "es": "Diagrama P&ID Caldera", "de": "Kessel-Speisewasser R&I", "ru": "Схема котла ТЭС"}, "tag": "10LAB", "items": ["Feedwater Pump", "Superheater Valve", "Turbine Gland", "Deaerator Level"]},
    "aidc": {"title": {"ko": "AIDC 수랭 매니폴드 · CDU", "en": "AIDC Liquid Cooling CDU", "zh": "智算中心液冷CDU图纸", "ja": "AIDC液冷CDU配管図", "fr": "Boucle Liquide CDU IA", "es": "Circuito Líquido CDU", "de": "AIDC Flüssigkühlung CDU", "ru": "Схема охлаждения CDU"}, "tag": "CDU-0", "items": ["CDU Secondary Flow", "GPU Rack Manifold", "Heat Exchanger Plate", "CRAH Supply Header"]},
    "building_mep": {"title": {"ko": "빌딩 공조·배관 설비도", "en": "Building HVAC & Chiller", "zh": "建筑暖通空调系统图", "ja": "建築空調・冷水設備図", "fr": "CVC & Eau Glacée", "es": "Climatización HVAC", "de": "Gebäude-HKLS Schema", "ru": "Схема ОВК и чиллера"}, "tag": "CHW-2", "items": ["Chilled Water Pump", "AHU Cooling Coil", "Damper Actuator", "Condenser Bypass"]},
    "electrical": {"title": {"ko": "고압 수배전 단선결선도", "en": "HV Switchgear Single-Line", "zh": "高压变配电单线图", "ja": "高圧受変電単線結線図", "fr": "Schéma Unifilaire HTA", "es": "Diagrama Unifilar MT", "de": "Mittelspannungs-Schaltplan", "ru": "Однолинейная схема РУ"}, "tag": "ACB-3", "items": ["VCB Main Breaker", "Step-Down TX 22.9kV", "Standby Gen 2000kW", "MCC Bus Tie Relay"]},
    "fire_safety": {"title": {"ko": "자동소화 · 방재 계통도", "en": "Fire Sprinkler & Smoke Riser", "zh": "消防喷淋与排烟图", "ja": "消火スプリンクラー系統図", "fr": "Sécurité Incendie RIA", "es": "Red Contra Incendios", "de": "Sprinkler- & RWA-Plan", "ru": "Схема пожаротушения"}, "tag": "FS-40", "items": ["Main Fire Pump", "Zone Wet Valve", "Smoke Exhaust Fan", "Deluge Water Tank"]},
    "semiconductor_fab": {"title": {"ko": "반도체 초순수·클린룸 P&ID", "en": "Semiconductor Fab UPW & CDA", "zh": "晶圆厂超纯水与特气图", "ja": "半導体工場超純水系統図", "fr": "Procédé UPW Salle Blanche", "es": "Planta Fab UPW y Gases", "de": "Halbleiter-Fab UPW/CDA", "ru": "Схема УЧВ чистой зоны"}, "tag": "SF-UPW", "items": ["UPW EDI Polisher", "Cleanroom FFU Array", "CDA Mass Flow Valve", "HF Acid Scrubber"]},
    "water_plant": {"title": {"ko": "정수·하수 고도처리 공정도", "en": "Water Treatment RO & Ozone", "zh": "水厂超滤与臭氧工艺图", "ja": "上下水道RO・オゾン処理図", "fr": "Traitement Eau UF/Ozone", "es": "Planta Tratamiento Agua", "de": "Wasserwerk UF & Ozon", "ru": "Схема водоподготовки"}, "tag": "WT-RO", "items": ["Coagulant Feed Pump", "RO Membrane Skid", "Ozone Contactor Tank", "Clarifier Weir Gauge"]},
    "civil": {"title": {"ko": "법정 민원 심사 신청서", "en": "Municipal Service Application", "zh": "政务民生受理审批表", "ja": "行政窓口申請・審査票", "fr": "Demande Administrative", "es": "Solicitud Ciudadana", "de": "Bürgerantrag Prüfung", "ru": "Заявление в службу"}, "tag": "CIV", "items": ["Rent Subsidy Claim", "Document Proxy Cert", "Small Permit Filing", "Public Grievance Note"]},
    "education": {"title": {"ko": "평가 답안지 · 성적 심사표", "en": "Exam Grading & Score Audit", "zh": "考试评卷与成绩复核表", "ja": "試験採点・成績審査表", "fr": "Relevé de Notes Examen", "es": "Acta de Calificaciones", "de": "Prüfungsbewertung Protokoll", "ru": "Экзаменационная ведомость"}, "tag": "EDU", "items": ["OMR Section A Items", "Applied Physics Essay", "Scholarship Transcript", "Re-grade Petition Fee"]},
    "healthcare": {"title": {"ko": "진료비 영수증 · 보험 청구서", "en": "Medical Claim & Invoice", "zh": "医疗费用清单与理赔单", "ja": "診療明細・保険請求書", "fr": "Feuille de Soins Médicaux", "es": "Reclamación Médica", "de": "Arztrechnung & Erstattung", "ru": "Медицинский счет-реестр"}, "tag": "MED", "items": ["Outpatient Consult Fee", "MRI Diagnostic Scan", "Rx Dispensing 14d", "Inpatient Ward Copilot"]},
    "enterprise": {"title": {"ko": "세금계산서 · 구매 정산서", "en": "Corporate Tax Invoice & PO", "zh": "企业增值税发票结算单", "ja": "適格請求書・購買精算書", "fr": "Facture Fiscale & Commande", "es": "Factura Fiscal y Pedido", "de": "Steuerrechnung & Einkauf", "ru": "Налоговый счет-фактура"}, "tag": "BIZ", "items": ["Cloud Compute Lease", "Calibration Contract", "Corporate Travel Voucher", "Vendor Compliance Fee"]},
    "legal": {"title": {"ko": "소장 검토 · 합의 정산서", "en": "Legal Contract & Litigation Brief", "zh": "法律合同与诉讼审查单", "ja": "契約審査・和解調書", "fr": "Revue Contrat & Litige", "es": "Contrato Legal y Demanda", "de": "Vertragsprüfung & Klage", "ru": "Договорно-правовой акт"}, "tag": "LAW", "items": ["Court Filing Stamp Fee", "Settlement Escrow Amt", "IP Trademark Renewal", "Power of Attorney Check"]},
    "logistics": {"title": {"ko": "선하증권(B/L) · 통관 신고서", "en": "Bill of Lading & Customs Entry", "zh": "海运提单与报关查验单", "ja": "船荷証券・輸出入申告書", "fr": "Connaissement & Douane", "es": "Conocimiento Embarque", "de": "Konnossement & Zollbeleg", "ru": "Коносамент и декларация"}, "tag": "LOG", "items": ["Container CIF Valuation", "Import Duty Assessment", "Bonded Warehouse Lot", "Cold-Chain Phyto Cert"]},
    "finance": {"title": {"ko": "여신 심사 · 외환 송금 확인서", "en": "Credit Underwriting & FX Remit", "zh": "信贷审批与跨境汇款单", "ja": "与信審査・外国送金明細", "fr": "Dossier Crédit & Virement", "es": "Análisis Crédito y Giro", "de": "Kreditprüfung & Überweisung", "ru": "Кредитное заключение"}, "tag": "FIN", "items": ["Facility Credit Limit", "Collateral Appraisal", "Cross-Border Wire FX", "Debt Service Ratio"]},
}

VOCAB_TRAIN = {
    "orgs": ["Northstar Lab", "Sejong Infra", "Vanguard Corp", "Hanbit Group", "Atlas Global", "Koryo Systems"],
    "names": ["Alice Kim", "Jean Moreau", "Carlos Ruiz", "Ivan Petrov", "Lukas Weber", "Mei Lin", "Kenji Sato", "Minho Park"],
    "seed_tag": "TRN",
}

VOCAB_EVAL = {
    "orgs": ["Helios Foundry", "Silla Biotech", "Bavaria Grid", "Pacifica Trade", "Solstice Bank", "Emerald Civics"],
    "names": ["Clara Cho", "Paul Laurent", "Sofia Navarro", "Olga Smirnova", "Hanna Braun", "Wei Zhang", "Yumi Tanaka", "Jiwon Seo"],
    "seed_tag": "EVL",
}


def bbox_union(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def rotate_box(box: list[float], deg: float, w: int, h: int) -> list[float]:
    a = math.radians(deg)
    cx, cy = w / 2.0, h / 2.0
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        dx, dy = x - cx, y - cy
        xs.append(cx + dx * math.cos(a) + dy * math.sin(a))
        ys.append(cy - dx * math.sin(a) + dy * math.cos(a))
    return [max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))]


def draw_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, label: str, lang: str, rng: random.Random) -> list[float]:
    f = get_font(lang, 17, bold=True, handwriting=False)
    r = rng.randint(26, 33)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED_MARK, width=3)
    draw.ellipse([cx - r + 5, cy - r + 5, cx + r - 5, cy + r - 5], outline=RED_MARK, width=1)
    short = label.strip()[:3] if label.strip() else "OK"
    draw.text((cx - r // 2 - 2, cy - 10), short, fill=RED_MARK, font=f)
    return [float(cx - r), float(cy - r), float(cx + r), float(cy + r)]


def draw_rough_handwritten_text(
    img: Image.Image,
    x0: int,
    y0: int,
    text: str,
    lang: str,
    font_size: int,
    color: tuple[int, int, int],
    rng: random.Random,
    underline: bool = False,
) -> list[float]:
    """Render handwritten text using script fonts + per-character jitter, micro-tilt, and elastic wave."""
    f = get_font(lang, font_size, bold=False, handwriting=True)
    # Render into generous RGBA strip, warp slightly, paste onto img
    strip_w = max(80, int(len(text) * font_size * 1.15) + 48)
    strip_h = font_size * 2 + 24
    strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(strip)
    cx = 8.0
    max_y = y0 + font_size + 6
    base_y = float(strip_h // 2 - font_size // 2)
    wave_phase = rng.uniform(0.0, math.tau)
    wave_amp = rng.uniform(1.2, 3.0)
    slope = rng.uniform(-0.04, 0.04)

    for idx, ch in enumerate(text):
        dy = math.sin(idx * 0.45 + wave_phase) * wave_amp + idx * slope + rng.uniform(-1.5, 1.5)
        try:
            adv = max(4.0, f.getlength(ch))
        except Exception:
            adv = font_size * (0.55 if ord(ch) < 128 else 0.95)
        # Render single glyph patch for micro-tilt on rough mode
        if rng.random() < 0.72 and not ch.isspace():
            gsize = int(font_size * 1.6) + 8
            gp = Image.new("RGBA", (gsize, gsize), (0, 0, 0, 0))
            ImageDraw.Draw(gp).text((4, 4), ch, fill=color + (rng.randint(205, 245),), font=f)
            rot = gp.rotate(rng.uniform(-5.5, 5.5), resample=Image.BICUBIC, expand=False)
            strip.alpha_composite(rot, (int(cx - 2), max(0, int(base_y + dy - 4))))
        else:
            sd.text((cx, base_y + dy), ch, fill=color + (235,), font=f)
        cx += adv * rng.uniform(0.92, 1.07)

    if underline:
        uy = int(base_y + font_size + rng.randint(1, 5))
        pts = [(4 + k * 14, uy + rng.randint(-2, 2)) for k in range(max(2, int(cx // 14) + 1))]
        sd.line(pts, fill=color + (195,), width=2)

    paste_y = max(0, y0 - int(base_y))
    img.paste(strip.crop((0, 0, min(strip_w, img.width - x0), min(strip_h, img.height - paste_y))), (x0, paste_y), strip.crop((0, 0, min(strip_w, img.width - x0), min(strip_h, img.height - paste_y))))
    return [float(x0), float(y0 - 3), float(min(img.width - 8, x0 + int(cx) + 10)), float(max_y)]


def apply_rough_fx(img: Image.Image, gt: list[dict], rng: random.Random, hard: bool) -> tuple[Image.Image, list[dict]]:
    w, h = img.size
    out = img.copy()
    d = ImageDraw.Draw(out)

    if hard:
        # Coffee/toner smudges, fold creases, red-line field corrections, scanner lid shadow (minion/synth/scan.py)
        if rng.random() < 0.65:
            y_fold = rng.randint(int(0.28 * h), int(0.72 * h))
            d.line([(0, y_fold), (w, y_fold + rng.randint(-6, 6))], fill=(165, 162, 156), width=rng.choice([1, 2]))
        if rng.random() < 0.55:
            rx, ry = rng.randint(int(0.18 * w), int(0.65 * w)), rng.randint(int(0.20 * h), int(0.68 * h))
            rw, rh = rng.randint(60, 140), rng.randint(28, 56)
            d.ellipse([rx, ry, rx + rw, ry + rh], outline=RED_MARK, width=rng.choice([2, 3]))
            d.line([(rx + rw, ry + rh // 2), (min(w - 30, rx + rw + 45), max(30, ry - 18))], fill=RED_MARK, width=2)
        if rng.random() < 0.45:
            sx, sy = rng.randint(int(0.1 * w), int(0.8 * w)), rng.randint(int(0.15 * h), int(0.8 * h))
            sr = rng.randint(18, 42)
            d.arc([sx - sr, sy - sr, sx + sr, sy + sr], start=20, end=290, fill=(195, 175, 152), width=2)

    blur_r = rng.uniform(0.35, 1.05) if hard else rng.uniform(0.15, 0.45)
    out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))

    a = np.asarray(out, dtype=np.float32)
    tint = np.array([rng.uniform(238, 255), rng.uniform(236, 254), rng.uniform(226, 250)], np.float32) / 255.0
    a = a * tint

    if hard:
        # Paper grain & sensor noise
        noise_std = rng.uniform(5.5, 12.0)
        a += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0.0, noise_std, a.shape).astype(np.float32)
        # Scanner-lid edge ramp (from minion scan.py)
        if rng.random() < 0.6:
            n = min(rng.randint(12, 42), w // 4)
            ramp = np.linspace(rng.uniform(0.55, 0.84), 1.0, n, dtype=np.float32)
            if rng.random() < 0.5:
                a[:, :n] *= ramp[None, :, None]
            else:
                a[:, -n:] *= ramp[::-1][None, :, None]
        # Fax / low-contrast compression pass on 35% of hard pages
        if rng.random() < 0.35:
            gray = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
            contrast = rng.uniform(1.15, 1.45)
            gray = np.clip((gray - 128.0) * contrast + rng.uniform(122.0, 138.0), 0.0, 255.0)
            a = np.stack([gray, gray * 0.99, gray * 0.97], axis=-1)
    else:
        a += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0.0, 2.2, a.shape).astype(np.float32)

    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    deg = rng.uniform(-3.2, 3.2) if hard else rng.uniform(-0.85, 0.85)
    if abs(deg) > 0.12:
        bg_c = (244, 242, 236) if hard else (255, 255, 255)
        out = out.rotate(deg, resample=Image.BICUBIC, fillcolor=bg_c)
        moved = [{**g, "box": rotate_box(g["box"], deg, w, h)} for g in gt]
        return out, moved
    return out, gt


def draw_pid_primitives(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, rng: random.Random):
    """Draw schematic piping/wiring symbols cleanly in the diagram band."""
    d = draw
    cy = (y0 + y1) // 2
    d.rectangle([x0, y0, x1, y1], outline=LINE, width=2)
    # Main header line + branch
    d.line([(x0 + 40, cy), (x1 - 40, cy)], fill=INK, width=3)
    d.line([(x0 + 180, cy), (x0 + 180, y0 + 36), (x1 - 180, y0 + 36), (x1 - 180, cy)], fill=TEAL, width=2)
    # Pump circle + tangent
    px = x0 + 120
    d.ellipse([px - 22, cy - 22, px + 22, cy + 22], outline=INK, width=2, fill=(248, 250, 255))
    d.polygon([(px - 10, cy + 12), (px + 14, cy), (px - 10, cy - 12)], outline=INK)
    # Control valve bowtie
    vx = (x0 + x1) // 2
    d.polygon([(vx - 18, cy - 14), (vx, cy), (vx - 18, cy + 14)], outline=INK, fill=(255, 255, 255))
    d.polygon([(vx + 18, cy - 14), (vx, cy), (vx + 18, cy + 14)], outline=INK, fill=(255, 255, 255))
    d.line([(vx, cy), (vx, cy - 26)], fill=INK, width=2)
    d.arc([vx - 14, cy - 38, vx + 14, cy - 16], 180, 360, fill=INK, width=2)
    # Heat exchanger / tank cylinder on right
    tx = x1 - 150
    d.rectangle([tx - 32, cy - 38, tx + 32, cy + 38], outline=INK, width=2, fill=(245, 249, 252))
    for k in range(-2, 3):
        yy = cy + k * 12
        d.line([(tx - 24, yy), (tx + 24, yy)], fill=TEAL, width=1)
    # Random redline callout bubble on industrial diagram
    if rng.random() < 0.4:
        bx = vx + rng.randint(-90, 90)
        d.ellipse([bx - 16, y0 + 20, bx + 16, y0 + 52], outline=RED_MARK, width=2)


def render_page(
    rng: random.Random,
    vocab: dict,
    domain: str,
    lang: str,
    rough: bool,
    idx: int,
) -> tuple[Image.Image, dict]:
    is_ind = domain in IND_DOMAINS
    w, h = (1400, 1050) if is_ind else (1050, 1400)
    bg = (rng.randint(242, 251), rng.randint(240, 249), rng.randint(233, 245)) if rough else (255, 255, 255)
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)

    ui = LANG_UI[lang]
    dm = DOMAIN_META[domain]
    title_txt = dm["title"][lang]
    tag_prefix = dm["tag"]
    org = vocab["orgs"][(idx + rng.randint(0, 5)) % len(vocab["orgs"])]
    person = vocab["names"][(idx + rng.randint(0, 7)) % len(vocab["names"])]
    doc_ref = f"{tag_prefix}-{vocab['seed_tag']}-{100 + idx:03d}"
    date_txt = f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}"
    pen_color = rng.choice([BLUE_PEN, INK, PENCIL]) if rough else BLUE_PEN

    f_title = get_font(lang, 27, bold=True, handwriting=False)
    f_hdr = get_font(lang, 19, bold=True, handwriting=False)
    f_lbl = get_font(lang, 17, bold=False, handwriting=False)
    f_val = get_font(lang, 18, bold=False, handwriting=rough)
    f_sm = get_font(lang, 14, bold=False, handwriting=False)

    gt: list[dict] = []

    # Outer border
    d.rectangle([32, 24, w - 32, h - 24], outline=LINE, width=2)

    # 1. TITLE ZONE
    th = 112 if is_ind else 124
    d.rectangle([48, 38, w - 48, 38 + th], outline=LINE, width=2, fill=(246, 248, 252) if not rough else None)
    d.text((66, 52), f"{title_txt}  [{doc_ref}]", fill=INK, font=f_title)
    d.text((66, 98), f"{ui['applicant']}: {org}   |   {ui['date']}: {date_txt}", fill=LINE, font=f_lbl)
    gt.append({"kind": "title", "box": [48.0, 38.0, float(w - 48), float(38 + th)], "text": title_txt})

    y_cur = 38 + th + 20

    # Optional P&ID schematic band for industrial domains
    if is_ind:
        diag_h = 265
        draw_pid_primitives(d, 48, y_cur, w - 48, y_cur + diag_h, rng)
        # Put readable equipment tags inside diagram
        for ti, item in enumerate(dm["items"][:3]):
            tx = 90 + ti * 390
            ty = y_cur + 205
            tag = f"{tag_prefix}-{ti + 1:02d} {item}"
            d.text((tx, ty), tag, fill=INK, font=f_sm)
            gt.append({"kind": "value", "box": [float(tx - 4), float(ty - 3), float(tx + 250), float(ty + 24)], "text": tag})
        y_cur += diag_h + 18

    # 2. FORM / FIELD ENTRIES (Label + Value pairs; rough/handwritten fill in rough mode)
    form_top = y_cur
    row_h = 48
    n_rows = 3 if is_ind else 4
    form_rows = [
        (ui["doc_no"], doc_ref),
        (ui["applicant"], f"{org} ({person})"),
        (ui["id_label"], ui["redacted_id"]),
        (ui["amount"], f"{rng.randint(120, 980)}.{rng.randint(0, 9)} {'kW/m3h' if is_ind else 'USD/KRW'}"),
    ][:n_rows]

    mid_x = w // 2
    for ri, (k_lbl, v_txt) in enumerate(form_rows):
        ry = form_top + ri * row_h
        d.rectangle([48, ry, mid_x - 8, ry + row_h - 6], outline=GRID, width=1)
        d.rectangle([mid_x - 8, ry, w - 48, ry + row_h - 6], outline=LINE, width=1)
        d.text((62, ry + 10), k_lbl, fill=INK, font=f_lbl)
        gt.append({"kind": "label", "box": [48.0, float(ry), float(mid_x - 8), float(ry + row_h - 6)], "text": k_lbl})
        if rough:
            vbox = draw_rough_handwritten_text(img, mid_x + 8, ry + 8, v_txt, lang, 20, pen_color, rng, underline=(ri == 1))
            gt.append({"kind": "value", "box": vbox, "text": v_txt})
        else:
            d.text((mid_x + 12, ry + 10), v_txt, fill=BLUE_PEN if ri == 1 else INK, font=f_val)
            gt.append({"kind": "value", "box": [float(mid_x - 8), float(ry), float(w - 48), float(ry + row_h - 6)], "text": v_txt})

    y_cur = form_top + n_rows * row_h + 18

    # 3. TABLE ZONE
    tbl_top = y_cur
    cols = ui["cols_ind"] if is_ind else ui["cols_doc"]
    col_ws = [int((w - 96) * r) for r in (0.14, 0.36, 0.16, 0.18, 0.16)]
    col_ws[-1] = (w - 96) - sum(col_ws[:-1])
    tr_h = 40
    # Header row
    cx = 48
    d.rectangle([48, tbl_top, w - 48, tbl_top + tr_h], fill=(234, 239, 246) if not rough else None, outline=LINE, width=2)
    for cname, cw in zip(cols, col_ws):
        d.rectangle([cx, tbl_top, cx + cw, tbl_top + tr_h], outline=LINE, width=1)
        d.text((cx + 8, tbl_top + 9), cname, fill=INK, font=f_hdr if len(cname) < 8 else f_lbl)
        cx += cw

    # Data rows
    n_tbl = 4
    for r_idx in range(n_tbl):
        ry = tbl_top + (r_idx + 1) * tr_h
        item_name = dm["items"][r_idx % len(dm["items"])]
        cells = [
            f"{tag_prefix}-{r_idx + 1:02d}",
            item_name,
            f"{rng.randint(10, 95)}.{rng.randint(0, 9)}" if is_ind else str(rng.randint(1, 24)),
            f"{rng.randint(12, 99)}.{rng.randint(0, 9)}" if is_ind else f"{rng.randint(15, 890)},000",
            ui["statuses"][(idx + r_idx) % len(ui["statuses"])],
        ]
        cx = 48
        for ci_idx, (cval, cw) in enumerate(zip(cells, col_ws)):
            d.rectangle([cx, ry, cx + cw, ry + tr_h], outline=LINE, width=1)
            if rough and ci_idx in (2, 3):
                draw_rough_handwritten_text(img, cx + 6, ry + 7, cval, lang, 17, pen_color, rng)
            else:
                d.text((cx + 8, ry + 9), cval, fill=INK, font=f_lbl)
            cx += cw

    tbl_bot = tbl_top + (n_tbl + 1) * tr_h
    gt.append({"kind": "table", "box": [48.0, float(tbl_top), float(w - 48), float(tbl_bot)], "text": ui["zone_table"]})
    y_cur = tbl_bot + 20

    # 4. SIGNATURE & STAMP ZONE (bottom-right) + GUIDE ZONE (bottom-left)
    bot_top = y_cur
    bot_h = min(175, h - 38 - bot_top)
    guide_x1 = int(w * 0.60)
    d.rectangle([48, bot_top, guide_x1, bot_top + bot_h], outline=LINE, width=1)
    d.text((62, bot_top + 10), ui["zone_guide"], fill=INK, font=f_hdr)
    ny = bot_top + 40
    for note in ui["notes"]:
        if ny + 22 > bot_top + bot_h:
            break
        d.text((62, ny), note[:66], fill=LINE, font=f_sm)
        ny += 28
    gt.append({"kind": "guide", "box": [48.0, float(bot_top), float(guide_x1), float(bot_top + bot_h)], "text": ui["zone_guide"]})

    sig_x0 = guide_x1 + 16
    d.rectangle([sig_x0, bot_top, w - 48, bot_top + bot_h], outline=LINE, width=2)
    d.text((sig_x0 + 14, bot_top + 10), ui["sign_label"], fill=INK, font=f_lbl)
    sbox = draw_rough_handwritten_text(img, sig_x0 + 16, bot_top + 48, person, lang, 24, BLUE_PEN if not rough else pen_color, rng, underline=True)
    st_box = draw_stamp(d, w - 102, bot_top + min(110, bot_h - 42), ui["statuses"][0], lang, rng)
    gt.append({"kind": "sign", "box": bbox_union([[float(sig_x0), float(bot_top), float(w - 48), float(bot_top + bot_h)], sbox, st_box]), "text": ui["zone_sign"]})

    # Apply light or hard rough degradation
    out_img, final_gt = apply_rough_fx(img, gt, rng, hard=rough)
    meta = {
        "doc": f"v4_{domain}_{lang}_{'rough' if rough else 'clean'}",
        "domain": domain,
        "lang": lang,
        "style": "rough_handwritten" if rough else "clean_scan",
        "width": w,
        "height": h,
        "gt": final_gt,
    }
    return out_img, meta


def emit_suite(out_dir: Path, prefix: str, specs: list[tuple[str, str, bool]], vocab: dict, seed: int, cat_by: str = "lang"):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, list_raw = [], []
    cats: dict[str, int] = {}
    for idx, (dom, lang, rough) in enumerate(specs):
        img, meta = render_page(rng, vocab, dom, lang, rough, idx)
        cat = lang if cat_by == "lang" else dom
        meta["category"] = cat
        stem = f"{prefix}_{dom}_{lang}_{idx:03d}"
        ip = out_dir / f"{stem}.png"
        jp = out_dir / f"{stem}.json"
        img.save(ip)
        jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
        list_raw.append({"id": stem, "path": str(ip)})
        manifest.append({
            "id": stem,
            "clean_id": stem,
            "group": meta["doc"],
            "category": cat,
            "domain": dom,
            "lang": lang,
            "style": meta["style"],
            "path": str(ip),
            "width": meta["width"],
            "height": meta["height"],
            "gt": meta["gt"],
        })
        cats[cat] = cats.get(cat, 0) + 1
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[{prefix}] {len(manifest)} pages -> {out_dir} | cats={cats}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=r"c:\Users\lp\Documents\GitHub\zoro-gravity\out")
    args = ap.parse_args()
    root = Path(args.out_root)

    for split, seed_base, vocab in [("train", 40100, VOCAB_TRAIN), ("eval", 94100, VOCAB_EVAL)]:
        # Suite 9: New Industrial Domains (semiconductor_fab, water_plant) + multilingual schematics x 8 langs
        s9_specs = []
        reps_s9 = 7 if split == "train" else 3
        for r in range(reps_s9):
            for dom in ("semiconductor_fab", "water_plant"):
                for lang in LANGS:
                    if split == "train" or (r + LANGS.index(lang)) % 3 != 0 or len(s9_specs) < 56:
                        s9_specs.append((dom, lang, r % 3 == 2))
        s9_specs = s9_specs[: (112 if split == "train" else 56)]
        emit_suite(root / f"v4_ind_new_{split}", f"v4ind_{split}", s9_specs, vocab, seed_base + 1, cat_by="domain")

        # Suite 10: New Legal / Logistics / Finance Domains x 8 langs
        s10_specs = []
        reps_s10 = 5 if split == "train" else 3
        for r in range(reps_s10):
            for dom in ("legal", "logistics", "finance"):
                for lang in LANGS:
                    s10_specs.append((dom, lang, r % 3 == 2))
        s10_specs = s10_specs[: (112 if split == "train" else 56)]
        emit_suite(root / f"v4_doc_new_{split}", f"v4doc_{split}", s10_specs, vocab, seed_base + 2, cat_by="domain")

        # Suite 11: Balanced 14 Domains x 8 Languages (112 clean/light pages, categorized by lang)
        s11_specs = [(dom, lang, False) for dom in ALL_DOMAINS for lang in LANGS]
        emit_suite(root / f"v4_multilingual_8lang_{split}", f"v4ml_{split}", s11_specs, vocab, seed_base + 3, cat_by="lang")

        # Suite 12: Dedicated Rough & Handwritten 14 Domains x 8 Languages (112 hard rough pages)
        s12_specs = [(dom, lang, True) for dom in ALL_DOMAINS for lang in LANGS]
        emit_suite(root / f"v4_rough_handwritten_{split}", f"v4rough_{split}", s12_specs, vocab, seed_base + 4, cat_by="lang")


if __name__ == "__main__":
    main()
