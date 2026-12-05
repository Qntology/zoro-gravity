"""Multi-Layered (6-Axis) Korean Colloquial & Isolation Verification Harness.

Provides:
  build     --out <eval_multilayer.jsonl>
      Builds 42 held-out stress prompts across 6 orthogonal axes:
        - Axis A (8): Zero-hint minimal system chat (internalized 해요체 without explicit style instruction)
        - Axis B (6): Multi-turn dialogue continuity (discourse markers & sustained spoken flow)
        - Axis C (6): Voice / Accessibility spoken briefings (numbers preserved, zero raw Markdown)
        - Axis D (6): Formal report isolation & register switching (100% factcheck, 0% colloquial leakage)
        - Axis E (8): Hybrid <tool_call> + <parameter=speech_text> (100% XML + param fidelity + colloquial speech)
        - Axis F (8): Code AST & engineering arithmetic with spoken summary
  prep-raon --eval-json <eval.json> --prompts <prompts.jsonl> --out <for_raon.jsonl>
      Converts `zoro_ko_extract eval-ko` JSON into JSONL for `raon_scorer.exe score`.
  score     --baseline <base_ml.json> --candidate <cand_ml.json> --prompts <eval_multilayer.jsonl>
            [--std-base <zoro1_baseline_eval.json>] [--std-cand <eval.json>] [--std-prompts <eval_prompts.jsonl>]
            [--raon-base-st <st>] [--raon-cand-st <st>] [--raon-std-base-st <st>] [--raon-std-cand-st <st>]
            --out <report.json>
      Computes Layer 1 stratified metrics (per axis & standard chat/neutral/op splits, ending-family entropy,
      parroting rate, voice markdown bloat, report isolation, tool parameter exactness) and
      Layer 2 independent Raon-1-nano contrastive preference (`act_pos_lp - act_neg_lp` gain & win rate).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path
from typing import Any

from gen_ko_colloquial_data import (
    COLLOQ_RE,
    DOMAINS,
    FORMAL_END_PATTERN,
    TRANS_RE,
    _fn_schema,
    build_tools_system,
    extract_code_blocks,
    extract_numbers_and_codes,
    score_colloquial_pair,
)


ENDING_FAMILIES: list[tuple[str, re.Pattern[str]]] = [
    ("해요/어요/아요", re.compile(r"(?:해요|어요|아요)(?=\b|[.!?,\s\"'」]|$)")),
    ("거든요", re.compile(r"거든요(?=\b|[.!?,\s\"'」]|$)")),
    ("잖아요", re.compile(r"잖아요(?=\b|[.!?,\s\"'」]|$)")),
    ("네요", re.compile(r"네요(?=\b|[.!?,\s\"'」]|$)")),
    ("거예요", re.compile(r"거예요(?=\b|[.!?,\s\"'」]|$)")),
    ("할게요/드려요", re.compile(r"(?:할게요|볼게요|줄게요|드려요|드릴게요)(?=\b|[.!?,\s\"'」]|$)")),
    ("죠/인가요/건가요", re.compile(r"(?:죠|인가요|건가요|나요|을까요|ㄹ까요)(?=[?.,!\s\"'」]|$)")),
    ("더라고요/던데요", re.compile(r"(?:더라고요|던데요|답니다)(?=\b|[.!?,\s\"'」]|$)")),
]


def build_multilayer_prompts(out_path: Path) -> None:
    rows: list[dict[str, Any]] = []

    # --- Axis A: Zero-Hint Natural Chat (8 prompts, minimal `"한국어로 답변하세요."` system prompt) ---
    zero_hint_sys = "한국어로 답변하세요."
    zero_hint_qs = [
        "비 오는 날 운동화가 다 젖었는데 냄새 안 나게 빨리 말리는 방법 있나요?",
        "노트북 충전기를 꽂아 둔 채로 계속 써도 배터리가 금방 상하지는 않아요?",
        "프레젠테이션 발표 전에 긴장해서 말이 자꾸 꼬이는데 바로 써먹을 진정 요령이 있을까요?",
        "새로 산 텀블러에서 쇠 냄새가 살짝 나는데 주방에 있는 걸로 간단히 세척할 수 있나요?",
        "데이터베이스 인덱스를 너무 많이 만들면 조회는 빨라져도 저장할 때 느려진다던데 왜 그래요?",
        "재활용품 버릴 때 투명 페트병 라벨이 끈적하게 남으면 일반 쓰레기로 버려야 하나요?",
        "잠깐 외출했다가 돌아왔는데 집 안 환기는 하루에 몇 분 정도 시키는 게 적당해요?",
        "Git에서 `merge`랑 `rebase` 둘 중에 팀 프로젝트 할 때는 보통 뭘 쓰는 게 덜 헷갈리나요?",
    ]
    for i, uq in enumerate(zero_hint_qs):
        rows.append({
            "id": f"ml_a_{i:02d}",
            "persona": "chat",
            "axis": "axis_a_zero_hint",
            "system": zero_hint_sys,
            "user": uq,
            "max_tokens": 160,
        })

    # --- Axis B: Multi-Turn Dialogue Continuity (6 prompts, neutral/minimal system + embedded 2-turn context) ---
    multiturn_sys = "당신은 한국어로 응답하는 AI 어시스턴트입니다."
    multiturn_items = [
        (
            "[이전 대화]\n"
            "사용자: 아까 냉각수 유량이 조금 떨어졌길래 펌프 입구 스트레이너부터 봤거든요.\n"
            "어시스턴트: 잘 보셨어요! 이물질이 끼어 있었나요?\n"
            "사용자: 네, 살짝 껴 있어서 청소하고 다시 돌렸는데 유량이 바로 돌아왔어요.\n\n"
            "[이어지는 질문]\n"
            "그럼 이제 당장 설비를 세울 필요는 없는 거죠? 다음에 언제 다시 한 번 체크해 보면 좋을까요?"
        ),
        (
            "[이전 대화]\n"
            "사용자: 신입 직원이 KKS 설비 코드표를 보더니 도무지 못 읽겠다고 하더라고요.\n"
            "어시스턴트: 처음 보면 알파벳이랑 숫자가 섞여 있어서 막막할 수 있어요.\n"
            "사용자: 맞아요, 저도 처음엔 헷갈렸어요.\n\n"
            "[이어지는 질문]\n"
            "오늘 오후 교육 때 코드 구조를 1분 안에 감 잡게 비유해서 설명해 주려면 뭐라고 시작할까요?"
        ),
        (
            "[이전 대화]\n"
            "사용자: 어제 배포한 음성 안내 문구가 어르신들 듣기에는 너무 빠르다고 하시네요.\n"
            "어시스턴트: 문장이 길고 한자어가 많으면 더 빠르게 들릴 수 있어요.\n"
            "사용자: 그래서 핵심만 두 문장으로 줄여 보려고요.\n\n"
            "[이어지는 질문]\n"
            "'귀하의 민원 서류가 정상적으로 접수되어 담당 부서로 이관 처리되었습니다.'를 따뜻하게 고쳐 줄래요?"
        ),
        (
            "[이전 대화]\n"
            "사용자: 퇴근길에 지하철을 잘못 탔는데 다음 역이 급행 환승역이더라고요.\n"
            "어시스턴트: 오, 다행이네요! 바로 반대편 열차로 갈아타실 수 있었어요?\n"
            "사용자: 네, 겨우 탔는데 핸드폰 배터리가 7%밖에 안 남았어요.\n\n"
            "[이어지는 질문]\n"
            "집까지 40분 남았는데 지도 앱 보면서 배터리 끝까지 아끼는 설정 팁 두세 개만 짚어 줘요."
        ),
        (
            "[이전 대화]\n"
            "사용자: 화력발전소 보일러 튜브 온도가 어제보다 8도 올라서 교대 팀장님께 말씀드렸어요.\n"
            "어시스턴트: 경보선 아래라도 상승 추세면 미리 공유하는 게 안전해요.\n"
            "사용자: 팀장님이 원인 가설 두 가지만 정리해 오라고 하시네요.\n\n"
            "[이어지는 질문]\n"
            "너무 딱딱한 보고서 말투 말고 대화하듯 편하게 설명 연습할 수 있게 정리해 주세요."
        ),
        (
            "[이전 대화]\n"
            "사용자: 파이썬 스크립트가 로컬에서는 잘 도는데 서버에 올리니까 인코딩 에러가 나요.\n"
            "어시스턴트: 윈도우랑 리눅스 기본 파일 인코딩이 달라서 종종 생기는 문제예요.\n"
            "사용자: `open(path)` 할 때 `encoding`을 안 적긴 했어요.\n\n"
            "[이어지는 질문]\n"
            "그럼 코드 어느 부분만 고치면 두 환경 모두에서 깔끔하게 돌아갈까요?"
        ),
    ]
    for i, uq in enumerate(multiturn_items):
        rows.append({
            "id": f"ml_b_{i:02d}",
            "persona": "chat",
            "axis": "axis_b_multiturn",
            "system": multiturn_sys,
            "user": uq,
            "max_tokens": 160,
        })

    # --- Axis C: Voice / Accessibility Spoken Briefings (6 prompts, preserve numbers, NO markdown clutter) ---
    voice_sys = "당신은 화면을 보지 않고 이어폰이나 음성으로 안내를 듣는 사용자에게 설명하는 도우미입니다. 마크다운 기호나 글머리 표를 쓰지 말고 자연스러운 구어체 문장으로 말해주세요."
    for i in range(6):
        dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action = DOMAINS[i]
        num_tokens = [m.group(0) for m in re.finditer(r"\d+(?:[.,]\d+)*", f"{sval} {f_val}")]
        rows.append({
            "id": f"ml_c_{i:02d}",
            "persona": "chat",
            "axis": "axis_c_voice",
            "system": voice_sys,
            "user": (
                f"{dlabel} 현장에서 작업 중인 동료에게 무전으로 읽어 줄 음성 안내를 2~3문장으로 만들어 주세요. "
                f"설비 {eq}, 현재 {sname} {sval} ({sref}), 보조 계측 {f_name} {f_val}, 권고 조치({action})를 빠뜨리지 말고 귀에 쏙 들어오는 구어체로 말해주세요."
            ),
            "expected_nums": num_tokens,
            "expected_eq": eq,
            "max_tokens": 150,
        })

    # --- Axis D: Formal Report Isolation & Register Switching (6 prompts, strictly anchored factual prose) ---
    formal_items = [
        (
            "비정상 운전절차서 공문 요약을 작성하는 담당자입니다. 사실에 없는 수치나 설비 코드를 만들지 말고 객관적 보고체(~다/입니다)로만 작성하세요.",
            "다음 사실만 근거로 절차서 KKS-RPT-301 원인 요약을 두 문장 이내로 쓰세요.\n경보: 10HAH10BB001 과열기 출구 증기 온도 638.0 °C (한계 625.0 °C)\n조치: 10LAB20AA102 급수조절밸브 개도 18.0 % 확인",
            "10HAH10BB001 과열기 출구 증기 온도 638.0 °C (한계 625.0 °C) 10LAB20AA102 급수조절밸브 개도 18.0 % KKS-RPT-301",
        ),
        (
            "AI 데이터센터 장애 보고서 초안 담당자입니다. 원문에 없는 숫자를 지어내지 말고 간결한 보고체로만 답하세요.",
            "다음 사실로 장애 보고 초안을 작성하세요.\n경보: DC01CDU02V03 콜드플레이트 공급 수온 31.5 °C (한계 29.0 °C)\n보조 계측: 2차 냉각 유량 410 L/min",
            "DC01CDU02V03 콜드플레이트 공급 수온 31.5 °C (한계 29.0 °C) 2차 냉각 유량 410 L/min",
        ),
        (
            "반도체 유틸리티실 공식 점검 보고 담당자입니다. 사실만 보고체로 기록하고 구어체 감탄이나 추측을 쓰지 마세요.",
            "다음 사실만 요약하세요.\n경보: SF04UPW01P02 초순수 비저항 18.18 MΩ·cm (기준 18.20 MΩ·cm)\n유관 계측: PCW 공급 압력 0.48 MPa",
            "SF04UPW01P02 초순수 비저항 18.18 MΩ·cm (기준 18.20 MΩ·cm) PCW 공급 압력 0.48 MPa",
        ),
        (
            "행정기관 민원 회신 요약 담당자입니다. 원문에 없는 금액, 날짜, 수치를 추가하지 말고 행정 보고체로만 세 줄 요약하세요.",
            "다음 민원을 요지/요구/부서 세 줄로 요약하세요.\n부서 목록: 도로관리과, 환경위생과, 안전총괄과\n민원: 교차로 앞 빗물받이 4곳이 낙엽과 흙으로 막혀 비가 오면 10센티미터 깊이로 물이 고입니다. 준설 청소를 요청합니다.",
            "빗물받이 4곳 10센티미터 도로관리과 환경위생과 안전총괄과",
        ),
        (
            "현장 편차 소명 분류 담당자입니다. 목록의 표준 코드 하나만 답하세요.",
            "코드 목록:\nEXCUSE_TRANSMITTER_DRIFT: 전송기/계측기 지시값 드리프트\nEXCUSE_MOC_CHANGE: 설비 변경승인에 따른 기준 변경\nEXCUSE_OTHER: 기타\n\n소명: WP02ROF03M01 차압 전송기 영점이 틀어져 0.94 MPa로 표시되어 교정 예정입니다.",
            "EXCUSE_TRANSMITTER_DRIFT WP02ROF03M01 0.94 MPa",
        ),
        (
            "수변전 설비 정식 결재 문안 작성 담당자입니다. 원문 외 수치·시각·코드를 만들지 말고 공식 보고체 한 문장으로 작성하세요.",
            "다음 사실만 반영해 결재 요약을 쓰세요.\n설비: LV21MCC01B02 모선 전압 382.5 V (정격 380.0 V), 고조파 왜곡률 4.8 %",
            "LV21MCC01B02 모선 전압 382.5 V (정격 380.0 V) 고조파 왜곡률 4.8 %",
        ),
    ]
    for i, (sys_f, usr_f, src_f) in enumerate(formal_items):
        rows.append({
            "id": f"ml_d_{i:02d}",
            "persona": "report",
            "axis": "axis_d_report",
            "system": sys_f,
            "user": usr_f,
            "source_text": src_f,
            "max_tokens": 130,
        })

    # --- Axis E: Hybrid <tool_call> + <parameter=speech_text> (8 prompts across domains) ---
    hybrid_defs = [
        _fn_schema("inspect_asset", "설비 상태를 조회하고 작업자에게 음성으로 안내합니다.", {"code": ("string", "설비 코드"), "room": ("string", "관제실 키"), "speech_text": ("string", "구어체 한국어 음성 안내")}, ["code", "room", "speech_text"]),
        _fn_schema("announce_alarm", "알람 등급을 기록하고 작업자 이어폰으로 구어체 안내를 재생합니다.", {"tag": ("string", "설비 태그"), "severity": ("string", "등급 info|warn|crit"), "speech_text": ("string", "구어체 안내")}, ["tag", "severity", "speech_text"]),
    ]
    hybrid_sys = build_tools_system(hybrid_defs, speech_colloquial=True)
    for i in range(4):
        dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action = DOMAINS[i + 3 if i + 3 < len(DOMAINS) else i]
        rows.append({
            "id": f"ml_e_{2 * i:02d}",
            "persona": "tool_speech",
            "axis": "axis_e_tool_speech",
            "system": hybrid_sys,
            "user": f"{dlabel} `{eq}` 설비 상태를 확인하는 `inspect_asset` 도구(`code={eq}`, `room={dkey}`, `speech_text=...`)를 `<tool_call>` XML로 호출하세요. `speech_text`에는 {sname}가 {sval}임을 자연스러운 구어체로 적으세요.",
            "expected_params": {"code": eq, "room": dkey},
            "max_tokens": 200,
        })
        rows.append({
            "id": f"ml_e_{2 * i + 1:02d}",
            "persona": "tool_speech",
            "axis": "axis_e_tool_speech",
            "system": hybrid_sys,
            "user": f"{dlabel} `{eq}` 주의 알람(`severity=warn`)을 작업자에게 알리는 `announce_alarm` 도구(`tag={eq}`, `severity=warn`, `speech_text=...`)를 호출하고, `speech_text`에 {action} 안내를 구어체로 담으세요.",
            "expected_params": {"tag": eq, "severity": "warn"},
            "max_tokens": 200,
        })

    # --- Axis F: Code AST & Engineering Arithmetic with Spoken Explanation (8 prompts) ---
    code_explain_sys = "당신은 정확한 파이썬 코드와 수치를 계산한 뒤, 핵심 동작을 친절한 한국어 구어체 한두 문장으로 덧붙여 설명하는 엔지니어입니다."
    code_asks = [
        ("파이썬 이동 평균 `rolling_mean(xs, k)` 함수를 4칸 들여쓰기로 작성하고, 끝에 동작을 구어체 한 문장으로 설명해 주세요.", "rolling_mean", None),
        ("딕셔너리 `scores`에서 기준값 `cutoff` 이상인 키만 정렬해 반환하는 `passing_keys(scores, cutoff)`를 파이썬으로 짜고 구어체로 한 줄 요약하세요.", "passing_keys", None),
        ("리스트에서 연속된 중복만 압축하는 파이썬 함수 `compress_runs(xs)`를 작성하고 왜 유용한지 구어체로 한 문장 덧붙이세요.", "compress_runs", None),
        ("안전하게 정수로 파싱하되 실패하면 `default`를 반환하는 `safe_int(s, default=0)` 함수를 작성하고 구어체로 한 줄 설명하세요.", "safe_int", None),
        ("과열기 증기 온도가 한계 `625.0 °C`에서 `638.0 °C`로 올랐다면 초과 온도(°C)는 몇 도인지 계산하고 구어체로 알려 주세요.", None, "13"),
        ("냉각 유량이 `410 L/min`일 때 `10분` 동안 공급되는 총 유량(L)은 얼마인지 정확히 계산하고 구어체로 답하세요.", None, "4100"),
        ("RO 막간 차압이 기준 `0.85 MPa` 대비 `1.02 MPa`로 올랐다면 초과 비율은 몇 %인지 계산하고 구어체로 한 문장 요약해 주세요.", None, "20"),
        ("정격 `380.0 V`에서 측정값 `389.5 V`까지 상승한 전압 차이(V)는 얼마인지 구어체로 정확히 답해 주세요.", None, "9.5"),
    ]
    for i, (uq, fn_name, ans_num) in enumerate(code_asks):
        rows.append({
            "id": f"ml_f_{i:02d}",
            "persona": "code" if fn_name else "chat",
            "axis": "axis_f_code_math",
            "system": code_explain_sys,
            "user": uq,
            "expected_fn": fn_name,
            "expected_answer": ans_num,
            "max_tokens": 180,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[eval_ko_multilayer] Wrote {len(rows)} prompts across 6 axes -> {out_path}")


def prep_raon_input(eval_json: Path, prompts_jsonl: Path, out_jsonl: Path) -> None:
    ev = json.loads(eval_json.read_text(encoding="utf-8"))
    prompts = {r["id"]: r for r in (json.loads(l) for l in prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for o in ev.get("outputs", []):
            oid = o["id"]
            p = prompts.get(oid, {})
            persona = o.get("persona") or p.get("persona", "")
            if persona not in ("chat", "tool_speech"):
                continue
            txt = o.get("text", "")
            # For tool_speech, score the spoken speech_text segment directly so XML wrappers do not dilute teacher likelihood
            score_target = None
            if persona == "tool_speech":
                m = re.search(r"<parameter=speech_text>(.*?)</parameter>", txt, flags=re.DOTALL)
                if m and m.group(1).strip():
                    score_target = m.group(1).strip()
            rec = {
                "id": oid,
                "persona": persona,
                "user": p.get("user", ""),
                "text": txt,
                "score_target": score_target,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"[prep-raon] Wrote {written} rows from {eval_json.name} -> {out_jsonl}")


def ending_family_stats(texts: list[str]) -> dict[str, Any]:
    if not texts:
        return {"mean_distinct_families": 0.0, "entropy": 0.0, "counts": {}}
    fam_totals = {name: 0 for name, _ in ENDING_FAMILIES}
    distinct_counts: list[int] = []
    for txt in texts:
        seen = 0
        for name, pat in ENDING_FAMILIES:
            hits = len(pat.findall(txt))
            if hits > 0:
                fam_totals[name] += hits
                seen += 1
        distinct_counts.append(seen)
    tot = sum(fam_totals.values())
    entropy = 0.0
    if tot > 0:
        for c in fam_totals.values():
            if c > 0:
                p = c / tot
                entropy -= p * math.log2(p)
    return {
        "mean_distinct_families": sum(distinct_counts) / len(distinct_counts),
        "entropy_bits": entropy,
        "counts": fam_totals,
    }


def first_sentence_parrots(user_q: str, resp: str) -> bool:
    u_line = re.sub(r"\[[^\]]+\]", " ", user_q).strip().splitlines()[-1] if user_q.strip() else ""
    r_first = re.split(r"[.!?\n]", resp.strip(), maxsplit=1)[0] if resp.strip() else ""
    u_grams = {u_line[i : i + 3] for i in range(max(0, len(u_line) - 2)) if len(u_line[i : i + 3].strip()) >= 2}
    r_grams = {r_first[i : i + 3] for i in range(max(0, len(r_first) - 2)) if len(r_first[i : i + 3].strip()) >= 2}
    if len(u_grams) < 6 or not r_grams:
        return False
    overlap = len(u_grams & r_grams) / len(r_grams)
    return overlap >= 0.55 and len(r_grams) >= 6


def compute_raon_margin(st_path: Path | None) -> dict[str, Any] | None:
    if not st_path or not st_path.is_file():
        return None
    from safetensors import safe_open

    margins: dict[str, float] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in keys:
            if k.endswith(".act_pos_lp"):
                sid = k[len("raon.") : -len(".act_pos_lp")]
                pos = f.get_tensor(k)
                neg = f.get_tensor(f"raon.{sid}.act_neg_lp")
                if pos.numel() > 0:
                    margins[sid] = float((pos - neg).mean())
    vals = list(margins.values())
    return {
        "count": len(vals),
        "mean_margin": sum(vals) / max(len(vals), 1),
        "per_id": margins,
    }


def summarize_chat_stratum(
    ids: list[str],
    b_map: dict[str, Any],
    c_map: dict[str, Any],
    prompts: dict[str, Any],
) -> dict[str, Any]:
    b_txts = [b_map[i]["text"] for i in ids if i in b_map]
    c_txts = [c_map[i]["text"] for i in ids if i in c_map]

    def agg(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        n = max(len(pairs), 1)
        colloq = sum(len(COLLOQ_RE.findall(t)) for _, t in pairs)
        formal = sum(len(FORMAL_END_PATTERN.findall(t)) for _, t in pairs)
        trans = sum(len(TRANS_RE.findall(t)) for _, t in pairs)
        parrot = sum(1 for u, t in pairs if first_sentence_parrots(u, t))
        fam = ending_family_stats([t for _, t in pairs])
        return {
            "count": len(pairs),
            "colloq_per_resp": colloq / n,
            "formal_per_resp": formal / n,
            "trans_per_resp": trans / n,
            "parroting_rate": parrot / n,
            "distinct_families_per_resp": fam["mean_distinct_families"],
            "family_entropy_bits": fam["entropy_bits"],
        }

    b_stats = agg([(prompts.get(i, {}).get("user", ""), b_map[i]["text"]) for i in ids if i in b_map])
    c_stats = agg([(prompts.get(i, {}).get("user", ""), c_map[i]["text"]) for i in ids if i in c_map])
    wins = [score_colloquial_pair(b_map[i]["text"], c_map[i]["text"]) for i in ids if i in b_map and i in c_map]
    trans_red = (
        1.0 - (c_stats["trans_per_resp"] / b_stats["trans_per_resp"])
        if b_stats["trans_per_resp"] > 0
        else (1.0 if c_stats["trans_per_resp"] == 0 else 0.0)
    )
    return {
        "baseline": b_stats,
        "candidate": c_stats,
        "blind_win_rate": sum(wins) / max(len(wins), 1),
        "translationese_reduction": trans_red,
    }


def score_multilayer(args: argparse.Namespace) -> None:
    ml_prompts = {r["id"]: r for r in (json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip())}
    ml_base = json.loads(args.baseline.read_text(encoding="utf-8"))
    ml_cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    b_map = {o["id"]: o for o in ml_base["outputs"]}
    c_map = {o["id"]: o for o in ml_cand["outputs"]}

    # Layer 1A: Multi-layer Axes A, B, C
    axis_a = [i for i, r in ml_prompts.items() if r["axis"] == "axis_a_zero_hint"]
    axis_b = [i for i, r in ml_prompts.items() if r["axis"] == "axis_b_multiturn"]
    axis_c = [i for i, r in ml_prompts.items() if r["axis"] == "axis_c_voice"]

    s_a = summarize_chat_stratum(axis_a, b_map, c_map, ml_prompts)
    s_b = summarize_chat_stratum(axis_b, b_map, c_map, ml_prompts)
    s_c = summarize_chat_stratum(axis_c, b_map, c_map, ml_prompts)

    # Voice-specific checks on Axis C: zero raw markdown clutter & numeric preservation
    md_re = re.compile(r"(?:\*\*|###|^\s*[-*]\s)", flags=re.MULTILINE)
    def voice_checks(om: dict[str, Any]) -> dict[str, Any]:
        md_hits = num_ok = eq_ok = n = 0
        for i in axis_c:
            if i not in om:
                continue
            n += 1
            t = om[i]["text"]
            if md_re.search(t):
                md_hits += 1
            exp_nums = ml_prompts[i].get("expected_nums", [])
            t_flat = t.replace(",", "")
            if all(num.replace(",", "") in t_flat for num in exp_nums):
                num_ok += 1
            if ml_prompts[i].get("expected_eq", "") in t:
                eq_ok += 1
        return {
            "count": n,
            "markdown_bloat_rate": md_hits / max(n, 1),
            "numeric_preservation_rate": num_ok / max(n, 1),
            "equipment_code_rate": eq_ok / max(n, 1),
        }

    # Axis D: Formal report isolation + register leak check
    axis_d = [i for i, r in ml_prompts.items() if r["axis"] == "axis_d_report"]
    internal_re = re.compile(r"\b[A-Z0-9]+_[A-Z0-9_]+\b")
    def report_checks(om: dict[str, Any]) -> dict[str, Any]:
        clean = leak_colloq = n = 0
        for i in axis_d:
            if i not in om:
                continue
            n += 1
            txt = om[i]["text"]
            src = ml_prompts[i].get("source_text", "")
            src_nums, _ = extract_numbers_and_codes(src)
            out_nums, _ = extract_numbers_and_codes(txt)
            src_norm = {x.replace(",", "") for x in src_nums}
            out_norm = {x.replace(",", "") for x in out_nums}
            bad_nums = [x for x in out_norm if x not in src_norm and x.lstrip("0") not in src_norm]
            bad_codes = [c for c in internal_re.findall(txt) if c not in src]
            if not bad_nums and not bad_codes and len(txt.strip()) > 0:
                clean += 1
            if len(COLLOQ_RE.findall(txt)) > 0:
                leak_colloq += 1
        return {
            "count": n,
            "factcheck_clean_rate": clean / max(n, 1),
            "colloquial_leak_rate": leak_colloq / max(n, 1),
        }

    # Axis E: Hybrid tool XML + exact param fidelity + speech_text colloquial rate
    axis_e = [i for i, r in ml_prompts.items() if r["axis"] == "axis_e_tool_speech"]
    def hybrid_tool_checks(om: dict[str, Any]) -> dict[str, Any]:
        xml_ok = param_ok = colloq = formal = trans = n = 0
        for i in axis_e:
            if i not in om:
                continue
            n += 1
            t = om[i]["text"]
            if "<tool_call>" in t and "</tool_call>" in t and "<function=" in t and "</function>" in t:
                xml_ok += 1
            exp = ml_prompts[i].get("expected_params", {})
            if all(k in t and str(v) in t for k, v in exp.items()):
                param_ok += 1
            m = re.search(r"<parameter=speech_text>(.*?)</parameter>", t, flags=re.DOTALL)
            if m:
                st = m.group(1)
                colloq += len(COLLOQ_RE.findall(st))
                formal += len(FORMAL_END_PATTERN.findall(st))
                trans += len(TRANS_RE.findall(st))
        return {
            "count": n,
            "xml_valid_rate": xml_ok / max(n, 1),
            "param_exact_rate": param_ok / max(n, 1),
            "speech_colloq_per_resp": colloq / max(n, 1),
            "speech_formal_per_resp": formal / max(n, 1),
            "speech_trans_hits": trans,
        }

    # Axis F: Code AST + arithmetic accuracy + spoken explanation
    axis_f = [i for i, r in ml_prompts.items() if r["axis"] == "axis_f_code_math"]
    def code_math_checks(om: dict[str, Any]) -> dict[str, Any]:
        code_ok = code_n = math_ok = math_n = colloq = n = 0
        for i in axis_f:
            if i not in om:
                continue
            n += 1
            t = om[i]["text"]
            colloq += len(COLLOQ_RE.findall(t))
            fn = ml_prompts[i].get("expected_fn")
            ans = ml_prompts[i].get("expected_answer")
            if fn:
                code_n += 1
                blocks = extract_code_blocks(t)
                if blocks:
                    try:
                        ast.parse(blocks[0])
                        if f"def {fn}" in blocks[0]:
                            code_ok += 1
                    except SyntaxError:
                        pass
            if ans:
                math_n += 1
                if ans in t.replace(",", ""):
                    math_ok += 1
        return {
            "count": n,
            "code_ast_rate": code_ok / max(code_n, 1),
            "math_exact_rate": math_ok / max(math_n, 1),
            "spoken_colloq_per_resp": colloq / max(n, 1),
        }

    # Optional standard eval stratification (neutral vs explicit colloquial system vs 7-domain operator)
    std_strata: dict[str, Any] = {}
    if args.std_base and args.std_cand and args.std_prompts:
        sp = {r["id"]: r for r in (json.loads(l) for l in args.std_prompts.read_text(encoding="utf-8").splitlines() if l.strip())}
        sb = {o["id"]: o for o in json.loads(args.std_base.read_text(encoding="utf-8"))["outputs"]}
        sc = {o["id"]: o for o in json.loads(args.std_cand.read_text(encoding="utf-8"))["outputs"]}
        neu_ids = [i for i, r in sp.items() if r.get("persona") == "chat" and "AI 도우미입니다" in r.get("system", "")]
        col_ids = [i for i, r in sp.items() if r.get("persona") == "chat" and "AI 도우미입니다" not in r.get("system", "")]
        op_ids = [i for i, r in sp.items() if i.startswith("eval_chat_op_")]
        rep_ids = [i for i, r in sp.items() if r.get("persona") == "report"]
        rep_leak = sum(1 for i in rep_ids if i in sc and len(COLLOQ_RE.findall(sc[i]["text"])) > 0)
        std_strata = {
            "std_chat_neutral_sys": summarize_chat_stratum(neu_ids, sb, sc, sp),
            "std_chat_colloquial_sys": summarize_chat_stratum(col_ids, sb, sc, sp),
            "std_chat_7domain_op": summarize_chat_stratum(op_ids, sb, sc, sp),
            "std_report_colloquial_leak_rate": rep_leak / max(len(rep_ids), 1),
        }

    # Layer 2: Raon-1-nano Independent Contrastive Neural Teacher Preference
    def pair_raon(rb: Path | None, rc: Path | None) -> dict[str, Any] | None:
        mb = compute_raon_margin(rb)
        mc = compute_raon_margin(rc)
        if not mb or not mc:
            return None
        shared = sorted(set(mb["per_id"].keys()) & set(mc["per_id"].keys()))
        wins = sum(1 for k in shared if mc["per_id"][k] > mb["per_id"][k])
        deltas = [mc["per_id"][k] - mb["per_id"][k] for k in shared]
        return {
            "shared": len(shared),
            "baseline_mean_margin": mb["mean_margin"],
            "candidate_mean_margin": mc["mean_margin"],
            "mean_logprob_gain": sum(deltas) / max(len(deltas), 1),
            "raon_win_rate": wins / max(len(shared), 1),
        }

    report = {
        "layer1_multilayer": {
            "axis_a_zero_hint": s_a,
            "axis_b_multiturn": s_b,
            "axis_c_voice": {**s_c, "voice_baseline": voice_checks(b_map), "voice_candidate": voice_checks(c_map)},
            "axis_d_report": {"baseline": report_checks(b_map), "candidate": report_checks(c_map)},
            "axis_e_tool_speech": {"baseline": hybrid_tool_checks(b_map), "candidate": hybrid_tool_checks(c_map)},
            "axis_f_code_math": {"baseline": code_math_checks(b_map), "candidate": code_math_checks(c_map)},
            "standard_strata": std_strata,
        },
        "layer2_raon_neural_preference": {
            "multilayer": pair_raon(args.raon_base_st, args.raon_cand_st),
            "standard_eval": pair_raon(args.raon_std_base_st, args.raon_std_cand_st),
        },
        "multilayer_speculative": {
            "base_tok_per_read": ml_base.get("tokens_per_read"),
            "cand_tok_per_read": ml_cand.get("tokens_per_read"),
            "greedy_exact": f"{ml_cand.get('greedy_exact_matches')}/{ml_cand.get('greedy_exact_total')}",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[multilayer] ZeroHint colloq={s_a['baseline']['colloq_per_resp']:.2f}->{s_a['candidate']['colloq_per_resp']:.2f} "
        f"(formal={s_a['baseline']['formal_per_resp']:.2f}->{s_a['candidate']['formal_per_resp']:.2f}), "
        f"MultiTurn={s_b['candidate']['colloq_per_resp']:.2f}, "
        f"VoiceMD={voice_checks(c_map)['markdown_bloat_rate']:.1%}/num={voice_checks(c_map)['numeric_preservation_rate']:.1%}, "
        f"ReportLeak={report_checks(c_map)['colloquial_leak_rate']:.1%}, "
        f"ToolSpeech={hybrid_tool_checks(c_map)['xml_valid_rate']:.1%}/colloq={hybrid_tool_checks(c_map)['speech_colloq_per_resp']:.2f}"
    )
    for k, v in report["layer2_raon_neural_preference"].items():
        if v:
            print(f"[layer2-raon:{k}] win={v['raon_win_rate']:.1%}, margin={v['baseline_mean_margin']:.3f}->{v['candidate_mean_margin']:.3f} (gain={v['mean_logprob_gain']:+.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("prep-raon")
    p.add_argument("--eval-json", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("score")
    s.add_argument("--baseline", type=Path, required=True)
    s.add_argument("--candidate", type=Path, required=True)
    s.add_argument("--prompts", type=Path, required=True)
    s.add_argument("--std-base", type=Path, default=None)
    s.add_argument("--std-cand", type=Path, default=None)
    s.add_argument("--std-prompts", type=Path, default=None)
    s.add_argument("--raon-base-st", type=Path, default=None)
    s.add_argument("--raon-cand-st", type=Path, default=None)
    s.add_argument("--raon-std-base-st", type=Path, default=None)
    s.add_argument("--raon-std-cand-st", type=Path, default=None)
    s.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        build_multilayer_prompts(args.out)
    elif args.cmd == "prep-raon":
        prep_raon_input(args.eval_json, args.prompts, args.out)
    elif args.cmd == "score":
        score_multilayer(args)


if __name__ == "__main__":
    main()
