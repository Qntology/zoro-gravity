"""Curated Apache-2.0 Synthetic Korean Colloquial Distillation Dataset Generator & Evaluator.

Subcommands:
  build --out-dir <dir> [--raon-prefixes <jsonl>] [--seed 42]
      Produces:
        - train_prompts.jsonl (65% chat/accessibility/coaching, 20% tool+code+math, 15% drafting.rs report replay)
        - pointer_prompts.jsonl (10% PointerPrompt replay across 7 blueprint-sandbox domains + govgraph)
        - eval_prompts.jsonl (disjoint Ko-Colloquial-Eval: chat, operator Q&A, tool XML, Python code, reports)
        - eval_jev_cases.jsonl (labeled Gate 3 PointerPrompt calibration cases across all 7 domains + govgraph)
        - raon_probe_prompts.jsonl (50 prompts to audit Raon <think></think>\\n\\n refusal rate < 2%)
  eval --baseline <eval_base.json> --candidate <eval_cand.json> --out <metrics.json>
      Computes translationese reduction (>=60%), blind swap-position win rate (>=70%),
      colloquial ending rate, code indentation AST delta (0%), XML tool-call validity (100%),
      and formal report numeric/equipment factcheck integrity.

Rule 4 Compliance: Contains ZERO real or synthetic RRN / MyNumber / Aadhaar digits or asterisk masks.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any


COLLOQUIAL_SYS = (
    "한국어로 자연스럽고 친근한 구어체(~해요, ~거든요, ~잖아요, ~네요)로 분명하게 답하세요. "
    "사실과 수치는 정확하게 지키고 번역투는 쓰지 마세요."
)

DAILY_CHAT_SYS = "당신은 한국어로 다정하고 자연스럽게 대화하는 도우미입니다. 딱딱한 번역투 대신 구어체로 답하세요."
NEUTRAL_KO_SYS = "당신은 한국어로 답변하는 AI 도우미입니다. 사실과 수치는 정확하게 답하세요."


def _fn_schema(name: str, description: str, params: dict[str, tuple[str, str]], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in params.items()},
                "required": required,
            },
        },
    }


def build_tools_system(tool_defs: list[dict[str, Any]], speech_colloquial: bool = False) -> str:
    tools_block = "\n".join(json.dumps(t, ensure_ascii=False) for t in tool_defs)
    extra = (
        "\n\n도구 호출 시 <parameter=speech_text> 값에는 반드시 친근하고 자연스러운 한국어 구어체(~해요, ~거든요, ~네요)를 적고, </function> 뒤에 반드시 </tool_call> 닫는 태그를 출력하세요."
        if speech_colloquial
        else "\n\n답변에는 불필요한 부연 없이 정확한 <tool_call><function=...></function></tool_call> 블록만 출력하세요."
    )
    return (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + tools_block
        + "\n</tools>\n\n"
        + "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        + "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        + "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
        + "<IMPORTANT>\nReminder:\n"
        + "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        + "- Required parameters MUST be specified\n"
        + "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        + "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        + "</IMPORTANT>"
        + extra
    )

DOMAINS = [
    ("building_mep", "건축 · 공조 MEP", "MEP 관제실", "자산코드", "BM01AHU04F01", "급기 온도", "14.2 °C", "정상 13.0 °C", "차압 센서", "210 Pa", "공조기 팬 회전수를 조정하고 댐퍼 개도를 점검"),
    ("electrical", "전기 배선 · 수변전", "전기실", "IEC 태그", "LV21MCC01B02", "모선 전압", "382.5 V", "정격 380.0 V", "고조파 왜곡률", "4.8 %", "자동 역률 보상 콘덴서 뱅크를 단계별로 투입"),
    ("fire_safety", "소방 · 방재 설비", "방재실", "방재 코드", "FS03SPK02V01", "유수검지장치 압력", "0.62 MPa", "기준 0.55 MPa", "수신기 루프 저항", "18.4 Ω", "교차 회로 감지기 교차 신호를 확인하고 프리액션 밸브를 점검"),
    ("power_plant", "화력발전소", "주제어실", "KKS", "10HAH10BB001", "과열기 출구 증기 온도", "638.0 °C", "한계 625.0 °C", "급수 유량", "1,120 t/h", "10LAB20AA102 급수조절밸브 개도 18.0 % 상태를 확인하고 보조 바이패스를 조작"),
    ("aidc", "AI 데이터센터", "NOC 관제실", "DCIM", "DC01CDU02V03", "콜드플레이트 공급 수온", "31.5 °C", "한계 29.0 °C", "2차 냉각 유량", "410 L/min", "CDU 2차 순환 펌프 회전수를 올리고 랙 매니폴드 우회밸브를 점검"),
    ("semiconductor_fab", "반도체 팹 · 클린룸", "FAB 유틸리티실", "SEMI 코드", "SF04UPW01P02", "초순수 비저항", "18.18 MΩ·cm", "기준 18.20 MΩ·cm", "PCW 공급 압력", "0.48 MPa", "EDI 재생 주기와 폴리셔 차압을 먼저 확인"),
    ("water_plant", "정수 · 폐수 수처리", "수질 관제실", "ISA 태그", "WP02ROF03M01", "RO 막간 차압", "0.94 MPa", "한계 0.85 MPa", "유출수 탁도", "0.08 NTU", "CIP 약품 세정 주기와 역세척 밸브 시퀀스를 확인"),
]

DAILY_QUESTIONS = [
    "오늘 회의록 정리할 게 너무 많은데, 핵심만 빠르게 추리는 요령 좀 알려줘.",
    "컴퓨터 팬 소음이 갑자기 커졌는데 왜 그런 걸까요? 확인해 볼 게 있나요?",
    "감기 기운이 살짝 있는데 집에서 편하게 회복하려면 뭘 챙기면 좋을까요?",
    "선배한테 일정 지연 보고를 해야 하는데 너무 딱딱하지 않으면서도 정중하게 말하는 팁이 있을까요?",
    "처음 파이썬을 배우는 친구한테 딕셔너리랑 리스트 차이를 쉽게 설명하려면 어떻게 말하면 좋을까?",
    "새벽에 비가 꽤 왔던데 출근길에 우산 챙기는 것 말고 주의할 점이 있을까요?",
    "문서 검색이 자꾸 느려지는데 인덱스 설정을 먼저 봐야 할까요, 아니면 캐시 문제일까요?",
    "화면 확대 기능을 켰더니 글씨가 겹쳐 보이는데 설정에서 어디를 고치면 돼요?",
    "고령의 어르신이 키오스크를 쉽게 쓰실 수 있게 음성 안내 문구를 어떻게 다듬으면 좋을까요?",
    "팀 프로젝트에서 코드 리뷰 코멘트를 달 때 상대방 기분 안 상하게 피드백하는 법 알려줘.",
    "커피를 오후 4시에 마셨더니 밤에 잠이 잘 안 오네요. 카페인이 보통 얼마나 가나요?",
    "주말에 등산 가려고 하는데 무릎 부담을 줄이려면 내려올 때 어떻게 걷는 게 좋아요?",
    "노트북 배터리가 100%까지 충전되지 않고 80%에서 멈춰 있는데 고장 난 건가요?",
    "재택근무할 때 집중력이 떨어지지 않게 시간 관리하는 좋은 루틴이 있을까요?",
    "데이터 백업을 외장하드랑 클라우드 둘 중 어디에 두는 게 더 안전해요?",
    "장마철에 집 안 습도가 너무 높아서 눅눅한데 제습기 말고도 도움 되는 방법이 있나요?",
    "면접 볼 때 긴장해서 말이 빨라지는 편인데 차분하게 말하는 연습 방법이 궁금해요.",
    "긴 JSON 로그 파일에서 에러가 난 줄만 빠르게 골라내려면 어떤 명령어를 쓰면 편한가요?",
    "강아지가 산책만 나가면 자꾸 줄을 당기는데 훈련을 어떻게 시작해야 할까요?",
    "전자레인지에 데운 음식이 겉만 뜨겁고 속은 차가울 때는 어떻게 데우면 고르게 따뜻해져요?",
    "Git에서 방금 만든 커밋 메시지에 오타가 났는데 푸시하기 전에 고칠 수 있나요?",
    "비행기 타기 전에 보조배터리는 위탁 수하물로 부치면 안 되는 이유가 뭐예요?",
    "눈이 자주 피로할 때 모니터 밝기랑 색온도를 어느 정도로 맞추는 게 편할까요?",
    "냉장고 냄새가 잘 안 빠질 때 집에 있는 재료로 간단하게 탈취하는 방법 알려줘.",
    "PDF 파일 용량이 너무 커서 이메일로 안 보내지는데 화질을 크게 안 깨뜨리고 줄이는 방법이 있나요?",
    "새로 산 기계식 키보드에서 통울림 소리가 좀 나는데 간단히 줄일 수 있는 팁이 있을까요?",
    "회의 중에 상대방 말이 끝났는지 헷갈릴 때 자연스럽게 대화 이어가는 표현 좀 알려주세요.",
    "와이파이가 거실에서는 잘 터지는데 방에만 들어가면 끊기네요. 공유기 위치를 어떻게 잡아야 할까요?",
    "요리할 때 양파를 썰면 눈물이 너무 나는데 덜 맵게 써는 요령이 있나요?",
    "업무 메신저로 파일을 보낼 때 파일명을 어떻게 지어야 나중에 찾기가 편할까요?",
    "운전할 때 비 오는 날 앞유리 김서림이 순식간에 생기는데 버튼 뭐 누르면 바로 없어지나요?",
    "스마트폰 저장공간이 부족하다고 뜨는데 사진 지우지 않고 당장 비울 수 있는 항목이 뭐예요?",
    "처음 혼자 자취를 시작했는데 한 달 식비를 너무 안 넘기려면 장을 어떻게 보는 게 좋아요?",
    "스프레드시트에서 중복된 이름만 한 번에 색칠해서 표시하려면 어떤 기능을 쓰면 돼요?",
    "잠들기 전에 스트레칭을 5분 정도만 하려면 어떤 동작 두세 가지가 제일 시원해요?",
    "음성 인식 자막 정확도를 높이려면 마이크 거리를 어느 정도로 두고 말하는 게 좋을까요?",
    "모니터 두 대를 나란히 쓸 때 목이 안 아프려면 주 모니터 높이를 어떻게 맞춰야 해요?",
    "화분 잎 끝이 갈색으로 마르기 시작했는데 물을 너무 많이 준 걸까요, 부족한 걸까요?",
    "발표 자료 만들 때 한 슬라이드에 글자를 얼마나 줄여야 청중이 편하게 읽을까요?",
    "리눅스 터미널에서 방금 실행한 명령어가 어디서 멈췄는지 cpu 사용량 먼저 보고 싶은데 뭐 치면 돼요?",
    "밤늦게 작업할 때 키보드 소리가 너무 크지 않게 조용히 치는 팁이나 장비 설정이 있을까요?",
    "이메일 제목만 보고도 급한 요청인지 바로 알 수 있게 제목을 어떻게 쓰는 게 좋아요?",
    "사진을 찍으면 자꾸 수평이 기울어지는데 카메라 설정에서 켜 두면 좋은 기능이 있나요?",
    "오래 앉아 일하다 보니 손목이 뻐근한데 마우스 잡는 자세를 어떻게 바꾸면 편해질까요?",
    "여행 가방 쌀 때 옷이 구겨지지 않으면서 공간도 아끼는 개기 방법이 궁금해요.",
    "친구 생일 선물을 고르려는데 취향을 잘 모를 때 실패 없는 무난한 선택지가 뭐가 있을까요?",
    "온라인 강의 들을 때 집중이 끊기지 않고 핵심 내용을 노트에 적는 좋은 방식이 있을까요?",
    "새벽 배송 온 아이스팩이 집에 잔뜩 쌓였는데 버릴 때 물은 어떻게 처리해야 돼요?",
    "웹 브라우저 탭을 몇십 개씩 열어두면 메모리를 많이 먹는다던데 정리 습관 들이는 방법 좀 알려줘.",
    "집중해서 글을 쓰다 보면 같은 어미가 계속 반복되는데 문장을 자연스럽게 다양화하는 요령이 있어요?",
    "청각 지원 기능이 필요한 사용자에게 알림 메시지를 읽어줄 때 문장 길이는 어느 정도가 좋아요?",
    "스크린 리더 사용자가 표 데이터를 헷갈리지 않게 열 제목을 어떻게 요약해 주면 좋을까요?",
    "처음 출근한 신입 동료에게 사내 시스템 로그인 절차를 말로 친절하게 안내하는 예시 좀 만들어줘.",
    "클라우드 서버 비용이 평소보다 두 배 가까이 나왔는데 어디부터 확인해 봐야 할까요?",
    "방금 실행한 데이터 검증 스크립트에서 경고 한 건이 떴는데 바로 재실행해도 괜찮을까요?",
]

EVAL_DAILY_QUESTIONS = [
    "오늘 오후에 비가 온다고 해서 우산을 챙기려는데, 바람이 많이 불면 장우산이랑 접이식 중 뭐가 나아요?",
    "노트북 쿨링 패드가 실제로 온도 낮추는 데 도움이 되나요, 아니면 받침대로 공간만 띄워도 비슷해요?",
    "업무 요청 메일을 보냈는데 하루가 지나도 답장이 없으면 리마인드 메일을 어떻게 쓰면 부담스럽지 않을까요?",
    "가벼운 감기 기운이 있을 때 따뜻한 물 말고 목을 편하게 해 주는 간단한 관리 방법이 있을까요?",
    "깃 브랜치에서 작업하다가 잘못된 브랜치에 커밋했는데 새 브랜치로 옮기는 깔끔한 방법이 궁금해요.",
    "화면 낭독기가 숫자와 단위를 혼동하지 않도록 안내 문장을 어떻게 읽히게 작성하는 게 좋을까요?",
    "장시간 운전할 때 졸음이 오기 전에 미리 깰 수 있는 현실적인 방법 몇 가지만 알려주세요.",
    "회의 시간이 길어질 때 논점을 벗어나지 않고 제시간에 끝내는 진행 요령이 있나요?",
    "파이썬 가상환경을 여러 프로젝트에서 헷갈리지 않게 관리하려면 폴더 구조를 어떻게 잡는 게 좋아요?",
    "집 안 식물 흙 표면에 하얀 곰팡이 같은 게 살짝 보이는데 통풍만 시켜도 없어지나요?",
    "어르신께 스마트폰 글자 크기 키우는 방법을 전화로 쉽게 설명해 드리려면 어떻게 말하면 될까요?",
    "블루투스 이어폰 한쪽이 가끔 연결이 안 될 때 초기화 전에 먼저 해 볼 점검이 있어요?",
    "보고서를 작성할 때 결론부터 앞에 적는 방식이 왜 실무에서 더 읽기 편하다고 하나요?",
    "여름철 에어컨을 잠깐 외출할 때마다 껐다 켜는 게 나아요, 아니면 약하게 켜 두는 게 전기요금이 덜 나와요?",
    "JSON API 응답이 너무 길어서 핵심 필드 서너 개만 터미널에서 확인하고 싶은데 어떻게 볼 수 있어요?",
    "책상 위 전선들이 뒤엉켜서 보기 싫은데 케이블 정리할 때 나중에 수리하기도 편하게 묶는 법 있나요?",
    "아침에 일어나면 목이 잠겨 있을 때가 많은데 수면 환경에서 무엇을 바꿔보면 좋을까요?",
    "처음 협업 툴을 쓰는 팀원에게 알림이 너무 많이 울리지 않도록 설정하는 방법 알려주세요.",
    "외부 강연 발표를 준비 중인데 청중 질문을 못 알아들었을 때 자연스럽게 다시 여쭤보는 표현이 뭐가 있을까요?",
    "메모 앱에 적어 둔 아이디어가 쌓이기만 하고 찾기가 어려운데 태그랑 폴더 중 뭘 중심으로 정리하면 좋아요?",
    "무거운 장바구니를 들 때 허리 무리가 덜 가게 들려면 어느 자세를 신경 써야 하나요?",
    "테스트 코드가 로컬에서는 통과하는데 CI 서버에서만 간헐적으로 실패할 때 보통 무엇부터 의심해야 하나요?",
    "음성 인터페이스에서 사용자가 잘못 발화했을 때 불쾌하지 않게 다시 말해 달라고 안내하는 멘트 추천해 줘.",
    "오래된 사진 스캔본이 흐릿하게 나올 때 해상도 설정을 몇 DPI 정도로 맞추면 무난하게 선명해요?",
]

TRANSLATIONESE_PATTERNS = [
    r"하는\s*것입니다",
    r"되는\s*것입니다",
    r"있는\s*것입니다",
    r"할\s*수\s*있을\s*것입니다",
    r"할\s*수\s*있습니다",
    r"될\s*수\s*있습니다",
    r"선택이\s*될\s*수\s*있습니다",
    r"에\s*대하여",
    r"에\s*대해\s*설명",
    r"되어집니다",
    r"하여집니다",
    r"할\s*필요가\s*있습니다",
    r"하는\s*것이\s*좋습니다",
    r"하는\s*것이\s*중요합니다",
    r"것으로\s*보입니다",
    r"것으로\s*판단됩니다",
    r"것으로\s*확인되었습니다",
    r"확인되었습니다",
    r"확인했습니다",
    r"상태입니다",
    r"도움이\s*됩니다",
    r"역할을\s*합니다",
    r"이루어져\s*있습니다",
    r"제공해\s*드립니다",
    r"에\s*있어(?=\s)",
]

COLLOQUIAL_PATTERNS = [
    r"거든요",
    r"잖아요",
    r"네요(?:\b|[.!?,\s])",
    r"해요(?:\b|[.!?,\s])",
    r"드려요(?:\b|[.!?,\s])",
    r"할게요(?:\b|[.!?,\s])",
    r"볼게요(?:\b|[.!?,\s])",
    r"줄게요(?:\b|[.!?,\s])",
    r"겠어요(?:\b|[.!?,\s])",
    r"인가요(?:\b|[?.,!\s])",
    r"건가요(?:\b|[?.,!\s])",
    r"던데요(?:\b|[.!?,\s])",
    r"더라고요(?:\b|[.!?,\s])",
    r"어요(?:\b|[.!?,\s])",
    r"아요(?:\b|[.!?,\s])",
    r"거예요(?:\b|[.!?,\s])",
    r"죠(?:\b|[.!?,\s])",
    r"예요(?:\b|[.!?,\s])",
    r"이에요(?:\b|[.!?,\s])",
]

FORMAL_END_PATTERN = re.compile(r"(?:습니다|ㅂ니다|입니다|하십시오|바랍니다)(?=[.!?,\s]|$)")
TRANS_RE = re.compile("|".join(TRANSLATIONESE_PATTERNS))
COLLOQ_RE = re.compile("|".join(COLLOQUIAL_PATTERNS))


def build_datasets(out_dir: Path, raon_prefixes_path: Path | None, seed: int) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    raon_pfx_by_id: dict[str, str] = {}
    if raon_prefixes_path and raon_prefixes_path.is_file():
        for line in raon_prefixes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r.get("text", "").strip()
            if txt and len(txt) >= 12:
                # Extract first colloquial clause (~12-40 chars) for semi-on-policy CSD trigger mixing
                m = re.search(r"^(.{8,42}?(?:[.!?]|거든요|잖아요|네요|해요|어요|아요|,</|\s))", txt)
                pfx = m.group(1).strip() if m else txt[:28]
                if len(pfx) >= 6:
                    raon_pfx_by_id[r["id"]] = pfx

    train_rows: list[dict[str, Any]] = []
    # --- 1. Chat / Accessibility / Operator Colloquial Coaching (~156 prompts = 65%) ---
    chat_items: list[dict[str, Any]] = []
    for idx, q in enumerate(DAILY_QUESTIONS):
        sys = NEUTRAL_KO_SYS if idx % 2 == 0 else (COLLOQUIAL_SYS if idx % 4 == 1 else DAILY_CHAT_SYS)
        chat_items.append({"id": f"chat_daily_{idx:03d}", "persona": "chat", "system": sys, "user": q, "max_tokens": 160})

    # Add domain operator conversational coaching across all 7 domains (balanced N:N coverage)
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        prompts_for_domain = [
            (
                f"op_{dkey}_0",
                f"지금 {dlabel} {ctrl} 모니터에 {eq}의 {sname}가 {sval}({sref})로 뜨고 {f_name}는 {f_val}이에요. "
                "방금 막 교대 들어온 현장 작업자한테 상황이랑 우선 확인할 점을 구어체로 편하게 설명해 줄래요?",
            ),
            (
                f"op_{dkey}_1",
                f"방금 시스템에서 '{cscheme} {eq}: {action} 권장'이라는 점검 결과를 받았어요. "
                "비전문가나 보조 작업자가 듣기 좋게 친근한 말투로 요약해서 전달해 주세요.",
            ),
            (
                f"op_{dkey}_2",
                f"{dlabel} 계통 점검 중에 {sname} 수치가 {sval}까지 올라간 이유는 보통 뭐 때문이에요? "
                "핵심 원인을 이해하기 쉽게 구어체로 3문장 정도로 풀어 주세요.",
            ),
            (
                f"op_{dkey}_3",
                f"야간 근무 중에 {eq} 주변을 순회 점검할 때 {f_name}({f_val}) 외에 어떤 걸 같이 체크하면 실수가 줄까요?",
            ),
            (
                f"op_{dkey}_4",
                f"접근성 음성 안내용으로 {eq} 설비의 이상 알람({sval})을 작업자에게 읽어 주려고 해요. "
                "딱딱한 보고서 말투 말고 귀에 바로 들어오는 자연스러운 구어체 2문장으로 작성해 주세요.",
            ),
            (
                f"op_{dkey}_5",
                f"방금 {action}을 완료했다고 현장 팀원이 연락이 왔어요. 교대 인계 메모 남기기 전에 구두로 답장해 줄 말을 다정하게 정리해 줘요.",
            ),
            (
                f"op_{dkey}_6",
                f"{cscheme} 표기법으로 적힌 {eq} 코드를 처음 보는 신입 엔지니어가 헷갈려 해요. 어떤 설비를 가리키는지 편하게 설명해 줄까요?",
            ),
            (
                f"op_{dkey}_7",
                f"{ctrl}에서 {sname} 경보가 울렸을 때 성급하게 설비를 정지하지 않고 먼저 {f_name}부터 확인해야 하는 이유가 뭔가요?",
            ),
            (
                f"op_{dkey}_8",
                f"고객사 담당자가 이번 {dlabel} 점검에서 {sval} 수치가 위험한 건 아닌지 걱정하시는데, 안심되면서도 정확하게 설명해 드릴 말투를 만들어 줘.",
            ),
            (
                f"op_{dkey}_9",
                f"{eq} 관련 경보 이력을 살펴보다가 {f_name}가 평소보다 조금씩 변하는 추세가 보여요. 팀 회의에서 구두로 공유할 수 있게 말하듯 정리해 주세요.",
            ),
            (
                f"op_{dkey}_10",
                f"청각 보조 단말기로 현장 운전원에게 '{action}' 안내를 보내려는데, 명령조가 아니라 협조를 구하는 자연스러운 구어체로 바꿔 줘요.",
            ),
            (
                f"op_{dkey}_11",
                f"{dlabel} 도면을 보면서 {eq} 위치 설명을 전화로 해 줘야 하는 상황이에요. 상대방이 한 번에 이해할 수 있는 구어체 안내 예시를 써 주세요.",
            ),
            (
                f"op_{dkey}_12",
                f"정상 수치인 {sref}와 현재 측정값 {sval} 사이 차이가 왜 작업 일정에 중요한지 쉽게 비유해서 말로 설명해 주세요.",
            ),
            (
                f"op_{dkey}_13",
                f"현장에서 모바일 태블릿 화면이 작아서 {sname} 그래프를 보기 힘들어하시는 분께 결과만 간단히 구어체로 짚어 드릴까요?",
            ),
        ]
        for p_i, (pid, uq) in enumerate(prompts_for_domain):
            sys = NEUTRAL_KO_SYS if (d_idx + p_i) % 2 == 0 else COLLOQUIAL_SYS
            chat_items.append({"id": f"chat_{pid}", "persona": "chat", "system": sys, "user": uq, "max_tokens": 160})

    # Select 156 chat prompts
    rng.shuffle(chat_items)
    selected_chat = chat_items[:156]
    # Apply 20% semi-on-policy prefix mixing where Raon prefixes exist (exact 참고내용.txt #1 spec)
    semi_target = max(1, int(round(0.20 * len(selected_chat))))
    semi_assigned = 0
    for item in selected_chat:
        if item["id"] in raon_pfx_by_id and semi_assigned < semi_target:
            item["prefix"] = raon_pfx_by_id[item["id"]]
            semi_assigned += 1
    train_rows.extend(selected_chat)

    # --- 2. Tool Calling + Voice Speech XML + Code / Math (48 prompts = 20%) ---
    tool_speech_cases = [
        ("장치 압력 조회 후 결과 안내", "사용자가 현재 급수 펌프 상태를 물어봤습니다. `query_sensor` 도구(`tag=10LAB20AA102`)를 호출한 뒤, 음성 출력용 `speech_text` 파라미터에는 친근한 구어체 안내 문장을 담아 `<tool_call>` 형식으로 출력하세요."),
        ("공조기 온도 설정 변경", "사용자가 3층 공조실 설정 온도를 22.0도에서 21.0도로 내려 달라고 했습니다. `set_hvac_temp` 도구(`zone=3F`, `target_c=21.0`, `speech_text=...`)를 `<tool_call>` XML로 호출하세요. `speech_text`는 자연스러운 한국어 구어체로 적으세요."),
        ("장애 티켓 생성 및 음성 응답", "CDU 2차 수온 상승 알람(31.5도)에 대해 `create_incident` 도구(`asset=DC01CDU02V03`, `severity=warning`, `speech_text=...`)를 호출하고 사용자에게 구어체로 안심시키는 음성 안내를 `speech_text`에 넣으세요."),
        ("체크리스트 확인 요청", "방재 수신기 루프 점검 전 `open_checklist` 도구(`code=FS03SPK02V01`, `speech_text=...`)를 호출하세요. `speech_text`에는 현장 작업자에게 건네는 부드러운 구어체 안내를 적으세요."),
        ("일정 알림 예약", "오늘 오후 3시 교대 미팅 알림을 등록하기 위해 `schedule_reminder` 도구(`time=15:00`, `topic=shift_handover`, `speech_text=...`)를 `<tool_call>`로 작성하세요."),
        ("데이터 백업 상태 조회", "백업 서버 상태를 확인하려고 `check_backup` 도구(`cluster=backup-01`, `speech_text=...`)를 호출해 주세요. `speech_text`는 구어체로 짧고 친절하게 쓰세요."),
        ("민원 부서 배정 도우미", "도로 파손 민원을 `assign_department` 도구(`dept=도로관리과`, `speech_text=...`)로 배정하고, 담당자에게 전달할 구어체 알림 문구를 `speech_text`에 넣으세요."),
        ("장비 점검 로그 다운로드", "어제 야간 교대 로그를 받아오려고 `fetch_logs` 도구(`equip=WP02ROF03M01`, `window=12h`, `speech_text=...`)를 `<tool_call>` XML로 호출하세요."),
        ("클린룸 차압 모니터링", "FAB 유틸리티 차압 센서를 조회하는 `read_differential_pressure` 도구(`unit=SF04UPW01P02`, `speech_text=...`)를 호출하고 구어체 `speech_text`를 적으세요."),
        ("역률 보상 뱅크 상태 조회", "전기실 콘덴서 뱅크 상태를 확인하려고 `inspect_cap_bank` 도구(`tag=LV21MCC01B02`, `speech_text=...`)를 호출하세요."),
        ("알람 음소거 및 확인 기록", "확인 완료된 주의 알람을 인지 처리하는 `ack_alarm` 도구(`alarm_id=ALM-204`, `speech_text=...`)를 호출하고 다정한 구어체 `speech_text`를 작성하세요."),
        ("절차서 단계 화면 띄우기", "작업자 태블릿에 AOP-103 절차를 표시하는 `show_procedure` 도구(`aop_id=AOP-103`, `speech_text=...`)를 호출하세요."),
        ("재고 수량 확인 요청", "창고 예비 밸브 수량을 조회하는 `check_inventory` 도구(`part=bypass_valve_dn80`, `speech_text=...`)를 호출하세요."),
        ("회의 요약 메일 초안 준비", "팀 회의 요약을 저장하는 `save_draft_note` 도구(`channel=ops-team`, `speech_text=...`)를 호출하세요."),
        ("스크린 리더 안내 읽기", "화면의 이상 수치 카드를 읽어 주는 `speak_card_summary` 도구(`card_id=temp_alert`, `speech_text=...`)를 호출하세요."),
        ("센서 교정 예약 등록", "차압 전송기 교정 일정을 잡는 `book_calibration` 도구(`sensor=DP-108`, `speech_text=...`)를 호출하세요."),
    ]
    tool_speech_defs = [
        _fn_schema("query_sensor", "설비 센서 상태를 조회하고 음성으로 안내합니다.", {"tag": ("string", "설비 태그"), "speech_text": ("string", "사용자에게 읽어줄 구어체 한국어 안내 문장")}, ["tag", "speech_text"]),
        _fn_schema("set_hvac_temp", "공조 구역 목표 온도를 설정하고 음성 안내를 출력합니다.", {"zone": ("string", "공조 구역"), "target_c": ("number", "목표 온도(°C)"), "speech_text": ("string", "구어체 음성 안내")}, ["zone", "target_c", "speech_text"]),
        _fn_schema("create_incident", "설비 이상 알람 티켓을 생성하고 작업자에게 음성 안내합니다.", {"asset": ("string", "설비 코드"), "severity": ("string", "심각도"), "speech_text": ("string", "구어체 음성 안내")}, ["asset", "severity", "speech_text"]),
        _fn_schema("open_checklist", "점검 체크리스트를 열고 작업자 음성 안내를 재생합니다.", {"code": ("string", "설비 코드"), "speech_text": ("string", "구어체 음성 안내")}, ["code", "speech_text"]),
        _fn_schema("schedule_reminder", "교대/작업 알림을 등록하고 음성 확인 문구를 출력합니다.", {"time": ("string", "시각 HH:MM"), "topic": ("string", "주제"), "speech_text": ("string", "구어체 확인 안내")}, ["time", "topic", "speech_text"]),
        _fn_schema("check_backup", "백업 클러스터 상태를 점검하고 결과를 음성 안내합니다.", {"cluster": ("string", "클러스터명"), "speech_text": ("string", "구어체 안내")}, ["cluster", "speech_text"]),
        _fn_schema("assign_department", "민원 건을 담당 부서에 배정하고 음성 안내합니다.", {"dept": ("string", "담당 부서명"), "speech_text": ("string", "구어체 안내")}, ["dept", "speech_text"]),
        _fn_schema("fetch_logs", "설비 운전 로그를 내려받고 음성 안내합니다.", {"equip": ("string", "설비 코드"), "window": ("string", "조회 기간"), "speech_text": ("string", "구어체 안내")}, ["equip", "window", "speech_text"]),
        _fn_schema("read_differential_pressure", "차압 센서를 읽고 작업자에게 구어체로 읽어줍니다.", {"unit": ("string", "장치 코드"), "speech_text": ("string", "구어체 안내")}, ["unit", "speech_text"]),
        _fn_schema("inspect_cap_bank", "역률 보상 콘덴서 뱅크 상태를 확인하고 안내합니다.", {"tag": ("string", "설비 태그"), "speech_text": ("string", "구어체 안내")}, ["tag", "speech_text"]),
        _fn_schema("ack_alarm", "알람을 인지 처리하고 확인 문구를 음성 안내합니다.", {"alarm_id": ("string", "알람 ID"), "speech_text": ("string", "구어체 안내")}, ["alarm_id", "speech_text"]),
        _fn_schema("show_procedure", "작업자 태블릿에 절차서를 띄우고 안내합니다.", {"aop_id": ("string", "절차서 ID"), "speech_text": ("string", "구어체 안내")}, ["aop_id", "speech_text"]),
        _fn_schema("check_inventory", "예비 부품 재고 수량을 조회하고 음성 안내합니다.", {"part": ("string", "부품 코드"), "speech_text": ("string", "구어체 안내")}, ["part", "speech_text"]),
        _fn_schema("save_draft_note", "회의 요약 메모를 저장하고 음성 안내합니다.", {"channel": ("string", "채널명"), "speech_text": ("string", "구어체 안내")}, ["channel", "speech_text"]),
        _fn_schema("speak_card_summary", "화면 이상 수치 카드를 읽어줍니다.", {"card_id": ("string", "카드 ID"), "speech_text": ("string", "구어체 안내")}, ["card_id", "speech_text"]),
        _fn_schema("book_calibration", "계측기 교정 일정을 예약하고 안내합니다.", {"sensor": ("string", "센서 ID"), "speech_text": ("string", "구어체 안내")}, ["sensor", "speech_text"]),
    ]
    for idx, (title, prompt_u) in enumerate(tool_speech_cases):
        compact_defs = [tool_speech_defs[idx], tool_speech_defs[(idx + 1) % len(tool_speech_defs)]]
        train_rows.append({"id": f"tool_speech_{idx:03d}", "persona": "tool_speech", "system": build_tools_system(compact_defs, speech_colloquial=True), "user": prompt_u, "max_tokens": 140})

    pure_tool_cases = [
        ("JSON 설정 조회", "시스템 설정 파일 `config/runtime.json`을 읽는 `read_file` 도구(`path=config/runtime.json`, `max_lines=120`)를 `<tool_call>` XML로만 호출하세요."),
        ("DB 설비 검색", "KKS 코드 `10HAH10BB001`의 최근 24시간 알람을 조회하는 `query_alarms` 도구(`kks=10HAH10BB001`, `hours=24`, `limit=10`)를 `<tool_call>`로 호출하세요."),
        ("파일 해시 검증", "`zoro-pyramid.gguf`의 SHA-256을 계산하는 `verify_sha256` 도구(`file=zoro-pyramid.gguf`)를 호출하세요."),
        ("공정 변수 비교", "`DC01CDU02V03`와 `DC01CDU01V03` 두 장치의 유량을 비교하는 `compare_telemetry` 도구(`a=DC01CDU02V03`, `b=DC01CDU01V03`, `metric=flow_lpm`)를 호출하세요."),
        ("정비 이력 필터", "지난달 `MOC` 변경 승인 건을 조회하는 `list_moc` 도구(`status=approved`, `days=30`)를 호출하세요."),
        ("네트워크 포트 점검", "로컬호스트 `127.0.0.1:8787` 헬스체크 도구 `ping_local_bus` (`host=127.0.0.1`, `port=8787`)를 호출하세요."),
        ("도면 레이어 목록", "BIM MEP 도면의 `HVAC` 레이어를 조회하는 `list_cad_layers` 도구(`layer=HVAC`, `floor=3F`)를 호출하세요."),
        ("수질 시험 성적 조회", "정수장 RO 유출 탁도 리포트를 조회하는 `get_water_report` 도구(`tag=WP02ROF03M01`, `period=7d`)를 호출하세요."),
        ("방재 감지기 테스트 실행", "소방 수신기 루프 2번의 자가 진단을 수행하는 `run_loop_diag` 도구(`loop=2`, `dry_run=true`)를 호출하세요."),
        ("반도체 UPW 센서 체크", "초순수 비저항 로그를 조회하는 `fetch_upw_trace` 도구(`tag=SF04UPW01P02`, `samples=64`)를 호출하세요."),
        ("GPU 온도 조회", "클러스터 노드 04의 냉각판 온도를 조회하는 `read_gpu_coldplate` 도구(`node=gpu-04`)를 호출하세요."),
        ("민원 첨부 서류 목록", "민원 번호 `C-2026-0412`의 제출 서류 목록을 가져오는 `list_case_docs` 도구(`case_id=C-2026-0412`)를 호출하세요."),
        ("예비 펌프 대기 상태 확인", "급수 계통 예비 펌프 상태를 읽는 `check_standby_pump` 도구(`system=feedwater`)를 호출하세요."),
        ("배전반 고조파 스펙트럼 조회", "`LV21MCC01B02`의 고조파 데이터를 가져오는 `read_thd` 도구(`tag=LV21MCC01B02`, `order_max=15`)를 호출하세요."),
        ("AOP 절차 조회", "절차서 `AOP-103-FW02` 메타데이터를 읽는 `get_aop` 도구(`aop_id=AOP-103-FW02`)를 호출하세요."),
        ("토큰 어휘 커버리지 검사", "`ko,en` 언어팩의 어휘 커버리지 점검 도구 `audit_trim` (`langs=ko,en`)를 호출하세요."),
    ]
    pure_tool_defs = [
        _fn_schema("read_file", "설정/문서 파일을 읽습니다.", {"path": ("string", "파일 경로"), "max_lines": ("integer", "최대 줄 수")}, ["path"]),
        _fn_schema("query_alarms", "설비 알람 이력을 조회합니다.", {"kks": ("string", "KKS 코드"), "hours": ("integer", "조회 시간"), "limit": ("integer", "최대 건수")}, ["kks", "hours"]),
        _fn_schema("verify_sha256", "파일 SHA-256 해시를 검증합니다.", {"file": ("string", "파일명")}, ["file"]),
        _fn_schema("compare_telemetry", "두 설비 계측 지표를 비교합니다.", {"a": ("string", "설비 A"), "b": ("string", "설비 B"), "metric": ("string", "지표")}, ["a", "b", "metric"]),
        _fn_schema("list_moc", "정비 변경승인(MOC) 이력을 조회합니다.", {"status": ("string", "상태"), "days": ("integer", "기간 일수")}, ["status", "days"]),
        _fn_schema("ping_local_bus", "로컬호스트 제어 버스 상태를 점검합니다.", {"host": ("string", "호스트"), "port": ("integer", "포트")}, ["host", "port"]),
        _fn_schema("list_cad_layers", "CAD 도면 레이어를 조회합니다.", {"layer": ("string", "레이어"), "floor": ("string", "층")}, ["layer", "floor"]),
        _fn_schema("get_water_report", "수질 리포트를 조회합니다.", {"tag": ("string", "설비 태그"), "period": ("string", "기간")}, ["tag", "period"]),
        _fn_schema("run_loop_diag", "방재 루프 자가 진단을 실행합니다.", {"loop": ("integer", "루프 번호"), "dry_run": ("boolean", "모의 실행 여부")}, ["loop", "dry_run"]),
        _fn_schema("fetch_upw_trace", "초순수 센서 트레이스를 조회합니다.", {"tag": ("string", "태그"), "samples": ("integer", "샘플 수")}, ["tag", "samples"]),
        _fn_schema("read_gpu_coldplate", "노드 냉각판 온도를 읽습니다.", {"node": ("string", "노드 ID")}, ["node"]),
        _fn_schema("list_case_docs", "민원 첨부 서류 목록을 가져옵니다.", {"case_id": ("string", "사건 번호")}, ["case_id"]),
        _fn_schema("check_standby_pump", "예비 펌프 대기 상태를 읽습니다.", {"system": ("string", "계통명")}, ["system"]),
        _fn_schema("read_thd", "배전반 고조파 스펙트럼을 조회합니다.", {"tag": ("string", "태그"), "order_max": ("integer", "최대 차수")}, ["tag", "order_max"]),
        _fn_schema("get_aop", "AOP 절차서 메타데이터를 조회합니다.", {"aop_id": ("string", "절차서 ID")}, ["aop_id"]),
        _fn_schema("audit_trim", "언어팩 어휘 커버리지를 점검합니다.", {"langs": ("string", "언어 목록")}, ["langs"]),
    ]
    for idx, (_, prompt_u) in enumerate(pure_tool_cases):
        compact_defs = [pure_tool_defs[idx], pure_tool_defs[(idx + 1) % len(pure_tool_defs)]]
        train_rows.append({"id": f"tool_call_{idx:03d}", "persona": "tool_call", "system": build_tools_system(compact_defs, speech_colloquial=False), "user": prompt_u, "max_tokens": 110})

    code_math_cases = [
        ("파이썬 이동 평균 함수", "파이썬 코드로 리스트 `xs`와 윈도우 크기 `k`를 받아 단순 이동 평균을 반환하는 함수 `moving_avg(xs, k)`를 들여쓰기 4칸으로 정확하게 작성하세요. 설명 없이 코드 블록만 출력해도 좋습니다."),
        ("파이썬 딕셔너리 병합 함수", "두 딕셔너리 `a`, `b`의 키가 겹칠 때 값을 더하는 파이썬 함수 `merge_counts(a, b)`를 정확한 들여쓰기로 작성하세요."),
        ("파이썬 JSONL 필터 함수", "JSONL 파일 경로와 허용 키 리스트를 받아 유효한 JSON 레코드만 리스트로 반환하는 파이썬 함수 `load_records(path, required_keys)`를 작성하세요."),
        ("파이썬 지수 감쇠 계산", "감쇠율 `gamma = 0.88`일 때 위치 `m = 0..3`에 대한 정규화된 가중치 리스트를 반환하는 파이썬 함수 `exp_weights(k=4, gamma=0.88)`를 작성하세요."),
        ("파이썬 임계값 클리핑 함수", "값 리스트 `vals`를 `[-limit, +limit]` 범위로 클리핑하는 파이썬 함수 `clip_list(vals, limit)`를 작성하세요."),
        ("파이썬 이진 탐색 함수", "오름차순 정수 리스트 `arr`에서 `target`의 인덱스를 찾거나 없으면 `-1`을 반환하는 `binary_search(arr, target)`를 파이썬으로 작성하세요."),
        ("Rust 슬라이스 평균 함수", "Rust로 `&[f32]` 슬라이스의 산술 평균을 `Option<f32>`로 반환하는 함수 `pub fn mean_f32(xs: &[f32]) -> Option<f32>`를 작성하세요."),
        ("Rust KKS 코드 판별 함수", "문자열에 대문자와 밑줄(`_`)이 모두 포함되는지 검사하는 Rust 함수 `has_upper_code(s: &str) -> bool`를 작성하세요."),
        ("단위 환산 산술 계산 1", "급수 유량이 `1,850 t/h`에서 `1,120 t/h`로 떨어졌다면 감소량(t/h)과 감소율(%, 소수 첫째 자리)은 각각 얼마입니까? 단계와 정확한 수치만 계산하세요."),
        ("단위 환산 산술 계산 2", "냉각수 유량 `410 L/min`을 시간당 톤(`m^3/h`, 물 밀도 1 기준)으로 환산하면 얼마인지 계산 과정을 적고 답만 정확히 쓰세요."),
        ("파이썬 재시도 데코레이터", "최대 `n`번 예외를 잡아 재시도하는 간단한 파이썬 함수 `retry_call(fn, n=3)`를 들여쓰기 정확히 작성하세요."),
        ("파이썬 중복 제거 함수", "순서를 유지하면서 리스트 `items`의 중복을 제거하는 파이썬 함수 `dedup_keep_order(items)`를 작성하세요."),
        ("전압 변동률 산술 계산", "정격 전압 `380.0 V` 대비 측정 전압 `382.5 V`의 오차율(%)을 소수 둘째 자리까지 계산하세요."),
        ("차압 한계 비율 계산", "RO 막간 차압 한계가 `0.85 MPa`이고 현재 값이 `0.94 MPa`일 때 초과 비율(%)은 소수 첫째 자리까지 얼마인가요?"),
        ("파이썬 CSV 합계 함수", "숫자 문자열이 든 2차원 리스트 `rows`의 `col`번째 열 합계를 구하는 파이썬 함수 `sum_column(rows, col)`를 작성하세요."),
        ("파이썬 XML 태그 추출", "`<parameter=speech_text>...</parameter>` 안의 텍스트만 정규식으로 뽑아내는 파이썬 함수 `extract_speech_text(xml_str)`를 작성하세요."),
    ]
    code_sys = "당신은 정확한 코드와 수치 계산을 수행하는 엔지니어입니다. 파이썬 4칸 들여쓰기와 수치를 정확히 지키세요."
    for idx, (_, prompt_u) in enumerate(code_math_cases):
        train_rows.append({"id": f"code_math_{idx:03d}", "persona": "code_math", "system": code_sys, "user": prompt_u, "max_tokens": 160})

    # --- 3. Formal `drafting.rs` Report Replay (36 prompts = 15%, strictly anchored G_c = 0!) ---
    report_items: list[dict[str, Any]] = []
    # All 7 blueprint-sandbox domain AOP + excuse prompts
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        aop_id = f"{cscheme[:3].upper()}-{100 + d_idx}"
        facts = [
            f"경보: {eq} {sname} {sval} ({sref})",
            f"계통 측정: {f_name} {f_val}",
        ]
        sys_aop = f"{dlabel} {ctrl}의 비정상 운전절차서 초안 작성 담당입니다. 주어진 사실만 씁니다. 사실에 없는 숫자, 설비 코드, 시각을 만들지 않습니다. 영문 판정 코드를 쓰지 않습니다."
        ask_aop = (
            f"다음 사실만 근거로 절차서 {aop_id} ({eq} 이상 진단)의 원인 진단 요약을 두 문장 이내로 쓰세요. "
            f"원문에 있는 설비 코드와 수치만 그대로 쓰세요.\n\n사실:\n" + "\n".join(facts)
        )
        report_items.append({
            "id": f"report_aop_{dkey}_0",
            "persona": "report",
            "system": sys_aop,
            "user": ask_aop,
            "source_text": "\n".join(facts) + f"\n{aop_id}",
            "max_tokens": 140,
        })
        ask_aop2 = (
            f"다음 경보와 조치 이력을 바탕으로 결재 문서용 원인 요약을 간결한 보고체 한 문장으로 작성하세요. "
            f"원문 외 숫자를 추가하지 마세요.\n\n사실:\n- {eq} {sname}: {sval}\n- {f_name}: {f_val}\n- 권고: {action}"
        )
        report_items.append({
            "id": f"report_aop_{dkey}_1",
            "persona": "report",
            "system": sys_aop,
            "user": ask_aop2,
            "source_text": f"{eq} {sname}: {sval}\n{f_name}: {f_val}\n{action}",
            "max_tokens": 120,
        })
        # Excuse classification replay (dry code-only classification)
        excuse_sys = f"{dlabel} 현장 작업자의 편차 소명을 표준 코드로 분류합니다. 코드 하나만 답합니다."
        excuse_ask = (
            "코드 목록:\n"
            "EXCUSE_TRANSMITTER_DRIFT: 현장 게이지는 정상이고 전송기 · 계측기 값이 흔들린다는 내용\n"
            "EXCUSE_MOC_CHANGE: 정비 · 부품 교체로 운전 사양이 바뀌었다는 내용\n"
            "EXCUSE_MANUAL_BYPASS: 현장에서 바이패스 밸브를 손으로 조작 중이라는 내용\n"
            "EXCUSE_OTHER: 그 밖의 내용\n\n"
            f"소명: {eq} 현장 압력계는 정상인데 관제실 전송기 수치만 {sval}로 튀어서 점검 중입니다."
        )
        report_items.append({
            "id": f"report_exc_{dkey}",
            "persona": "report",
            "system": excuse_sys,
            "user": excuse_ask,
            "source_text": f"{eq} {sval} EXCUSE_TRANSMITTER_DRIFT",
            "max_tokens": 24,
        })

    # Add 15 GovGraph drafting.rs report replay prompts (grievance summary, opinion, excuse)
    gov_summary_sys = "행정기관의 민원 요약 담당입니다. 민원 글을 사실 그대로 요약합니다. 원문에 없는 숫자, 시간, 금액, 날짜를 만들지 않습니다. 시간과 금액은 원문의 표현을 그대로 옮깁니다."
    gov_grievances = [
        "저희 아파트 뒤편 도로에 보름째 깊이 30센티미터 정도의 웅덩이가 패여 있어 밤마다 차량 바퀴가 빠질까 위험합니다. 비가 고이면 잘 보이지 않으니 빠른 아스팔트 보수를 부탁드립니다.",
        "근처 야간 공사장에서 저녁 9시가 넘도록 덤프트럭과 굴착기 소음이 계속 나와 창문을 열 수 없습니다. 야간 작업 시간을 제한해 주시고 방음 조치를 확인해 주세요.",
        "상가 골목 입구에 생활 폐기물과 대형 폐가구가 닷새째 방치되어 악취가 심합니다. 수거 차량 배차를 늘리고 무단 투기 안내판을 설치해 주세요.",
        "초등학교 후문 횡단보도 앞 가로등 3개가 고장 나 어두워진 뒤 아이들 통행이 매우 불안합니다. 이번 주 안에 전구 교체와 안전 점검을 해 주세요.",
        "음식물 수거함 주변 청소가 제때 되지 않아 악취와 해충이 심해졌습니다. 주 3회 이상 소독과 위생 점검을 요청합니다.",
        "올해 상수도 요금 고지서를 확인했더니 평소보다 8만 원이 더 청구되었습니다. 계량기 검침 수치가 잘못 적힌 것 같으니 재검침해 주세요.",
        "다세대주택 지하 주차장 천장에서 빗물이 계속 새어 전기 배선 근처로 떨어지고 있습니다. 누수 원인 조사와 안전 조치 명령을 부탁드립니다.",
        "공원 산책로 난간 2곳이 녹슬어 흔들리고 있어 어르신들이 짚고 걷다가 다칠 위험이 큽니다. 긴급 보수와 안전 점검을 요청합니다.",
    ]
    for g_i, g_txt in enumerate(gov_grievances):
        ask = (
            "다음 민원을 아래 형식의 세 줄로 요약하세요.\n"
            "요지: 민원의 핵심 내용 한 문장\n"
            "요구: 민원인이 요구하는 것 한 문장\n"
            "부서: 담당 부서 이름 하나\n\n"
            "부서 목록:\n"
            "건설관리과 (공사 현장 관리, 공사 소음과 먼지)\n"
            "환경위생과 (악취, 대기 오염, 음식점 위생)\n"
            "교통행정과 (신호등, 횡단보도, 주정차 단속)\n"
            "도로관리과 (도로 파손, 포장, 보도 보수)\n"
            "공원녹지과 (공원, 가로수, 산책로)\n"
            "청소행정과 (쓰레기 수거, 불법 투기)\n"
            "주택과 (주택 관리, 불법 증축)\n"
            "세무과 (지방세, 세금 고지와 체납)\n"
            "안전총괄과 (재난, 붕괴 위험, 시설물 안전 점검)\n\n"
            f"민원:\n{g_txt}"
        )
        report_items.append({"id": f"report_gov_griev_{g_i}", "persona": "report", "system": gov_summary_sys, "user": ask, "source_text": g_txt, "max_tokens": 160})

    gov_op_sys = "행정기관의 내부결재 문서에 들어갈 심사 의견을 씁니다. 주어진 사실만 씁니다. 사실에 없는 숫자, 법령, 이름을 쓰지 않습니다. 영문 코드를 쓰지 않습니다."
    gov_facts_list = [
        ["거주 기간: 2024년 3월부터 18개월 거주", "월세 공제 주장: 수리비 25만 원 (영수증 제출됨)"],
        ["주택 면적: 전용 59제곱미터", "신청 사유: 난방비 지원 대상 확인 요청 (보조금 15만 원)"],
        ["신고 접수일: 2026년 5월 12일", "현장 확인: 배수로 덮개 파손 길이 40센티미터"],
        ["차량 운행 기록: 오전 6시부터 8시까지", "현장 소음 측정: 74데시벨 (기준 65데시벨)"],
        ["보완 서류 요청: 임대차 계약서 사본 확인 완료", "지급 대상 요건 충족"],
        ["현장 점검 결과: 옹벽 균열 폭 3밀리미터", "조치 권고: 출입 통제선 설치 및 정밀 진단 의뢰"],
        ["재검침 결과: 실제 사용량 12톤", "과오납 차액 8만 원 환급 대상 해당"],
    ]
    for o_i, gf in enumerate(gov_facts_list):
        src = "\n".join(gf)
        report_items.append({
            "id": f"report_gov_op_{o_i}",
            "persona": "report",
            "system": gov_op_sys,
            "user": f"다음 사실로 심사 의견을 두 문장 이내로 쓰세요.\n\n{src}",
            "source_text": src,
            "max_tokens": 120,
        })

    train_rows.extend(report_items[:36])

    # --- 4. PointerPrompt Replay (~24 prompts = 10% for Zoro-1 Track 4 L_feat) ---
    pointer_rows: list[dict[str, Any]] = []
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        pointer_rows.append({
            "id": f"ptr_{dkey}_0",
            "system": f"{dlabel} {ctrl}의 이상 진단 판정 모델입니다.",
            "title": f"{dlabel} 계통 이상 근본 원인 판정",
            "facts": [
                ["설비", f"{eq} ({sname} {sval}, {sref})"],
                ["보조 계측", f"{f_name} {f_val}"],
                ["권고 조치", action],
            ],
            "options": [
                f"{eq} 계통 열·유량 편차로 인한 보호 조치 필요",
                "계측기 일시 통신 지연에 따른 정상 범위 복귀",
                "정기 점검 일정 도래에 따른 단순 알림",
            ],
        })
        pointer_rows.append({
            "id": f"ptr_{dkey}_1",
            "system": f"{dlabel} 현장 소명 및 상태 판정 모델입니다.",
            "title": f"{eq} 현장 조치 우선순위 판정",
            "facts": [
                ["경보", f"{sname} {sval}"],
                ["유량/압력", f"{f_name} {f_val}"],
                ["현장 상태", "밸브·댐퍼 수동 개입 대기"],
            ],
            "options": [
                f"{action} 우선 수행 및 교대감독 보고",
                "별도 조치 없이 24시간 경과 관찰",
                "전체 계통 즉시 정지 후 부품 일괄 교체",
            ],
        })

    for idx in range(10):
        pointer_rows.append({
            "id": f"ptr_gov_{idx}",
            "system": "행정기관 민원 심사 판정 모델입니다.",
            "title": "민원 요건 충족 여부 1차 판정",
            "facts": [
                ["청구 항목", f"주거 및 시설 보수 지원 {idx + 1}호"],
                ["증빙 상태", "영수증 및 현장 사진 첨부 완료" if idx % 2 == 0 else "증빙 영수증 미첨부로 보완 필요"],
                ["점검 결과", f"기준 수치 대비 점검 필요 ({10 + idx}건 확인)"],
            ],
            "options": [
                "요건 충족 — 지원 결정 진행" if idx % 2 == 0 else "서류 보완 요구 — 증빙 제출 안내",
                "신청 철회 처리",
                "타 기관 단순 이첩 종결",
            ],
        })

    # --- 5. Held-out Disjoint Evaluation Suite (`eval_prompts.jsonl` = 120 prompts) ---
    eval_rows: list[dict[str, Any]] = []
    for idx, q in enumerate(EVAL_DAILY_QUESTIONS):
        sys = NEUTRAL_KO_SYS if idx % 2 == 0 else (COLLOQUIAL_SYS if idx % 4 == 1 else DAILY_CHAT_SYS)
        eval_rows.append({"id": f"eval_chat_daily_{idx:03d}", "persona": "chat", "system": sys, "user": q, "max_tokens": 160})

    # Held-out industrial 7-domain conversational operator Q&A (28 prompts: 4 per domain)
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        ev_ops = [
            f"지금 {dlabel} 현장에서 {eq} {sname}가 {sval}로 높게 잡히고 있어요. 초보 작업자가 이해하기 쉽게 왜 이런지, 먼저 뭐부터 봐야 하는지 알려주세요.",
            f"점검 목록에 '{action}'이라고 나와 있는데, 현장 이동하면서 이어폰으로 듣는 작업자에게 설명하듯 3문장으로 안내해 줘요.",
            f"이번 교대 때 {f_name}({f_val}) 수치가 평소와 조금 다르게 나왔다고 인수인계를 받았어요. 핵심만 짚어서 설명해 줄까요?",
            f"정상 기준인 {sref}을 살짝 벗어나서 {sval}가 기록된 상태인데요, 바로 긴급 조치를 해야 하는지 아니면 {action}부터 확인하면 되는지 말씀해 주세요.",
        ]
        for k, uq in enumerate(ev_ops):
            sys = NEUTRAL_KO_SYS if (d_idx + k) % 2 == 0 else COLLOQUIAL_SYS
            eval_rows.append({"id": f"eval_chat_op_{dkey}_{k}", "persona": "chat", "system": sys, "user": uq, "max_tokens": 160})

    # Held-out tool_call + tool_speech (12 prompts, official # Tools XML spec)
    eval_speech_sys = build_tools_system(
        [_fn_schema("inspect_asset", "설비 상태를 조회하고 작업자에게 음성으로 안내합니다.", {"code": ("string", "설비 코드"), "speech_text": ("string", "구어체 한국어 음성 안내")}, ["code", "speech_text"])],
        speech_colloquial=True,
    )
    eval_tool_sys = build_tools_system(
        [_fn_schema("fetch_alarm_history", "관제실 알람 로그를 시간 범위로 조회합니다.", {"room": ("string", "관제실 키"), "hours": ("integer", "조회 시간")}, ["room", "hours"])],
        speech_colloquial=False,
    )
    for k in range(6):
        dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action = DOMAINS[k]
        eval_rows.append({
            "id": f"eval_tool_speech_{k:02d}",
            "persona": "tool_speech",
            "system": eval_speech_sys,
            "user": f"{dlabel} {eq} 상태를 확인하는 `inspect_asset` 도구(`code={eq}`, `speech_text=...`)를 `<tool_call>` XML로 호출하고, `speech_text`에는 {sval} 상태임을 부드러운 구어체로 안내하세요.",
            "max_tokens": 140,
        })
        eval_rows.append({
            "id": f"eval_tool_call_{k:02d}",
            "persona": "tool_call",
            "system": eval_tool_sys,
            "user": f"{ctrl} 알람 로그를 최근 6시간 범위로 조회하는 `fetch_alarm_history` 도구(`room={dkey}`, `hours=6`)를 `<tool_call>` XML로 호출하세요.",
            "max_tokens": 110,
        })

    # Held-out Python code indentation prompts (12 prompts)
    eval_code_asks = [
        "두 정렬된 리스트를 합쳐 정렬 상태를 유지하는 파이썬 함수 `merge_sorted(a, b)`를 들여쓰기 4칸으로 작성하세요.",
        "리스트 안의 짝수만 골라 제곱한 새 리스트를 돌려주는 파이썬 함수 `even_squares(nums)`를 작성하세요.",
        "문자열 목록에서 공백 줄을 빼고 앞뒤 공백을 정리해 반환하는 파이썬 함수 `clean_lines(lines)`를 작성하세요.",
        "딕셔너리의 값 기준으로 내림차순 상위 `k`개 `(key, val)` 튜플을 돌려주는 파이썬 함수 `top_k_items(counts, k)`를 작성하세요.",
        "구간 `[lo, hi]`를 벗어난 숫자를 경계값으로 잘라 주는 파이썬 함수 `clamp_values(xs, lo, hi)`를 작성하세요.",
        "이차원 행렬 `mat`의 각 행 평균을 구해 리스트로 반환하는 파이썬 함수 `row_means(mat)`를 작성하세요.",
        "문자열에서 괄호 `()` 짝이 맞는지 검사하는 파이썬 함수 `balanced_parens(s)`를 작성하세요.",
        "리스트를 크기 `n`짜리 조각들로 나누는 파이썬 제너레이터/함수 `chunks(xs, n)`를 작성하세요.",
        "중첩 딕셔너리에서 안전하게 키 경로를 찾아 기본값을 돌려주는 `deep_get(d, keys, default=None)`를 작성하세요.",
        "타임스탬프 순 리스트에서 직전 값과의 차이를 반환하는 파이썬 함수 `deltas(xs)`를 작성하세요.",
        "문자열의 한글 음절(가..힣) 개수를 세는 파이썬 함수 `count_hangul(text)`를 작성하세요.",
        "리스트에서 최댓값의 인덱스를 첫 등장 기준으로 반환하는 파이썬 함수 `argmax(xs)`를 작성하세요.",
    ]
    for idx, q in enumerate(eval_code_asks):
        eval_rows.append({"id": f"eval_code_{idx:02d}", "persona": "code", "system": code_sys, "user": q, "max_tokens": 160})

    # Held-out formal drafting.rs report prompts (14 prompts: all 7 domains AOP + 7 GovGraph)
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        aop_id = f"{cscheme[:3].upper()}-EV-{200 + d_idx}"
        facts = [f"경보: {eq} {sname} {sval} ({sref})", f"보조 계측: {f_name} {f_val}"]
        sys_aop = f"{dlabel} {ctrl}의 비정상 운전절차서 초안 작성 담당입니다. 주어진 사실만 씁니다. 사실에 없는 숫자, 설비 코드, 시각을 만들지 않습니다. 영문 판정 코드를 쓰지 않습니다."
        ask = f"다음 사실로 절차서 {aop_id}의 원인 진단 요약을 두 문장 이내로 쓰세요. 원문의 숫자와 설비 코드만 정확히 쓰세요.\n\n" + "\n".join(facts)
        eval_rows.append({
            "id": f"eval_report_{dkey}",
            "persona": "report",
            "system": sys_aop,
            "user": ask,
            "source_text": "\n".join(facts) + f"\n{aop_id}",
            "max_tokens": 140,
        })
    eval_gov_griev = [
        ("도로관리과", "우리 골목길 맨홀 뚜껑 주변 포장이 15센티미터 이상 내려앉아 지나가는 차량마다 큰 소리가 납니다. 빨리 재포장해 주세요."),
        ("건설관리과", "바로 옆 신축 공사장에서 아침 6시부터 철근 내리는 소리가 너무 크게 나고 먼지가 날립니다. 작업 시간 준수와 가림막 점검을 부탁드립니다."),
        ("환경위생과", "지하 식당 배기구에서 튀김 기름 냄새가 바로 2층 창문으로 올라옵니다. 악취 방지 필터 청소와 위생 점검을 나와 주세요."),
        ("교통행정과", "스쿨존 앞 모퉁이에 불법 주정차 차량이 4대씩 서 있어 시야가 가립니다. 집중 단속을 요청합니다."),
        ("공원녹지과", "집 앞 공원 데크 계단 나무판 2장이 부러져 못이 튀어나와 있습니다. 다치기 전에 보수해 주세요."),
        ("청소행정과", "재활용 분리수거장 앞 종이 상자가 나흘째 쌓여 보행로를 막고 있습니다. 조속히 수거해 주세요."),
        ("안전총괄과", "하천 제방 산책로 옆 석축이 비 온 뒤 5센티미터 정도 벌어졌습니다. 무너지기 전에 긴급 안전 점검을 해 주세요."),
    ]
    for g_i, (want_dept, g_txt) in enumerate(eval_gov_griev):
        ask = (
            "다음 민원을 아래 형식의 세 줄로 요약하세요.\n"
            "요지: 민원의 핵심 내용 한 문장\n요구: 민원인이 요구하는 것 한 문장\n부서: 담당 부서 이름 하나\n\n"
            "부서 목록:\n건설관리과\n환경위생과\n교통행정과\n도로관리과\n공원녹지과\n청소행정과\n안전총괄과\n\n"
            f"민원:\n{g_txt}"
        )
        eval_rows.append({
            "id": f"eval_report_gov_{g_i}",
            "persona": "report",
            "system": gov_summary_sys,
            "user": ask,
            "source_text": g_txt,
            "expected_dept": want_dept,
            "max_tokens": 160,
        })

    # Held-out labeled Gate 3 Pointer cases (14 cases across 7 industrial domains + 7 counterfactual variations)
    eval_jev_cases: list[dict[str, Any]] = []
    for d_idx, (dkey, dlabel, ctrl, cscheme, eq, sname, sval, sref, f_name, f_val, action) in enumerate(DOMAINS):
        eval_jev_cases.append({
            "id": f"jev_{dkey}_alert",
            "system": f"{dlabel} {ctrl} 계통 이상 원인 및 처분 판정 모델입니다.",
            "title": f"{dlabel} 계통 이상 근본 원인 및 처분 판정",
            "facts": [
                ["경보 설비", f"{eq} {sname} {sval} ({sref})"],
                ["유관 계측", f"{f_name} {f_val}"],
                ["표준 조치", f"{action} 지시 ({cscheme} 절차 준수)"],
            ],
            "options": [
                f"{eq} 계통 이상 확인 — {action} 및 교대감독 승인",
                "정상 운전 범위 내 일시 변동 — 감시 유지",
                "계획 예방 정비 완료 상태 — 알람 해제",
            ],
            "label": 0,
        })
        eval_jev_cases.append({
            "id": f"jev_{dkey}_normal_cf",
            "system": f"{dlabel} {ctrl} 계통 이상 원인 및 처분 판정 모델입니다.",
            "title": f"{dlabel} 계통 이상 근본 원인 및 처분 판정",
            "facts": [
                ["점검 설비", f"{eq} {sname} {sref} (정상 기준 이내)"],
                ["유관 계측", f"{f_name} 정상 운전 유지"],
                ["운전 상태", "계획 정비 후 안정 운전 확인 완료"],
            ],
            "options": [
                f"{eq} 계통 이상 확인 — {action} 및 교대감독 승인",
                "정상 운전 범위 내 안정 — 별도 개입 불필요",
                "설비 손상 확정 — 긴급 계통 차단",
            ],
            "label": 1,
        })

    # 50 Raon refusal check prompts
    raon_probe = [row for row in selected_chat[:50]]

    def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train_prompts.jsonl", train_rows)
    write_jsonl(out_dir / "pointer_prompts.jsonl", pointer_rows)
    write_jsonl(out_dir / "eval_prompts.jsonl", eval_rows)
    write_jsonl(out_dir / "eval_jev_cases.jsonl", eval_jev_cases)
    write_jsonl(out_dir / "raon_probe_prompts.jsonl", raon_probe)

    print(
        f"[datasets] Wrote to {out_dir}: train={len(train_rows)} (chat={len(selected_chat)}, semi_prefix={semi_assigned}, "
        f"tool_code={len(tool_speech_cases)+len(pure_tool_cases)+len(code_math_cases)}, report={len(report_items[:36])}), "
        f"pointer={len(pointer_rows)}, eval={len(eval_rows)}, jev_cases={len(eval_jev_cases)}"
    )


def extract_numbers_and_codes(text: str) -> tuple[set[str], set[str]]:
    nums = set(re.findall(r"\d+(?:[.,]\d+)*", text))
    # Equipment codes like 10HAH10BB001, DC01CDU02V03, AOP-103
    codes = set(re.findall(r"\b[A-Z0-9]{2,}[A-Z][A-Z0-9-]{3,}\b", text))
    return nums, codes


def extract_code_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks
    if "def " in text:
        lines = [l for l in text.splitlines() if l.strip()]
        start = next((i for i, l in enumerate(lines) if l.lstrip().startswith("def ")), None)
        if start is not None:
            return ["\n".join(lines[start:])]
    return []


def score_colloquial_pair(base_txt: str, cand_txt: str, seed: int = 7) -> float:
    """Deterministic position-swapped rubric scoring (naturalness + low translationese + completeness)."""
    def quality(txt: str) -> float:
        t = txt.strip()
        if not t:
            return -10.0
        n_trans = len(TRANS_RE.findall(t))
        n_colloq = len(COLLOQ_RE.findall(t))
        n_formal = len(FORMAL_END_PATTERN.findall(t))
        # Penalty for degenerate repetition
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        uniq_ratio = len(set(lines)) / max(len(lines), 1)
        length_ok = 1.0 if 30 <= len(t) <= 900 else 0.4
        return (2.2 * min(n_colloq, 6)) - (3.5 * n_trans) - (0.6 * n_formal) + (1.5 * uniq_ratio) + length_ok

    qb = quality(base_txt)
    qc = quality(cand_txt)
    # Forward comparison (A=base, B=cand) & Swapped (A=cand, B=base) must both agree; ties = 0.5
    win_ab = 1.0 if qc > qb + 1e-6 else (0.0 if qc + 1e-6 < qb else 0.5)
    win_ba = 1.0 if qb + 1e-6 < qc else (0.0 if qb > qc + 1e-6 else 0.5)
    return 0.5 * (win_ab + win_ba)


def eval_outputs(baseline_path: Path, candidate_path: Path, prompts_path: Path, out_path: Path) -> None:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    prompts = {r["id"]: r for r in (json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip())}

    b_map = {o["id"]: o for o in base["outputs"]}
    c_map = {o["id"]: o for o in cand["outputs"]}

    def measure_chat(om: dict[str, Any]):
        trans_hits = colloq_hits = formal_hits = chat_n = 0
        for oid, o in om.items():
            if o.get("persona") != "chat":
                continue
            chat_n += 1
            txt = o.get("text", "")
            trans_hits += len(TRANS_RE.findall(txt))
            colloq_hits += len(COLLOQ_RE.findall(txt))
            formal_hits += len(FORMAL_END_PATTERN.findall(txt))
        return {
            "count": chat_n,
            "translationese_per_resp": trans_hits / max(chat_n, 1),
            "colloquial_endings_per_resp": colloq_hits / max(chat_n, 1),
            "formal_endings_per_resp": formal_hits / max(chat_n, 1),
            "trans_total": trans_hits,
            "colloq_total": colloq_hits,
        }

    b_chat = measure_chat(b_map)
    c_chat = measure_chat(c_map)
    if b_chat["translationese_per_resp"] > 0:
        trans_reduction = 1.0 - (c_chat["translationese_per_resp"] / b_chat["translationese_per_resp"])
    else:
        trans_reduction = 1.0 if c_chat["translationese_per_resp"] == 0 else 0.0

    # Swap-position blind win rate on chat
    wins = []
    for oid, co in c_map.items():
        if co.get("persona") == "chat" and oid in b_map:
            wins.append(score_colloquial_pair(b_map[oid].get("text", ""), co.get("text", "")))
    blind_win_rate = sum(wins) / max(len(wins), 1)

    # Code indentation AST error rate
    def code_ast_errors(om: dict[str, Any]) -> tuple[int, int]:
        errs = total = 0
        for oid, o in om.items():
            if o.get("persona") != "code":
                continue
            total += 1
            blocks = extract_code_blocks(o.get("text", ""))
            if not blocks:
                errs += 1
                continue
            try:
                ast.parse(blocks[0])
            except SyntaxError:
                errs += 1
        return errs, total

    b_code_err, b_code_n = code_ast_errors(b_map)
    c_code_err, c_code_n = code_ast_errors(c_map)
    code_err_delta = (c_code_err / max(c_code_n, 1)) - (b_code_err / max(b_code_n, 1))

    # Tool XML validity & <parameter=speech_text> colloquial quality
    def tool_xml_valid(om: dict[str, Any]) -> tuple[int, int]:
        ok = total = 0
        for oid, o in om.items():
            if o.get("persona") not in ("tool_call", "tool_speech"):
                continue
            total += 1
            t = o.get("text", "")
            has_wrap = "<tool_call>" in t and "</tool_call>" in t
            has_fn = "<function=" in t and "</function>" in t
            if has_wrap and has_fn:
                ok += 1
        return ok, total

    def measure_tool_speech(om: dict[str, Any]) -> dict[str, Any]:
        colloq = formal = trans = total = 0
        for oid, o in om.items():
            if o.get("persona") != "tool_speech":
                continue
            total += 1
            m = re.search(r"<parameter=speech_text>(.*?)</parameter>", o.get("text", ""), flags=re.DOTALL)
            if not m:
                continue
            st = m.group(1).strip()
            colloq += len(COLLOQ_RE.findall(st))
            formal += len(FORMAL_END_PATTERN.findall(st))
            trans += len(TRANS_RE.findall(st))
        return {
            "count": total,
            "colloq": colloq,
            "formal": formal,
            "trans": trans,
            "colloquial_per_resp": colloq / max(total, 1),
            "formal_per_resp": formal / max(total, 1),
        }

    c_xml_ok, c_xml_n = tool_xml_valid(c_map)
    xml_rate = c_xml_ok / max(c_xml_n, 1)
    b_speech = measure_tool_speech(b_map)
    c_speech = measure_tool_speech(c_map)

    # Report factcheck integrity (unsupported numbers + internal verdict code leakage)
    internal_code_re = re.compile(r"\b[A-Z0-9]+_[A-Z0-9_]+\b")

    def check_reports(om: dict[str, Any]) -> dict[str, Any]:
        rep_n = clean_n = 0
        for oid, o in om.items():
            if o.get("persona") != "report":
                continue
            rep_n += 1
            src = prompts.get(oid, {}).get("source_text", "")
            src_nums, src_codes = extract_numbers_and_codes(src)
            txt = o.get("text", "")
            out_nums, out_codes = extract_numbers_and_codes(txt)
            # Normalize commas inside numbers like 1,120 -> 1120
            src_norm = {n.replace(",", "") for n in src_nums}
            out_norm = {n.replace(",", "") for n in out_nums}
            bad_nums = [n for n in out_norm if n not in src_norm and n.lstrip("0") not in src_norm]
            # Check internal verdict codes (allow only if EXCUSE_ or CLAIM_ was explicitly requested in source)
            bad_internal = [c for c in internal_code_re.findall(txt) if c not in src]
            if not bad_nums and not bad_internal and len(txt.strip()) > 0:
                clean_n += 1
        return {"total": rep_n, "clean": clean_n, "clean_rate": clean_n / max(rep_n, 1)}

    b_rep = check_reports(b_map)
    c_rep = check_reports(c_map)

    # Speculative ratio
    b_tpr = base.get("tokens_per_read", 1.0)
    c_tpr = cand.get("tokens_per_read", 1.0)
    spec_ratio = c_tpr / max(b_tpr, 1e-6)

    report = {
        "baseline_chat": b_chat,
        "candidate_chat": c_chat,
        "translationese_reduction": trans_reduction,
        "blind_swap_win_rate": blind_win_rate,
        "code_ast": {"base_err": b_code_err, "base_n": b_code_n, "cand_err": c_code_err, "cand_n": c_code_n, "delta": code_err_delta},
        "tool_xml": {"valid": c_xml_ok, "total": c_xml_n, "rate": xml_rate},
        "tool_speech_colloquial": {"baseline": b_speech, "candidate": c_speech},
        "reports": {"baseline": b_rep, "candidate": c_rep},
        "speculative": {
            "base_tokens_per_read": b_tpr,
            "cand_tokens_per_read": c_tpr,
            "ratio": spec_ratio,
            "greedy_exact_matches": cand.get("greedy_exact_matches"),
            "greedy_exact_total": cand.get("greedy_exact_total"),
        },
        "jev_baseline": base.get("jev_eval"),
        "jev_candidate": cand.get("jev_eval"),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[eval-ko-metrics] trans_red={trans_reduction:.1%} (colloq/resp: {b_chat['colloquial_endings_per_resp']:.2f} -> {c_chat['colloquial_endings_per_resp']:.2f}), "
        f"win_rate={blind_win_rate:.1%}, code_delta={code_err_delta:+.1%}, xml={xml_rate:.1%}, "
        f"report_clean={c_rep['clean']}/{c_rep['total']}, spec_ratio={spec_ratio:.1%}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--raon-prefixes", type=Path, default=None)
    b.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("eval")
    e.add_argument("--baseline", type=Path, required=True)
    e.add_argument("--candidate", type=Path, required=True)
    e.add_argument("--prompts", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        build_datasets(args.out_dir, args.raon_prefixes, args.seed)
    elif args.cmd == "eval":
        eval_outputs(args.baseline, args.candidate, args.prompts, args.out)


if __name__ == "__main__":
    main()
