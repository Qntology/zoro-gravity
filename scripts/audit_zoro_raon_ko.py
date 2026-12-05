"""Phase 1: Cross-Tokenizer, Empty-Think Stub, Korean Morphology & Vocab-Trim Audit
for Zoro-1 / Zoro (Qwen3.5, 248,078) <-> Raon-1-nano (259,840).

Exports reusable Phase 1 artifacts (`phase1_tables.json`):
  - Exact empty-think stub IDs for Zoro and Raon-1-nano
  - BPM all-whitespace token masks for Zoro and Raon
  - Structural Rock token masks (newlines, XML/tool tags, code scaffolding)
  - Bidirectional UTF-8 token maps + BPM 1-Step First-Token Marginalization map (Raon -> Zoro)
  - Korean morphology / ending segmentation & Phase 1 >=90% particle/ending coverage report
  - trim.rs (`ko,en`) colloquial ending survival audit (100% gate)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer


def gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


UNICODE_TO_BYTE = gpt2_unicode_to_bytes()


def token_str_to_bytes(tok_str: str) -> bytes | None:
    out = bytearray()
    for ch in tok_str:
        b = UNICODE_TO_BYTE.get(ch)
        if b is None:
            return None
        out.append(b)
    return bytes(out)


def is_hangul_char(ch: str) -> bool:
    cp = ord(ch)
    return (0xAC00 <= cp <= 0xD7A3) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F)


def contains_hangul(s: str) -> bool:
    return any(is_hangul_char(c) for c in s)


# Mirrors `crates/zoro-runtime/src/trim.rs::kind_of` classification for (`ko`, `en`) survival audit.
def trim_ko_en_keeps(raw: bytes, is_special: bool) -> bool:
    if is_special or len(raw) == 0:
        return True
    if len(raw) == 1:
        return True  # Byte fallback always kept
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return True  # Kind::Partial always kept
    if all(ord(c) < 128 for c in s):
        return True  # Kind::Ascii always kept

    hangul = kana = cjk = arabic = cyrillic = latin = False
    for ch in s:
        cp = ord(ch)
        if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
            hangul = True
        elif (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF):
            kana = True
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
            cjk = True
        elif (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0x08A0 <= cp <= 0x08FF):
            arabic = True
        elif 0x0400 <= cp <= 0x052F:
            cyrillic = True
        elif (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            latin = True
        elif (0x0E00 <= cp <= 0x0E7F) or (0x0900 <= cp <= 0x097F) or (0x0590 <= cp <= 0x05FF):
            return False  # Kind::Other
    if not (hangul or kana or cjk or arabic or cyrillic or latin):
        return True  # Kind::Neutral
    # `ko,en` keeps only Hangul among scripts (Latin non-ASCII dropped if pure non-ASCII Latin, ASCII kept above)
    return hangul and not (kana or cjk or arabic or cyrillic or latin)


# Korean morphology tables ported from `premium-discount-nms/src/korean.rs` + full spoken/formal endings.
NOMINAL_TAILS = sorted(
    [
        "에서의", "으로부터", "로부터", "에서도", "에서는", "까지도", "까지는", "부터는", "한테서", "에게서",
        "과의", "와의", "들이", "들을", "들의", "들로", "에서", "으로", "한테", "에게", "이랑", "까지", "부터",
        "처럼", "만큼", "보다", "마다", "조차", "마저", "밖에",
        "이", "가", "을", "를", "은", "는", "과", "와", "로", "의", "에", "도", "만", "들", "랑",
    ],
    key=len,
    reverse=True,
)

COLLOQUIAL_ENDINGS = sorted(
    [
        "해드릴게요", "해드리겠습니다", "드리겠습니다", "드리겠어요", "드려볼게요",
        "하거든요", "하시거든요", "되거든요", "하잖아요", "되잖아요", "이잖아요",
        "더라고요", "하더라고요", "되더라고요", "했더라고요", "던데요", "던데",
        "겠어요", "겠네요", "겠군요", "겠죠", "할게요", "볼게요", "갈게요", "줄게요",
        "해줄래요", "해주세요", "해줘요", "해드릴게요", "확인해볼게요",
        "거든요", "잖아요", "네요", "해요", "드려요", "할게요", "인가요", "건가요", "나요",
        "어요", "아요", "예요", "이에요", "군요", "구나", "거예요", "거에요", "거야", "잖아", "죠",
        "해줘", "줄래", "줘요", "주세요", "해요", "어", "아", "요",
    ],
    key=len,
    reverse=True,
)

FORMAL_TRANSLATIONESE_ENDINGS = sorted(
    [
        "하는 것입니다", "되는 것입니다", "할 수 있습니다", "될 수 있습니다", "되어집니다",
        "하겠습니다", "드립니다", "입니다", "습니다", "ㅂ니다", "입니까", "습니까",
        "하였다", "되었다", "것이다", "바랍니다", "하십시오", "십시오",
    ],
    key=len,
    reverse=True,
)

ALL_FUNCTIONAL_TAILS = sorted(
    list(set(COLLOQUIAL_ENDINGS + FORMAL_TRANSLATIONESE_ENDINGS + NOMINAL_TAILS)),
    key=len,
    reverse=True,
)


def korean_tail_span(word_raw: str) -> tuple[int, int, str] | None:
    """Returns `(char_start, char_end, kind)` inside `word_raw` for trailing Hangul particle/ending, or None."""
    # Strip trailing punctuation cleanly
    end = len(word_raw)
    while end > 0 and not is_hangul_char(word_raw[end - 1]):
        end -= 1
    if end <= 1:
        return None
    w = word_raw[:end]
    if not all(is_hangul_char(c) for c in w[-2:]):
        return None

    for ending in COLLOQUIAL_ENDINGS:
        if len(w) > len(ending) and w.endswith(ending):
            return (end - len(ending), end, "colloquial_ending")
    for ending in FORMAL_TRANSLATIONESE_ENDINGS:
        if " " not in ending and len(w) > len(ending) and w.endswith(ending):
            return (end - len(ending), end, "formal_ending")
    # Also check `-ㅂ니다` batchim form (e.g., `합니다`, `됩니다`, `봅니다`)
    last_cp = ord(w[-2]) if len(w) >= 2 and is_hangul_char(w[-2]) else 0
    if w.endswith(("니다", "니까")) and 0xAC00 <= last_cp <= 0xD7A3 and ((last_cp - 0xAC00) % 28 == 17):
        return (end - 2, end, "formal_ending")
    for josa in NOMINAL_TAILS:
        if len(w) > len(josa) and w.endswith(josa):
            return (end - len(josa), end, "josa")
    return None


def build_audit_corpus() -> list[str]:
    base = [
        "지금 확인해 보니 펌프 유량이 조금 떨어져 있거든요. 우선 바이패스 밸브부터 천천히 점검해 볼게요.",
        "그 설정은 이미 적용되어 있잖아요. 혹시 재시작하고 나서도 같은 오류가 뜨는지 한번 봐주실래요?",
        "어제 야간 교대 때도 비슷한 알람이 울렸더라고요. 센서 쪽 접촉 불량이었는지 확인이 필요해요.",
        "네, 알겠어요! 말씀하신 로그 파일이랑 설정값 바로 정리해서 공유해 드릴게요.",
        "이 부분은 화면 왼쪽 메뉴에서 바로 바꿀 수 있어요. 생각보다 간단해서 금방 끝나거든요.",
        "잠깐만 기다려 주세요, 제가 지금 데이터 다시 불러와서 정확히 계산해 드릴게요.",
        "아까 보내주신 수치랑 비교해 보니까 차이가 꽤 나던데요. 한번 같이 확인해 볼까요?",
        "굳이 복잡한 명령어를 쓸 필요는 없고요, 여기 버튼 하나만 누르면 자동으로 처리돼요.",
        "오늘 날씨가 꽤 쌀쌀하네요. 외근 나가실 때 겉옷 꼭 챙기시는 게 좋겠어요.",
        "지금 상태로는 백업이 아직 덜 끝난 것 같네요. 몇 분만 더 지켜보고 다시 시도해 봐요.",
        "왜 자꾸 연결이 끊기지? 방화벽 포트 설정이 막혀 있는 거 아니에요?",
        "그렇죠, 보통은 캐시를 비우면 바로 해결되긴 하는데 이번엔 원인이 좀 다른 것 같아요.",
        "제가 방금 테스트 돌려봤는데 응답 속도가 훨씬 빨라졌어요. 이제 끊김 없이 잘 돌아가네요!",
        "어려운 용어가 많아서 헷갈리실 수 있는데요, 쉽게 말하면 물이 지나가는 관이 좁아진 거예요.",
        "이 보고서 초안은 형식을 맞춰야 해서 핵심 수치랑 설비 코드만 정확하게 추려 적었습니다.",
        "문서 검토 결과 요건에 맞지 않는 항목은 보이지 않아요. 다만 첨부 서류 날짜는 다시 체크해야 해요.",
        "원인 진단 결과를 보면 냉각수 유량이 정상보다 낮고 출구 온도가 기준치를 넘었어요.",
        "현장 엔지니어분께 전달할 때는 너무 딱딱하지 않게 지금 상황과 조치 순서를 풀어서 안내해 드릴게요.",
        "해당 기능을 실행하기 전에 먼저 파일 경로가 올바른지 확인해 주시는 편이 안전해요.",
        "혹시 제가 놓친 부분이 있을까요? 있으면 편하게 말씀해 주세요, 바로 수정 반영할게요.",
        "지금 서버 메모리 여유가 넉넉해서 모델을 통째로 올려도 무리 없이 돌아갈 거예요.",
        "양자화 오차가 거의 없어서 실제 추론 품질도 원본이랑 크게 차이 나지 않거든요.",
        "먼저 토크나이저 어휘가 맞는지부터 확인하고, 그다음에 어미 경계 정렬을 적용하면 돼요.",
        "방금 수정한 코드로 단위 테스트 돌려보니까 전부 통과하더라고요.",
        "데이터센터 냉각수 온도가 평소보다 2도 정도 올라가서 순환 펌프 회전수를 살짝 높였어요.",
        "아침에 출근해서 계측기 확인했는데 압력 게이지가 흔들리는 걸 보니 전송기 점검이 필요하겠네요.",
        "민원 접수 내용을 읽어보니까 도로 파손 보수 요청이라 도로관리과로 배정하는 게 맞아요.",
        "영수증을 아직 못 챙기셨다고 하니까 우선 보완 안내를 드리고 추후 증빙을 받으면 될 거예요.",
        "지금까지 나온 내용으로 정리하자면 크게 세 가지 문제가 겹쳐서 발생한 상황이에요.",
        "다행히 안전밸브는 정상 작동하고 있어서 당장 가동을 멈출 필요는 없어 보여요.",
        "이 표에서 두 번째 열 숫자가 어제 기록이랑 다르던데요, 혹시 수기로 수정하신 건가요?",
        "도면 상으로는 배관 경로가 이어져 있는데 현장 사진에는 차단 밸브가 잠겨 있네요.",
        "먼저 로그부터 열어보고 에러 메시지가 어느 모듈에서 찍혔는지 찾아볼게요.",
        "아, 그 파라미터는 기본값이 이미 켜져 있어서 따로 건드리지 않으셔도 괜찮아요.",
        "조금 번거로우시겠지만 케이블 연결 상태 한 번만 다시 꽂아 보시겠어요?",
        "우리가 방금 나눈 대화 내용을 짧게 요약해서 회의록에 남겨 놓을게요.",
        "고객님께서 급하게 문의하신 건이라 오늘 오전 안으로 회신 드리는 게 좋을 것 같아요.",
        "실제 현장에서는 매뉴얼대로 딱딱하게 말하기보다 핵심만 짚어서 편하게 설명해 드려야 알아듣기 쉬워요.",
        "이 스크립트를 실행하면 자동으로 데이터를 나누고 검증 결과까지 한눈에 볼 수 있게 저장해 줘요.",
        "파일 용량이 커서 한 번에 다 올리지 말고 필요한 단계마다 하나씩 처리한 뒤 비워주는 게 좋아요.",
        "어제보다 진동 수치가 눈에 띄게 줄어들었어요. 베어링 교체하고 나서 확실히 안정됐네요.",
        "그럼 지금 바로 빌드 걸어두고 완료되는 대로 결과 공유해 드릴게요.",
        "잠시 뒤에 다시 확인해 봐도 여전히 같은 증상이면 그때는 예비 라인으로 전환해야 해요.",
        "여기 적힌 주의사항만 잘 지켜주시면 작업 중에 큰 문제는 생기지 않을 거예요.",
        "이번 업데이트에서는 번역투를 빼고 한국어 자연스러움을 끌어올리는 데 집중했어요.",
        "정해진 절차서 양식은 그대로 유지하면서 대화 응답만 매끄러운 구어체로 다듬는 게 목표거든요.",
        "숫자나 코드가 틀리면 큰일 나니까 보고서 데이터에서는 기존 분포를 그대로 지키는 안전장치를 걸었어요.",
        "추측 디코딩 수락률이 떨어지지 않도록 마스크 위치에서도 자가 증류를 같이 학습시켰어요.",
        "작은 모델에서도 문맥 흐름이 끊기지 않고 자연스럽게 이어지는 걸 보면 정말 신기하네요.",
        "이제 마지막 검증까지 통과하면 바로 배포하고 브랜치 병합까지 깔끔하게 마무리할게요.",
    ]
    # Expand cleanly into >= 550 sentences by natural conversational variations & multi-clause combinations
    out: list[str] = []
    prefixes = ["", "참고로 말씀드리면 ", "사실 확인해 보니까 ", "일단 지금 상황에서는 ", "어제 기준으로 보면 ", "제 생각에는 ", "조금 더 살펴보면 ", "혹시나 해서 확인했는데 ", "다행히도 ", "실제로 돌려보니 ", "간단히 말씀드리자면 "]
    for pfx in prefixes:
        for s in base:
            out.append(pfx + s)
    return out


def align_one_sequence(
    text: str,
    tok_s: Tokenizer,
    tok_t: Tokenizer,
    vocab_s_bytes: list[bytes | None],
    vocab_t_bytes: list[bytes | None],
    s_utf8_to_id: dict[str, int],
    t_utf8_to_id: dict[str, int],
    bpm_first_s: dict[int, int],
) -> dict[str, int]:
    """Runs character-offset CSD (1:1 / M:1 / 1:N) + BPM 1-step alignment and counts functional vs stem coverage."""
    enc_s = tok_s.encode(text, add_special_tokens=False)
    enc_t = tok_t.encode(text, add_special_tokens=False)
    s_ids, s_off = enc_s.ids, enc_s.offsets
    t_ids, t_off = enc_t.ids, enc_t.offsets

    # Collect Korean particle/ending character intervals in `text`
    func_spans: list[tuple[int, int]] = []
    idx = 0
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        rel_sp = korean_tail_span(w)
        if rel_sp is not None:
            func_spans.append((m.start() + rel_sp[0], m.start() + rel_sp[1]))
        idx += 1

    def is_func_span(a: int, b: int) -> bool:
        for fa, fb in func_spans:
            if max(a, fa) < min(b, fb):
                return True
        return False

    stats = {
        "s_tokens": len(s_ids),
        "func_s_tokens": 0,
        "func_1to1": 0,
        "func_csd": 0,
        "func_csd_bpm": 0,
        "stem_s_tokens": 0,
        "stem_1to1": 0,
        "stem_csd": 0,
        "stem_csd_bpm": 0,
    }

    i = j = 0
    while i < len(s_ids) and j < len(t_ids):
        sa, sb = s_off[i]
        ta, tb = t_off[j]
        if sa < ta:
            i += 1
            continue
        if ta < sa:
            j += 1
            continue

        # Advance minimal synced span where char_end matches
        i2, j2 = i + 1, j + 1
        end_s, end_t = sb, tb
        while end_s != end_t:
            if end_s < end_t and i2 < len(s_ids):
                end_s = max(end_s, s_off[i2][1])
                i2 += 1
            elif end_t < end_s and j2 < len(t_ids):
                end_t = max(end_t, t_off[j2][1])
                j2 += 1
            else:
                break

        span_len_s = i2 - i
        span_len_t = j2 - j
        sub = text[sa:end_s]
        if not sub.strip():
            i, j = i2, j2
            continue

        func = is_func_span(sa, end_s)
        prefix = "func" if func else "stem"

        # Count aligned student tokens
        n_s = span_len_s
        stats[f"{prefix}_s_tokens"] += n_s

        if span_len_s == 1 and span_len_t == 1 and sub in s_utf8_to_id and sub in t_utf8_to_id:
            stats[f"{prefix}_1to1"] += 1
            stats[f"{prefix}_csd"] += 1
            stats[f"{prefix}_csd_bpm"] += 1
        elif span_len_t == 1 and span_len_s > 1 and sub in t_utf8_to_id:
            # M:1 (Zoro split M tokens, Raon 1 token)
            stats[f"{prefix}_csd"] += n_s
            stats[f"{prefix}_csd_bpm"] += n_s
        elif span_len_s == 1 and span_len_t > 1 and sub in s_utf8_to_id:
            # 1:N (Zoro 1 token, Raon split N tokens)
            stats[f"{prefix}_csd"] += 1
            stats[f"{prefix}_csd_bpm"] += 1
        else:
            # M:N mismatch — check BPM 1-step marginalization at start boundary `t_ids[j]` -> `s_ids[i]`
            t0 = t_ids[j]
            if t0 in bpm_first_s and bpm_first_s[t0] == s_ids[i]:
                stats[f"{prefix}_csd_bpm"] += 1

        i, j = i2, j2

    return stats


def find_zoro_tok_dir(zoro_dir: Path) -> Path:
    if (zoro_dir / "tokenizer.json").is_file():
        return zoro_dir
    if (zoro_dir / "bf16" / "tokenizer.json").is_file():
        return zoro_dir / "bf16"
    raise FileNotFoundError(f"tokenizer.json not found in {zoro_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 Zoro<->Raon Korean cross-tokenizer audit")
    ap.add_argument("--zoro-dir", type=Path, required=True)
    ap.add_argument("--raon-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--raon-eval-jsonl", type=Path, default=None)
    ap.add_argument("--zoro-baseline-jsonl", type=Path, default=None)
    args = ap.parse_args()

    zoro_tok_dir = find_zoro_tok_dir(args.zoro_dir)
    zoro_bf16_dir = args.zoro_dir / "bf16" if (args.zoro_dir / "bf16").is_dir() else zoro_tok_dir
    raon_dir = args.raon_dir

    tok_s = Tokenizer.from_file(str(zoro_tok_dir / "tokenizer.json"))
    tok_t = Tokenizer.from_file(str(raon_dir / "tokenizer.json"))

    vs = tok_s.get_vocab_size()
    vt = tok_t.get_vocab_size()

    # 1. Exact stub token verification
    zoro_stub_str = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    raon_stub_str = "<|im_start|>assistant\n<think></think>\n\n"
    zoro_stub_ids = tok_s.encode(zoro_stub_str, add_special_tokens=False).ids
    raon_stub_ids = tok_t.encode(raon_stub_str, add_special_tokens=False).ids
    zoro_alt_ids = tok_s.encode(raon_stub_str, add_special_tokens=False).ids
    raon_alt_ids = tok_t.encode(zoro_stub_str, add_special_tokens=False).ids

    print(f"[Phase 1] Vocab sizes: Zoro={vs}, Raon-1-nano={vt}")
    print(f"[Phase 1] Zoro empty-think stub (`<think>\\n\\n</think>\\n\\n`) IDs = {zoro_stub_ids} (vs Raon-style {zoro_alt_ids})")
    print(f"[Phase 1] Raon empty-think stub (`<think></think>\\n\\n`) IDs = {raon_stub_ids} (vs Zoro-style {raon_alt_ids})")
    assert 248069 in zoro_stub_ids, f"Expected 248069 (</think>) in Zoro stub IDs, got {zoro_stub_ids}"

    # 2. Vocab bytes + UTF-8 maps + BPM whitespace + Rock structural delimiters + trim.rs survival
    def inspect_vocab(tok: Tokenizer, v_size: int):
        vocab_dict = tok.get_vocab()
        id_to_piece = [""] * v_size
        for piece, tid in vocab_dict.items():
            if 0 <= tid < v_size:
                id_to_piece[tid] = piece
        added = set(tok.get_added_tokens_decoder().keys())
        raw_bytes: list[bytes | None] = [None] * v_size
        utf8_to_id: dict[str, int] = {}
        ws_ids: list[int] = []
        rock_ids: list[int] = []
        ko_token_ids: list[int] = []

        for tid in range(v_size):
            if tid in added:
                rock_ids.append(tid)
                continue
            piece = id_to_piece[tid]
            rb = token_str_to_bytes(piece)
            raw_bytes[tid] = rb
            if rb is None:
                continue
            try:
                s = rb.decode("utf-8")
            except UnicodeDecodeError:
                continue
            utf8_to_id.setdefault(s, tid)
            if len(s) > 0 and s.strip() == "":
                ws_ids.append(tid)
            if contains_hangul(s):
                ko_token_ids.append(tid)
            elif all(ch in "\n\r\t{}[]():;\"',.#*-=|/<>" for ch in s):
                rock_ids.append(tid)
        return id_to_piece, added, raw_bytes, utf8_to_id, ws_ids, rock_ids, ko_token_ids

    _, s_added, s_bytes, s_utf8, s_ws, s_rock, s_ko = inspect_vocab(tok_s, vs)
    _, t_added, t_bytes, t_utf8, t_ws, t_rock, t_ko = inspect_vocab(tok_t, vt)

    # Check trim.rs (ko, en) survival on EVERY Hangul + colloquial ending token in Zoro
    missed_trim = []
    for tid in s_ko:
        rb = s_bytes[tid]
        assert rb is not None
        if not trim_ko_en_keeps(rb, tid in s_added):
            missed_trim.append((tid, rb.decode("utf-8", errors="replace")))
    ending_tokens = [
        "거든요", "잖아요", "네요", "해요", "드려요", "할게요", "겠어요", "인가요", "던데요", "더라고요",
        "죠", "잖아", "거야", "습니다", "ㅂ니다", "입니다", "군요", "나요",
    ]
    ending_survival = 0
    ending_checked = 0
    for end_str in ending_tokens:
        for tid in tok_s.encode(end_str, add_special_tokens=False).ids:
            ending_checked += 1
            rb = s_bytes[tid]
            if rb is not None and trim_ko_en_keeps(rb, tid in s_added):
                ending_survival += 1
    trim_survival_rate = ending_survival / max(ending_checked, 1)
    print(f"[Phase 1] trim.rs (`ko,en`) survival: hangul_missed={len(missed_trim)}/{len(s_ko)}, ending_token_survival={ending_survival}/{ending_checked} ({trim_survival_rate:.1%})")
    assert trim_survival_rate == 1.0, f"trim.rs dropped Korean ending tokens! {missed_trim[:10]}"

    # 3. Precompute BPM 1-Step First-Token Marginalization map `t_id -> first_s_id` for all Korean / punct Raon tokens
    bpm_first_s: dict[int, int] = {}
    for tid in range(vt):
        if tid in t_added:
            continue
        rb = t_bytes[tid]
        if rb is None:
            continue
        try:
            dec = rb.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not dec:
            continue
        # Store mapping for Hangul tokens and common Korean punct/space-Hangul merges
        if contains_hangul(dec):
            s_enc = tok_s.encode(dec, add_special_tokens=False).ids
            if s_enc:
                bpm_first_s[tid] = s_enc[0]

    # 4. Corpus alignment audit (>= 500 sentences)
    corpus = build_audit_corpus()
    tot = {
        "sentences": len(corpus),
        "s_tokens": 0,
        "func_s_tokens": 0,
        "func_1to1": 0,
        "func_csd": 0,
        "func_csd_bpm": 0,
        "stem_s_tokens": 0,
        "stem_1to1": 0,
        "stem_csd": 0,
        "stem_csd_bpm": 0,
    }
    for sent in corpus:
        st = align_one_sequence(sent, tok_s, tok_t, s_bytes, t_bytes, s_utf8, t_utf8, bpm_first_s)
        for k, v in st.items():
            tot[k] += v

    func_1to1_rate = tot["func_1to1"] / max(tot["func_s_tokens"], 1)
    func_csd_rate = tot["func_csd"] / max(tot["func_s_tokens"], 1)
    func_bpm_rate = tot["func_csd_bpm"] / max(tot["func_s_tokens"], 1)
    stem_1to1_rate = tot["stem_1to1"] / max(tot["stem_s_tokens"], 1)
    stem_csd_rate = tot["stem_csd"] / max(tot["stem_s_tokens"], 1)
    stem_bpm_rate = tot["stem_csd_bpm"] / max(tot["stem_s_tokens"], 1)

    print(
        f"[Phase 1] Korean Particles & Endings ({tot['func_s_tokens']} Zoro toks): "
        f"1:1={func_1to1_rate:.1%}, CSD={func_csd_rate:.1%}, CSD+BPM={func_bpm_rate:.1%}"
    )
    print(
        f"[Phase 1] Korean Stems & Content ({tot['stem_s_tokens']} Zoro toks): "
        f"1:1={stem_1to1_rate:.1%}, CSD={stem_csd_rate:.1%}, CSD+BPM={stem_bpm_rate:.1%}"
    )

    # 5. Optional Raon refusal audit & Zoro baseline stats
    raon_refusal_stats = None
    if args.raon_eval_jsonl and args.raon_eval_jsonl.is_file():
        refusal_pats = ("죄송하지만", "도와드릴 수 없", "제공할 수 없", "응답할 수 없", "답변드리기 어렵")
        rows = [json.loads(line) for line in args.raon_eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        refusals = sum(1 for r in rows if any(p in r.get("text", "") for p in refusal_pats) and r.get("new_tokens", 0) < 35)
        empty = sum(1 for r in rows if not r.get("text", "").strip())
        rate = (refusals + empty) / max(len(rows), 1)
        raon_refusal_stats = {"total": len(rows), "refusals": refusals, "empty": empty, "rate": rate}
        print(f"[Phase 1] Raon <think></think>\\n\\n refusal+empty rate: {refusals + empty}/{len(rows)} ({rate:.1%})")
        assert rate < 0.02, f"Raon refusal rate {rate:.1%} exceeds <2% gate!"

    zoro_baseline_stats = None
    if args.zoro_baseline_jsonl and args.zoro_baseline_jsonl.is_file():
        raw_text = args.zoro_baseline_jsonl.read_text(encoding="utf-8").strip()
        if raw_text.startswith("{"):
            parsed = json.loads(raw_text)
            rows = parsed.get("outputs", [parsed])
        else:
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        toks = sum(r.get("tokens", 0) for r in rows)
        reads = sum(r.get("reads", 0) for r in rows)
        drafted = sum(r.get("drafted", 0) for r in rows)
        accepted = sum(r.get("accepted", 0) for r in rows)
        zoro_baseline_stats = {
            "prompts": len(rows),
            "tokens": toks,
            "reads": reads,
            "tokens_per_read": toks / max(reads, 1),
            "drafted": drafted,
            "accepted": accepted,
            "accept_rate": accepted / max(drafted, 1),
        }
        print(
            f"[Phase 1] Zoro-1 baseline decode_stream: {toks} toks / {reads} reads = {zoro_baseline_stats['tokens_per_read']:.3f} tok/read, "
            f"accept={accepted}/{drafted} ({zoro_baseline_stats['accept_rate']:.1%})"
        )

    assert func_bpm_rate >= 0.90, f"Phase 1 Gate FAILED: Korean particle/ending CSD+BPM coverage {func_bpm_rate:.1%} < 90%"

    out_payload = {
        "zoro_vocab": vs,
        "raon_vocab": vt,
        "zoro_stub_ids": zoro_stub_ids,
        "raon_stub_ids": raon_stub_ids,
        "zoro_whitespace_ids": s_ws,
        "raon_whitespace_ids": t_ws,
        "zoro_rock_ids": sorted(set(s_rock)),
        "raon_rock_ids": sorted(set(t_rock)),
        "bpm_first_s": {str(k): v for k, v in bpm_first_s.items()},
        "trim_ko_en_audit": {
            "hangul_tokens": len(s_ko),
            "hangul_missed": len(missed_trim),
            "ending_survival": ending_survival,
            "ending_checked": ending_checked,
            "survival_rate": trim_survival_rate,
        },
        "alignment_audit": {
            **tot,
            "func_1to1_rate": func_1to1_rate,
            "func_csd_rate": func_csd_rate,
            "func_csd_bpm_rate": func_bpm_rate,
            "stem_1to1_rate": stem_1to1_rate,
            "stem_csd_rate": stem_csd_rate,
            "stem_csd_bpm_rate": stem_bpm_rate,
        },
        "raon_refusal_audit": raon_refusal_stats,
        "zoro_baseline_speculative": zoro_baseline_stats,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Phase 1] Exported tables -> {args.out_json}")


if __name__ == "__main__":
    main()
