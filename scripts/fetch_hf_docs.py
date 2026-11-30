"""HuggingFace 공개 문서 레이아웃/서식 데이터셋 다운로더 (datasets-server API + PIL).

대상 데이터셋:
  1. nielsr/funsd-layoutlmv3 (실제 스캔 서식: train 149장 -> diverse_train/funsd, test 50장 -> diverse_eval/funsd)
  2. docling-project/DocLayNet-v1.2 (매뉴얼/재무보고/입찰서/특허/법령: train 균등 추출 -> diverse_train/doclaynet,
     validation 균등 추출 -> diverse_eval/doclaynet)

주의: train/eval 분할을 철저히 분리하여 eval 분할의 어떤 페이지도 학습·자가증류·교사증류에 쓰지 않습니다.
"""

import argparse
import concurrent.futures
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://datasets-server.huggingface.co"

# DocLayNet 1-based COCO category_id -> (raw_name, zone_kind)
DOCLAYNET_CATS = {
    1: ("Caption", "guide"),
    2: ("Footnote", "guide"),
    3: ("Formula", None),
    4: ("List-item", "guide"),
    5: ("Page-footer", "guide"),
    6: ("Page-header", "guide"),
    7: ("Picture", None),
    8: ("Section-header", "title"),
    9: ("Table", "table"),
    10: ("Text", "guide"),
    11: ("Title", "title"),
}

FUNSD_TAGS = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
FUNSD_KIND = {
    "HEADER": "title",
    "QUESTION": "label",
    "ANSWER": "value",
    "O": "guide",
}


def http_json(url: str, retries: int = 4) -> dict:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zoro-gravity-distill/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf8"))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last_err}")


def http_bytes(url: str, retries: int = 4) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zoro-gravity-distill/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"GET image {url} failed: {last_err}")


def save_png_and_meta(img_url: str, out_img: Path, out_json: Path, build_meta) -> dict:
    if out_img.is_file() and out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf8"))
    raw = http_bytes(img_url)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    out_img.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_img)
    meta = build_meta(w, h)
    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
    return meta


def parse_funsd_row(row: dict, split: str, w: int, h: int, stem: str) -> dict:
    tokens = row.get("tokens", [])
    bboxes = row.get("bboxes", [])
    tags = row.get("ner_tags", [])
    groups = []
    cur_role = None
    cur_box = None
    cur_words = []

    def flush():
        nonlocal cur_role, cur_box, cur_words
        if cur_role and cur_box:
            txt = " ".join(w_ for w_ in cur_words if w_).strip()
            groups.append({"kind": FUNSD_KIND[cur_role], "box": cur_box, "text": txt[:80]})
        cur_role, cur_box, cur_words = None, None, []

    for tok, bx, tid in zip(tokens, bboxes, tags):
        tag_str = FUNSD_TAGS[tid] if 0 <= tid < len(FUNSD_TAGS) else "O"
        prefix, _, role = tag_str.partition("-") if "-" in tag_str else ("B", "", "O")
        scaled = [bx[0] * w / 1000.0, bx[1] * h / 1000.0, bx[2] * w / 1000.0, bx[3] * h / 1000.0]
        if scaled[2] <= scaled[0] or scaled[3] <= scaled[1]:
            continue
        same_o = role == "O" and cur_role == "O" and cur_box and abs(scaled[1] - cur_box[1]) < h * 0.025
        cont_entity = prefix == "I" and role == cur_role and cur_box is not None
        if same_o or cont_entity:
            cur_box = [
                min(cur_box[0], scaled[0]),
                min(cur_box[1], scaled[1]),
                max(cur_box[2], scaled[2]),
                max(cur_box[3], scaled[3]),
            ]
            cur_words.append(str(tok))
        else:
            flush()
            cur_role = role
            cur_box = scaled
            cur_words = [str(tok)]
    flush()
    return {"doc": f"funsd_{split}", "width": w, "height": h, "gt": groups}


def fetch_funsd(out_dir: Path, split: str, limit: int | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    offset = 0
    while True:
        chunk_len = 100 if limit is None else min(100, limit - len(rows))
        if chunk_len <= 0:
            break
        url = f"{API}/rows?dataset=nielsr%2Ffunsd-layoutlmv3&config=funsd&split={split}&offset={offset}&length={chunk_len}"
        data = http_json(url)
        batch = data.get("rows", [])
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < chunk_len:
            break

    manifest = []
    list_raw = []

    def work(item):
        idx = item["row_idx"]
        row = item["row"]
        stem = f"funsd_{split}_{idx:04d}"
        img_path = out_dir / f"{stem}.png"
        json_path = out_dir / f"{stem}.json"
        meta = save_png_and_meta(
            row["image"]["src"],
            img_path,
            json_path,
            lambda w, h: parse_funsd_row(row, split, w, h, stem),
        )
        return stem, img_path, meta

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for stem, img_path, meta in ex.map(work, rows):
            list_raw.append({"id": stem, "path": str(img_path)})
            manifest.append(
                {
                    "id": stem,
                    "clean_id": stem,
                    "group": f"funsd_{stem}",
                    "path": str(img_path),
                    "width": meta["width"],
                    "height": meta["height"],
                    "gt": meta["gt"],
                }
            )
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[FUNSD/{split}] {len(manifest)} pages -> {out_dir}")


def parse_doclaynet_row(row: dict, split: str, w: int, h: int) -> dict:
    md = row.get("metadata") or {}
    cw = float(md.get("coco_width") or w or 1025)
    ch = float(md.get("coco_height") or h or 1025)
    sx, sy = w / max(cw, 1.0), h / max(ch, 1.0)
    cat_name = str(md.get("doc_category") or "doclaynet")

    gt = []
    cids = row.get("category_id", [])
    bboxes = row.get("bboxes", [])
    cells_list = row.get("pdf_cells", [])
    for idx, (cid, bx) in enumerate(zip(cids, bboxes)):
        info = DOCLAYNET_CATS.get(int(cid))
        if not info or info[1] is None:
            continue
        x, y, bw, bh = [float(v) for v in bx]
        if bw <= 2 or bh <= 2:
            continue
        box = [max(0.0, x * sx), max(0.0, y * sy), min(float(w), (x + bw) * sx), min(float(h), (y + bh) * sy)]
        txt = ""
        if idx < len(cells_list) and isinstance(cells_list[idx], list):
            txt = " ".join(str(c.get("text", "")).strip() for c in cells_list[idx] if c.get("text")).strip()
        gt.append({"kind": info[1], "box": box, "text": txt[:80]})
    return {"doc": f"doclaynet_{cat_name}", "width": w, "height": h, "gt": gt}


def fetch_doclaynet(out_dir: Path, split: str, target_count: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_info = http_json(f"{API}/splits?dataset=docling-project%2FDocLayNet-v1.2")
    num_rows = 1000
    for s in splits_info.get("splits", []):
        if s["split"] == split:
            num_rows = int(s.get("num_rows") or 1000)
            break

    # Stride cleanly across the entire split so all 6 DocLayNet document categories
    # (financial_reports, manuals, scientific_articles, laws_and_regulations, patents, tenders)
    # are represented rather than taking only consecutive pages from document #0.
    batch_sz = 10
    n_batches = max(1, (target_count + batch_sz - 1) // batch_sz)
    max_off = max(0, num_rows - batch_sz)
    offsets = [int(i * max_off / max(1, n_batches - 1)) for i in range(n_batches)]
    seen = set()
    rows = []
    for off in offsets:
        url = f"{API}/rows?dataset=docling-project%2FDocLayNet-v1.2&config=default&split={split}&offset={off}&length={batch_sz}"
        data = http_json(url)
        for item in data.get("rows", []):
            ridx = item["row_idx"]
            if ridx not in seen:
                seen.add(ridx)
                rows.append(item)
                if len(rows) >= target_count:
                    break
        if len(rows) >= target_count:
            break

    manifest = []
    list_raw = []

    def work(item):
        idx = item["row_idx"]
        row = item["row"]
        stem = f"doclaynet_{split}_{idx:05d}"
        img_path = out_dir / f"{stem}.png"
        json_path = out_dir / f"{stem}.json"
        meta = save_png_and_meta(
            row["image"]["src"],
            img_path,
            json_path,
            lambda w, h: parse_doclaynet_row(row, split, w, h),
        )
        return stem, img_path, meta

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for stem, img_path, meta in ex.map(work, rows):
            if not meta.get("gt"):
                continue
            list_raw.append({"id": stem, "path": str(img_path)})
            manifest.append(
                {
                    "id": stem,
                    "clean_id": stem,
                    "group": meta["doc"],
                    "path": str(img_path),
                    "width": meta["width"],
                    "height": meta["height"],
                    "gt": meta["gt"],
                }
            )
    (out_dir / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    cats = {}
    for m in manifest:
        cats[m["group"]] = cats.get(m["group"], 0) + 1
    print(f"[DocLayNet/{split}] {len(manifest)} pages -> {out_dir} | categories={cats}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="out/diverse_train")
    ap.add_argument("--eval-root", default="out/diverse_eval")
    ap.add_argument("--doclaynet-train", type=int, default=180)
    ap.add_argument("--doclaynet-eval", type=int, default=60)
    args = ap.parse_args()

    tr = Path(args.train_root)
    ev = Path(args.eval_root)
    fetch_funsd(tr / "funsd", "train", None)
    fetch_funsd(ev / "funsd", "test", None)
    fetch_doclaynet(tr / "doclaynet", "train", args.doclaynet_train)
    fetch_doclaynet(ev / "doclaynet", "validation", args.doclaynet_eval)


if __name__ == "__main__":
    main()
