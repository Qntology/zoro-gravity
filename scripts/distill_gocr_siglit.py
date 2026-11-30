"""GravityOCR-KO CogViT 14x14 -> GLM-SigLiT (siglit_head.safetensors) 다분야 자가·교사 증류 스크립트.

단계:
  1) prepare-aug:
     마스터 도면(KO/EN)에서 학습용 열화 스캔(out/pid_train)과 자가 증류·영역·다분야 문구 사전(phrases.json)을 만듭니다.
     (시험용 out/field, out/forms_test, out/symbols/test, out/symbols/damaged, out/diverse_eval 는 절대 포함하지 않습니다.)
  2) train:
     gocr_siglit_dump 가 뽑은 14x14 CogViT 특징 + gocr token_embd.weight 임베딩 (+ 선택적 학습 전용 SigLIP2 관계 교사 격자)으로
     Shared Dense MAP Head + 2D 정규화 좌표 + 1D-Conv 텍스트 인코더를 학습하고 siglit_head.safetensors 를 저장합니다.
"""

import argparse
import json
import math
import os
import random
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from safetensors.torch import load_file, save_file

ZONE_QUERIES = {
    "form": [
        "입력란 수기 기입 값",
        "설비 상자",
        "시험 문항 배점 객관식",
        "환자 진료비 처방 내역",
        "배선도 공조 소방 설비 사양",
        "form field value",
        "handwritten entry",
        "exam question choices score",
        "medical diagnosis receipt invoice",
        "HVAC wiring SLD fire sprinkler riser",
        "form 입력란 value 값",
    ],
    "sign": ["서명 날인 도장", "작성자 서명 직인", "signature stamp seal", "signature 서명 stamp 도장"],
    "table": [
        "표 테이블",
        "운전 기준치 일람표",
        "성적표 배점표 내역서",
        "부하 계산표 배선 일람표",
        "table of numbers",
        "data table",
        "score sheet schedule table",
        "table 표 일람표",
    ],
    "title": [
        "문서 제목 표제란",
        "도면 번호 표제란",
        "시험 문제지 답안지 제목",
        "진단서 처방전 세금계산서 제목",
        "document title block",
        "drawing title",
        "exam paper invoice certificate title",
        "document title 문서 제목 표제란",
    ],
    "guide": [
        "고정 안내문 범례",
        "주기사항 안내",
        "시험 유의사항 복약 안내",
        "legend notes",
        "fine print paragraph",
        "exam instructions legend",
        "fine print 고정 안내문 notes",
    ],
}

KIND_MAP = {
    "value": "form",
    "label": "form",
    "sign": "sign",
    "table": "table",
    "title": "title",
    "guide": "guide",
}

SYMBOL_TEXTS = {
    "pump": ["펌프 원심펌프", "centrifugal pump symbol"],
    "valve": ["밸브 게이트밸브", "gate valve symbol"],
    "turbine": ["터빈 증기터빈", "steam turbine symbol"],
    "fan": ["팬 송풍기", "blower fan symbol"],
    "exchanger": ["열교환기 냉각기", "heat exchanger symbol"],
    "vessel": ["탱크 용기 드럼", "pressure vessel tank symbol"],
    "breaker": ["차단기 개폐기", "circuit breaker symbol"],
    "transformer": ["변압기", "power transformer symbol"],
    "generator": ["발전기", "generator symbol"],
    "panel": ["배전반 제어반 패널", "electrical panel cabinet symbol"],
    "none": ["글자 배관 표 칸 일반 배경", "text pipe table cell none"],
}


def load_raw_grid(path: str):
    raw = Path(path).read_bytes()
    r, c, d = struct.unpack("<III", raw[:12])
    arr = np.frombuffer(raw[12:], dtype="<f4")[: r * c * d].reshape(r, c, d)
    return r, c, torch.from_numpy(arr.copy()).to(torch.float16)


def load_teacher_page_targets(path: str, target_rows: int, target_cols: int):
    """학습 전용 SigLIP2 교사 격자를 CogViT 해상도로 보간한 뒤 [N,N] Gram 과 pooled/mean_patch 만 fp16 으로 보관."""
    raw = Path(path).read_bytes()
    r, c, d = struct.unpack("<III", raw[:12])
    arr = np.frombuffer(raw[12:], dtype="<f4")
    patches = torch.from_numpy(arr[: r * c * d].copy()).reshape(r, c, d)
    pooled = F.normalize(torch.from_numpy(arr[r * c * d : r * c * d + d].copy()), dim=-1).to(torch.float16)
    if (r, c) != (target_rows, target_cols):
        grid = patches.permute(2, 0, 1).unsqueeze(0)  # [1, D, r, c]
        interp = F.interpolate(grid, size=(target_rows, target_cols), mode="bilinear", align_corners=False)
        t_flat = interp.squeeze(0).permute(1, 2, 0).reshape(target_rows * target_cols, d)
    else:
        t_flat = patches.reshape(target_rows * target_cols, d)
    t_norm = F.normalize(t_flat, dim=-1)
    t_mean = F.normalize(t_norm.mean(dim=0), dim=-1).to(torch.float16)
    t_gram = (t_norm @ t_norm.T).to(torch.float16)
    return t_gram, t_pooled_compat(pooled), t_mean


def t_pooled_compat(t):
    return t


def load_teacher_symbol_targets(path: str):
    raw = Path(path).read_bytes()
    r, c, d = struct.unpack("<III", raw[:12])
    arr = np.frombuffer(raw[12:], dtype="<f4")
    patches = torch.from_numpy(arr[: r * c * d].copy()).reshape(r * c, d)
    t_mean = F.normalize(patches.mean(dim=0), dim=-1).to(torch.float16)
    t_pooled = F.normalize(torch.from_numpy(arr[r * c * d : r * c * d + d].copy()), dim=-1).to(torch.float16)
    return t_pooled, t_mean


def box_patch_labels(gt_items, width: float, height: float, rows: int, cols: int, cover_thresh: float = 0.10):
    cw = width / cols
    ch = height / rows
    zone_names = list(ZONE_QUERIES.keys())
    zone_mask = np.zeros((rows * cols, len(zone_names)), dtype=np.float32)
    text_boxes = []
    for g in gt_items:
        kind_raw = g.get("kind", "")
        z = KIND_MAP.get(kind_raw)
        bx = g["box"]
        x0, y0, x1, y1 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
        r0 = max(0, int(y0 // ch))
        r1 = min(rows, int(max(y1 - 1, y0) // ch) + 1)
        c0 = max(0, int(x0 // cw))
        c1 = min(cols, int(max(x1 - 1, x0) // cw) + 1)
        patch_indices = []
        for r in range(r0, r1):
            for c in range(c0, c1):
                ox = max(0.0, min(x1, (c + 1) * cw) - max(x0, c * cw))
                oy = max(0.0, min(y1, (r + 1) * ch) - max(y0, r * ch))
                cov = (ox * oy) / (cw * ch)
                if z is not None:
                    zone_mask[r * cols + c, zone_names.index(z)] += cov
                if cov >= cover_thresh:
                    patch_indices.append(r * cols + c)
        txt = (g.get("text") or "").strip()
        if txt and patch_indices and len(txt) <= 80:
            text_boxes.append((patch_indices, txt))
    return (zone_mask >= cover_thresh), text_boxes


def transform_box_rotate(box, deg: float, w: float, h: float):
    rad = math.radians(deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = w / 2.0, h / 2.0
    xs, ys = [], []
    for x in (box[0], box[2]):
        for y in (box[1], box[3]):
            dx, dy = x - cx, y - cy
            nx = cx + dx * cos_a - dy * sin_a
            ny = cy + dx * sin_a + dy * cos_a
            xs.append(nx)
            ys.append(ny)
    return [max(0.0, min(xs)), max(0.0, min(ys)), min(w, max(xs)), min(h, max(ys))]


def degrade_drawing(img: Image.Image, rng: random.Random):
    w, h = img.size
    out = img.copy()
    draw = ImageDraw.Draw(out)

    if rng.random() < 0.6:
        y = rng.randint(int(0.12 * h), int(0.85 * h))
        draw.line([(0, y), (w, y + rng.randint(-6, 6))], fill=(185, 185, 190), width=rng.choice([1, 2]))
    if rng.random() < 0.5:
        x0 = rng.randint(int(0.15 * w), int(0.65 * w))
        y0 = rng.randint(int(0.15 * h), int(0.60 * h))
        draw.rectangle([x0, y0, x0 + rng.randint(60, 140), y0 + rng.randint(30, 70)], outline=(195, 35, 35), width=2)
    if rng.random() < 0.4:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))

    arr = np.asarray(out, dtype=np.float32)
    gain = rng.uniform(0.90, 1.04)
    bias = rng.uniform(-10.0, 6.0)
    arr = arr * gain + bias
    if rng.random() < 0.6:
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, rng.uniform(3.0, 9.0), arr.shape).astype(np.float32)
        arr = arr + noise
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)

    deg = rng.uniform(-1.3, 1.3)
    if abs(deg) > 0.15:
        out = out.rotate(deg, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    else:
        deg = 0.0
    return out, -deg


def cmd_prepare_aug(args):
    rng = random.Random(20261130)
    bp_root = Path(args.blueprint_root)
    zoro_root = Path(args.zoro_root)
    pid_out = Path(args.pid_out)
    pid_out.mkdir(parents=True, exist_ok=True)

    draw_dir = bp_root / "core" / "fixtures" / "drawings"
    en_dir = draw_dir / "en"
    master_jsons = sorted(draw_dir.glob("*.json"))

    manifest = []
    list_raw = []

    for jpath in master_jsons:
        stem = jpath.stem
        gt_data = json.loads(jpath.read_text(encoding="utf8"))
        gt_items = gt_data.get("gt", [])
        w = float(gt_data.get("width", 2000))
        h = float(gt_data.get("height", 1400))

        for lang_tag, img_path in [("ko", draw_dir / f"{stem}.png"), ("en", en_dir / f"{stem}.png")]:
            if not img_path.exists():
                continue
            mid = f"master_{lang_tag}_{stem}"
            list_raw.append({"id": mid, "path": str(img_path)})
            manifest.append({"id": mid, "clean_id": mid, "group": stem, "path": str(img_path), "width": w, "height": h, "gt": gt_items})
            img = Image.open(img_path).convert("RGB")
            for k in range(args.aug_per_master):
                deg_img, coord_deg = degrade_drawing(img, rng)
                aug_id = f"aug_{lang_tag}_{stem}_{k}"
                out_png = pid_out / f"{aug_id}.png"
                deg_img.save(out_png)
                t_gt = []
                for g in gt_items:
                    ng = dict(g)
                    if coord_deg != 0.0:
                        ng["box"] = transform_box_rotate(g["box"], coord_deg, w, h)
                    t_gt.append(ng)
                list_raw.append({"id": aug_id, "path": str(out_png)})
                manifest.append({"id": aug_id, "clean_id": mid, "group": stem, "path": str(out_png), "width": w, "height": h, "gt": t_gt})

    (pid_out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    (pid_out / "list_raw.json").write_text(json.dumps(list_raw, ensure_ascii=False, indent=2), encoding="utf8")

    sym_root = bp_root / "out" / "symbols"
    for split in ("train", "test"):
        idx_path = sym_root / f"{split}.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf8"))
            sym_list = [{"id": f"{split}_{i}", "path": str(sym_root / s["path"])} for i, s in enumerate(idx["samples"])]
            (pid_out / f"symbols_{split}_list.json").write_text(json.dumps(sym_list, ensure_ascii=False, indent=2), encoding="utf8")

    core_phrases = set()
    for qs in ZONE_QUERIES.values():
        core_phrases.update(qs)
    for qs in SYMBOL_TEXTS.values():
        core_phrases.update(qs)
    for jpath in sorted((zoro_root / "out" / "forms").glob("*.json")):
        d = json.loads(jpath.read_text(encoding="utf8"))
        for g in d.get("gt", []):
            txt = (g.get("text") or "").strip()
            if 1 <= len(txt) <= 80:
                core_phrases.add(txt)
    for item in manifest:
        for g in item.get("gt", []):
            txt = (g.get("text") or "").strip()
            if 1 <= len(txt) <= 80:
                core_phrases.add(txt)

    sd_paths = ([args.self_distill] if args.self_distill else []) + list(args.extra_self_distill or [])
    for sdp in sd_paths:
        if Path(sdp).exists():
            for page in json.loads(Path(sdp).read_text(encoding="utf8")):
                for c in page.get("crops", []):
                    txt = (c.get("text") or "").strip()
                    if c.get("mean_confidence", 0.0) >= 0.70 and 1 <= len(txt) <= 80:
                        core_phrases.add(txt)

    extra_phrases = set()
    for mp in args.extra_manifests or []:
        if Path(mp).exists():
            for item in json.loads(Path(mp).read_text(encoding="utf8")):
                for g in item.get("gt", []):
                    txt = (g.get("text") or "").strip()
                    if 2 <= len(txt) <= 80 and txt not in core_phrases:
                        extra_phrases.add(txt)

    phrases = set(core_phrases)
    room = max(0, args.max_phrases - len(phrases))
    if room > 0 and extra_phrases:
        sampled = sorted(extra_phrases)
        rng.shuffle(sampled)
        phrases.update(sampled[:room])

    phrases_sorted = sorted(phrases)
    phrases_out = Path(args.phrases_out)
    phrases_out.parent.mkdir(parents=True, exist_ok=True)
    phrases_out.write_text(json.dumps(phrases_sorted, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Prepared {len(manifest)} P&ID train images ({len(master_jsons)} masters) and {len(phrases_sorted)} unique phrases (core={len(core_phrases)}).")


class PySiglitHead(nn.Module):
    def __init__(self, in_dim=1024, text_in_dim=1536, dim=384, num_heads=8, mlp_dim=768, use_pos_2d=True):
        super().__init__()
        self.in_dim = in_dim
        self.text_in_dim = text_in_dim
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.use_pos_2d = use_pos_2d

        self.vision_pos_proj = nn.Linear(4, in_dim)
        self.vision_pos_scale = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))
        self.vision_in_norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.vision_in_proj = nn.Linear(in_dim, dim)

        self.vision_map_probe = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.vision_map_in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.vision_map_in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        nn.init.xavier_uniform_(self.vision_map_in_proj_weight)
        self.vision_map_out_proj = nn.Linear(dim, dim)
        self.vision_map_layernorm = nn.LayerNorm(dim, eps=1e-6)
        self.vision_map_fc1 = nn.Linear(dim, mlp_dim)
        self.vision_map_fc2 = nn.Linear(mlp_dim, dim)

        self.text_in_proj = nn.Linear(text_in_dim, dim)
        self.text_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.text_norm = nn.LayerNorm(dim, eps=1e-6)
        self.text_pool = nn.Linear(dim, 1)
        self.text_out_proj = nn.Linear(dim, dim)

        self.logit_scale = nn.Parameter(torch.tensor([math.log(10.0)], dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor([-10.0], dtype=torch.float32))

    def _map_mlp(self, x):
        return self.vision_map_fc2(F.gelu(self.vision_map_fc1(x), approximate="none"))

    def forward_vision(self, raw_patches: torch.Tensor, rows: int, cols: int):
        x = raw_patches
        if self.use_pos_2d:
            ys = (torch.arange(rows, device=x.device, dtype=torch.float32) + 0.5) / rows * 2.0 - 1.0
            xs = (torch.arange(cols, device=x.device, dtype=torch.float32) + 0.5) / cols * 2.0 - 1.0
            if self.training:
                ys = (ys + (torch.rand(1, device=x.device).item() - 0.5) * 0.16).clamp(-1.0, 1.0)
                xs = (xs + (torch.rand(1, device=x.device).item() - 0.5) * 0.16).clamp(-1.0, 1.0)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([gy, gx, gy * gy, gx * gx], dim=-1).reshape(-1, 4)
            x = x + self.vision_pos_scale * self.vision_pos_proj(coords)

        h0 = self.vision_in_proj(self.vision_in_norm(x))
        d = self.dim
        nh = self.num_heads
        hd = d // nh

        w_q, w_k, w_v = self.vision_map_in_proj_weight.chunk(3, dim=0)
        b_q, b_k, b_v = self.vision_map_in_proj_bias.chunk(3, dim=0)

        v_all = F.linear(h0, w_v, b_v)
        vp = self.vision_map_out_proj(v_all)
        patches = vp + self._map_mlp(self.vision_map_layernorm(vp))

        q = F.linear(self.vision_map_probe.reshape(1, d), w_q, b_q).reshape(1, nh, hd).transpose(0, 1)
        k = F.linear(h0, w_k, b_k).reshape(-1, nh, hd).transpose(0, 1)
        v = v_all.reshape(-1, nh, hd).transpose(0, 1)
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(hd), dim=-1) @ v
        attn = attn.transpose(0, 1).reshape(1, d)
        vg = self.vision_map_out_proj(attn)
        pooled = (vg + self._map_mlp(self.vision_map_layernorm(vg))).squeeze(0)

        return F.normalize(patches, dim=-1), F.normalize(pooled, dim=-1)

    def forward_text(self, embeds: torch.Tensor):
        h = F.gelu(self.text_in_proj(embeds), approximate="none")
        conv = F.gelu(self.text_conv(h.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1), approximate="none")
        h = self.text_norm(h + conv)
        w = F.softmax(self.text_pool(h).squeeze(-1), dim=0).unsqueeze(-1)
        pooled = (h * w).sum(dim=0)
        out = self.text_out_proj(pooled)
        return F.normalize(out, dim=-1)

    def _export_params(self):
        return [
            ("vision.pos_proj.weight", self.vision_pos_proj.weight),
            ("vision.pos_proj.bias", self.vision_pos_proj.bias),
            ("vision.pos_scale", self.vision_pos_scale),
            ("vision.in_norm.weight", self.vision_in_norm.weight),
            ("vision.in_norm.bias", self.vision_in_norm.bias),
            ("vision.in_proj.weight", self.vision_in_proj.weight),
            ("vision.in_proj.bias", self.vision_in_proj.bias),
            ("vision.map.probe", self.vision_map_probe),
            ("vision.map.in_proj_weight", self.vision_map_in_proj_weight),
            ("vision.map.in_proj_bias", self.vision_map_in_proj_bias),
            ("vision.map.out_proj.weight", self.vision_map_out_proj.weight),
            ("vision.map.out_proj.bias", self.vision_map_out_proj.bias),
            ("vision.map.layernorm.weight", self.vision_map_layernorm.weight),
            ("vision.map.layernorm.bias", self.vision_map_layernorm.bias),
            ("vision.map.mlp.fc1.weight", self.vision_map_fc1.weight),
            ("vision.map.mlp.fc1.bias", self.vision_map_fc1.bias),
            ("vision.map.mlp.fc2.weight", self.vision_map_fc2.weight),
            ("vision.map.mlp.fc2.bias", self.vision_map_fc2.bias),
            ("text.in_proj.weight", self.text_in_proj.weight),
            ("text.in_proj.bias", self.text_in_proj.bias),
            ("text.conv.weight", self.text_conv.weight),
            ("text.conv.bias", self.text_conv.bias),
            ("text.norm.weight", self.text_norm.weight),
            ("text.norm.bias", self.text_norm.bias),
            ("text.pool.weight", self.text_pool.weight),
            ("text.pool.bias", self.text_pool.bias),
            ("text.out_proj.weight", self.text_out_proj.weight),
            ("text.out_proj.bias", self.text_out_proj.bias),
            ("logit_scale", self.logit_scale),
            ("logit_bias", self.logit_bias),
        ]

    def export_state(self):
        state = {}
        for name, param in self._export_params():
            t = param.detach().cpu()
            t = t.half() if t.ndim >= 2 else t.float()
            state[name] = t.contiguous()
        return state

    def apply_exported_state(self, state):
        with torch.no_grad():
            for name, param in self._export_params():
                param.copy_(state[name].float())

    def resize_from_state(self, state):
        self.apply_exported_state(state)


def siglip_loss(sim: torch.Tensor, y_pm1: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    logits = scale * sim + bias
    pos_mask = y_pm1 > 0
    neg_mask = ~pos_mask
    losses = -F.logsigmoid(y_pm1 * logits)
    l_pos = losses[pos_mask].mean() if pos_mask.any() else torch.tensor(0.0, device=sim.device)
    l_neg = losses[neg_mask].mean() if neg_mask.any() else torch.tensor(0.0, device=sim.device)
    return 0.5 * (l_pos + l_neg)


def supcon_loss(feats: torch.Tensor, labels: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    b = feats.shape[0]
    if b < 2:
        return torch.tensor(0.0, device=feats.device)
    sim = (feats @ feats.T) / temp
    eye = torch.eye(b, device=feats.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    valid = pos_mask.sum(dim=1) > 0
    if not valid.any():
        return torch.tensor(0.0, device=feats.device)
    mean_log_prob_pos = (pos_mask[valid].float() * log_prob[valid]).sum(dim=1) / pos_mask[valid].sum(dim=1).float()
    return -mean_log_prob_pos.mean()


def centroid_ce_loss(feats: torch.Tensor, labels: torch.Tensor, num_classes: int, scale: float = 16.0, label_smoothing: float = 0.05) -> torch.Tensor:
    # Prototype classification matching blueprint SymbolDict::classify
    present = []
    protos = []
    for c in range(num_classes):
        m = labels == c
        if m.sum() >= 2:
            protos.append(F.normalize(feats[m].mean(dim=0), dim=-1))
            present.append(c)
    if len(present) < 2:
        return torch.tensor(0.0, device=feats.device)
    p_mat = torch.stack(protos)
    remap = torch.full((num_classes,), -1, dtype=torch.long)
    for idx, c in enumerate(present):
        remap[c] = idx
    tgt = remap[labels]
    valid = tgt >= 0
    if not valid.any():
        return torch.tensor(0.0, device=feats.device)
    return F.cross_entropy((feats[valid] @ p_mat.T) * scale, tgt[valid], label_smoothing=label_smoothing)


def auc_np(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    order = x.argsort()
    rank = np.empty(len(x))
    rank[order] = np.arange(1, len(x) + 1)
    return float((rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def find_teacher_file(tdir: Path | None, stem: str):
    if not tdir or not tdir.is_dir():
        return None
    for cand in sorted(tdir.glob(f"{stem}.p*.bin")):
        return str(cand)
    return None


def add_manifest_source(pages, clean_index, sd_by_stem, phrase_map, manifest_path: Path, raw_dir: Path, teacher_dir: Path | None, maxp: int, is_doc: bool):
    items = json.loads(manifest_path.read_text(encoding="utf8"))
    added = 0
    for item in items:
        pid_id = item["id"]
        safe = pid_id.replace("/", "_").replace("\\", "_")
        rpath = raw_dir / f"{safe}.p{maxp}.raw.bin"
        if not rpath.is_file():
            continue
        r, c, feat = load_raw_grid(str(rpath))
        zmask, tboxes = box_patch_labels(item.get("gt", []), float(item["width"]), float(item["height"]), r, c)
        if pid_id in sd_by_stem:
            sd_p = sd_by_stem[pid_id]
            for cr in sd_p.get("crops", []):
                txt = (cr.get("text") or "").strip()
                if cr.get("mean_confidence", 0.0) >= 0.70 and txt in phrase_map:
                    _, extra_tb = box_patch_labels([{"kind": "value", "box": cr["bbox"], "text": txt}], sd_p["width"], sd_p["height"], r, c)
                    tboxes.extend(extra_tb)
        t_file = find_teacher_file(teacher_dir, safe)
        t_gram, t_pooled, t_mean = load_teacher_page_targets(t_file, r, c) if t_file else (None, None, None)
        idx = len(pages)
        cid = item.get("clean_id")
        if cid and cid == pid_id:
            clean_index[pid_id] = idx
        pages.append(
            {
                "id": pid_id,
                "clean_id": cid if cid != pid_id else None,
                "group": item.get("group", pid_id),
                "rows": r,
                "cols": c,
                "feat": feat,
                "zone_mask": torch.from_numpy(zmask),
                "text_boxes": [(p_idx, txt) for p_idx, txt in tboxes if txt in phrase_map],
                "is_doc": is_doc,
                "t_gram": t_gram,
                "t_pooled": t_pooled,
                "t_mean": t_mean,
            }
        )
        added += 1
    return added


def cmd_train(args):
    torch.set_num_threads(max(1, min(16, os.cpu_count() or 8)))
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)

    zoro_root = Path(args.zoro_root)
    bp_root = Path(args.blueprint_root)
    maxp = args.max_patches

    embeds_cat = load_file(args.token_embeds)["embeds"]
    ids_meta = json.loads(Path(f"{args.token_embeds}.ids.json").read_text(encoding="utf8"))
    phrase_map = {}
    for entry in ids_meta:
        s, l = entry["start"], entry["len"]
        phrase_map[entry["phrase"]] = embeds_cat[s : s + l]
    print(f"Loaded {len(phrase_map)} phrase token embeddings ({tuple(embeds_cat.shape)}).")

    sd_by_stem = {}
    for sdp in ([args.self_distill] if args.self_distill else []) + list(args.extra_self_distill or []):
        if Path(sdp).is_file():
            for p in json.loads(Path(sdp).read_text(encoding="utf8")):
                sd_by_stem[p["stem"]] = p

    pages = []
    clean_index = {}
    forms_dir = zoro_root / "out" / "forms"
    forms_raw = Path(args.forms_raw)
    forms_teacher = Path(args.forms_teacher) if args.forms_teacher else None
    for raw_path in sorted(forms_raw.glob(f"*.p{maxp}.raw.bin")):
        stem = raw_path.name.split(".")[0]
        gt_path = forms_dir / f"{stem}.json"
        if not gt_path.exists():
            continue
        gt = json.loads(gt_path.read_text(encoding="utf8"))
        r, c, feat = load_raw_grid(str(raw_path))
        zmask, tboxes = box_patch_labels(gt["gt"], gt["width"], gt["height"], r, c)
        if stem in sd_by_stem:
            sd_p = sd_by_stem[stem]
            for cr in sd_p.get("crops", []):
                txt = (cr.get("text") or "").strip()
                if cr.get("mean_confidence", 0.0) >= 0.70 and txt in phrase_map:
                    _, extra_tb = box_patch_labels([{"kind": "value", "box": cr["bbox"], "text": txt}], sd_p["width"], sd_p["height"], r, c)
                    tboxes.extend(extra_tb)
        t_file = find_teacher_file(forms_teacher, stem)
        t_gram, t_pooled, t_mean = load_teacher_page_targets(t_file, r, c) if t_file else (None, None, None)
        pages.append(
            {
                "id": stem,
                "clean_id": None,
                "group": gt.get("doc", stem),
                "rows": r,
                "cols": c,
                "feat": feat,
                "zone_mask": torch.from_numpy(zmask),
                "text_boxes": [(p_idx, txt) for p_idx, txt in tboxes if txt in phrase_map],
                "is_doc": True,
                "t_gram": t_gram,
                "t_pooled": t_pooled,
                "t_mean": t_mean,
            }
        )

    pid_teacher = Path(args.pid_teacher) if args.pid_teacher else None
    n_pid = add_manifest_source(pages, clean_index, sd_by_stem, phrase_map, Path(args.pid_manifest), Path(args.pid_raw), pid_teacher, maxp, False)
    n_extra = 0
    for spec in args.extra_sources or []:
        parts = spec.split("::")
        mpath, rpath = Path(parts[0]), Path(parts[1])
        tpath = Path(parts[2]) if len(parts) > 2 and parts[2] else None
        n_extra += add_manifest_source(pages, clean_index, sd_by_stem, phrase_map, mpath, rpath, tpath, maxp, True)
    print(f"Loaded {len(pages)} training pages (forms+P&ID={len(pages)-n_extra}, diverse_extra={n_extra}).")

    # Symbol train crops (+ optional augmented training symbols)
    sym_idx = json.loads((bp_root / "out" / "symbols" / "train.json").read_text(encoding="utf8"))
    sym_classes = sym_idx["classes"]
    sym_raw = Path(args.symbols_raw)
    sym_teacher = Path(args.symbols_teacher) if args.symbols_teacher else None
    symbols = []
    for i, s in enumerate(sym_idx["samples"]):
        rpath = sym_raw / f"train_{i}.p64.raw.bin"
        if not rpath.exists():
            continue
        r, c, feat = load_raw_grid(str(rpath))
        tf = find_teacher_file(sym_teacher, f"train_{i}")
        tp, tm = load_teacher_symbol_targets(tf) if tf else (None, None)
        symbols.append({"rows": r, "cols": c, "feat": feat, "label": sym_classes.index(s["class"]), "class": s["class"], "t_pooled": tp, "t_mean": tm})

    for spec in args.extra_symbols or []:
        parts = spec.split("::")
        mpath, rdir = Path(parts[0]), Path(parts[1])
        tdir = Path(parts[2]) if len(parts) > 2 and parts[2] else None
        extra_s = json.loads(mpath.read_text(encoding="utf8"))
        for item in extra_s.get("samples", []):
            sid = item["id"].replace("/", "_").replace("\\", "_")
            rp = rdir / f"{sid}.p64.raw.bin"
            if not rp.is_file() or item["class"] not in sym_classes:
                continue
            r, c, feat = load_raw_grid(str(rp))
            tf = find_teacher_file(tdir, sid)
            tp, tm = load_teacher_symbol_targets(tf) if tf else (None, None)
            symbols.append({"rows": r, "cols": c, "feat": feat, "label": sym_classes.index(item["class"]), "class": item["class"], "t_pooled": tp, "t_mean": tm})

    sym_by_cls = {}
    for s in symbols:
        sym_by_cls.setdefault(s["label"], []).append(s)
    print(f"Loaded {len(symbols)} training symbol crops across {len(sym_classes)} classes.")

    val_pages = []
    if args.forms_test_raw and Path(args.forms_test_raw).exists():
        ft_dir = zoro_root / "out" / "forms_test"
        for raw_path in sorted(Path(args.forms_test_raw).glob(f"*.p{maxp}.raw.bin"))[:16]:
            stem = raw_path.name.split(".")[0]
            gt_path = ft_dir / f"{stem}.json"
            if gt_path.exists():
                gt = json.loads(gt_path.read_text(encoding="utf8"))
                r, c, feat = load_raw_grid(str(raw_path))
                zmask, _ = box_patch_labels(gt["gt"], gt["width"], gt["height"], r, c)
                val_pages.append({"rows": r, "cols": c, "feat": feat, "zone_mask": zmask})

    model = PySiglitHead(in_dim=1024, text_in_dim=1536, dim=args.dim, num_heads=args.num_heads, mlp_dim=args.mlp_dim, use_pos_2d=True)
    if args.init_from and Path(args.init_from).is_file():
        model.apply_exported_state(load_file(args.init_from))
        print(f"Warm-started model weights from {args.init_from}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    zone_keys = list(ZONE_QUERIES.keys())
    all_page_phrases = [txt for p in pages for _, txt in p["text_boxes"]]
    pid_clean_ids = [idx for idx, p in enumerate(pages) if p["clean_id"] is None and not p["is_doc"]]
    pid_aug_ids = [idx for idx, p in enumerate(pages) if p["clean_id"] is not None and not p["is_doc"]]

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(pages)))
        rng.shuffle(order)

        tot_loss = 0.0
        n_steps = 0

        for start in range(0, len(order), args.batch_pages):
            batch_ids = order[start : start + args.batch_pages]
            # Guarantee >=2 clean P&ID masters per step so inter-master separation learns steadily
            if len(pid_clean_ids) >= 2:
                m_picks = rng.sample(pid_clean_ids, 2)
                for mp_i in m_picks:
                    if mp_i not in batch_ids:
                        batch_ids.append(mp_i)

            opt.zero_grad()

            zone_vecs = torch.stack([model.forward_text(phrase_map[rng.choice(ZONE_QUERIES[zk])]) for zk in zone_keys])

            loss_patch = torch.tensor(0.0)
            loss_geom = torch.tensor(0.0)
            loss_teacher_sp = torch.tensor(0.0)
            loss_scan = torch.tensor(0.0)
            teacher_sp_cnt = 0
            scan_cnt = 0

            batch_texts = []
            for pid in batch_ids:
                for _, txt in pages[pid]["text_boxes"][:2]:
                    if txt not in batch_texts:
                        batch_texts.append(txt)
            while len(batch_texts) < 12 and all_page_phrases:
                cand = rng.choice(all_page_phrases)
                if cand not in batch_texts:
                    batch_texts.append(cand)
            batch_texts = batch_texts[:16]
            text_vecs = torch.stack([model.forward_text(phrase_map[t]) for t in batch_texts]) if batch_texts else None
            q_all = torch.cat([zone_vecs, text_vecs], dim=0) if text_vecs is not None else zone_vecs

            scale = model.logit_scale.exp().clamp(max=100.0)
            bias = model.logit_bias

            page_patches = []
            page_pooled = []
            page_means = []
            page_groups = []
            page_shapes = []
            t_pooled_list = []
            t_mean_list = []
            t_idx_list = []
            clean_cache = {}

            for pid in batch_ids:
                p = pages[pid]
                raw = p["feat"].float().reshape(-1, 1024)
                patches, pooled = model.forward_vision(raw, p["rows"], p["cols"])
                mp_vec = F.normalize(patches.mean(dim=0), dim=-1)
                b_i = len(page_patches)
                page_patches.append(patches)
                page_pooled.append(pooled)
                page_means.append(mp_vec)
                page_groups.append(p["group"])
                page_shapes.append((p["rows"], p["cols"]))
                if p["t_pooled"] is not None:
                    t_pooled_list.append(p["t_pooled"].float())
                    t_mean_list.append(p["t_mean"].float())
                    t_idx_list.append(b_i)

                n_p = patches.shape[0]
                y = torch.full((n_p, q_all.shape[0]), -1.0)
                for zk_idx in range(len(zone_keys)):
                    pos_idx = p["zone_mask"][:, zk_idx]
                    y[pos_idx, zk_idx] = 1.0
                if text_vecs is not None:
                    t_map = {t: len(zone_keys) + ti for ti, t in enumerate(batch_texts)}
                    for p_indices, txt in p["text_boxes"]:
                        if txt in t_map:
                            y[p_indices, t_map[txt]] = 1.0

                sim = patches @ q_all.T
                loss_patch = loss_patch + siglip_loss(sim, y, scale, bias)

                raw_n = F.normalize(raw, dim=-1)
                g_raw = raw_n @ raw_n.T
                g_pred = patches @ patches.T
                loss_geom = loss_geom + F.mse_loss(g_pred, g_raw)

                if p["t_gram"] is not None:
                    loss_teacher_sp = loss_teacher_sp + F.mse_loss(g_pred, p["t_gram"].float())
                    teacher_sp_cnt += 1

                cid = p["clean_id"]
                if cid is not None and cid in clean_index and clean_index[cid] != pid:
                    if cid not in clean_cache:
                        cp = pages[clean_index[cid]]
                        c_raw = cp["feat"].float().reshape(-1, 1024)
                        c_patches, _ = model.forward_vision(c_raw, cp["rows"], cp["cols"])
                        clean_cache[cid] = c_patches
                    c_patches = clean_cache[cid]
                    if c_patches.shape == patches.shape:
                        loss_scan = loss_scan + (1.0 - (patches * c_patches).sum(dim=-1).mean())
                        scan_cnt += 1

            loss_patch = loss_patch / len(batch_ids)
            loss_geom = loss_geom / len(batch_ids)
            if teacher_sp_cnt > 0:
                loss_teacher_sp = loss_teacher_sp / teacher_sp_cnt
            if scan_cnt > 0:
                loss_scan = loss_scan / scan_cnt

            # Global page-to-page consistency + teacher batch similarity
            loss_page_global = torch.tensor(0.0)
            if len(page_pooled) >= 4:
                pp = torch.stack(page_pooled)
                grp_ids = torch.tensor([hash(g) for g in page_groups], dtype=torch.long)
                loss_page_global = supcon_loss(pp, grp_ids, temp=0.07)

            loss_teacher_batch = torch.tensor(0.0)
            if len(t_idx_list) >= 4:
                sp = torch.stack([page_pooled[i] for i in t_idx_list])
                sm = torch.stack([page_means[i] for i in t_idx_list])
                tp = torch.stack(t_pooled_list)
                tm = torch.stack(t_mean_list)
                loss_teacher_batch = F.mse_loss(sp @ sp.T, tp @ tp.T) + F.mse_loss(sm @ sm.T, tm @ tm.T)

            # Explicit spatial patch contrastive matching on P&ID masters + scans (directly optimizes Suite 2 cosine margin)
            loss_master_match = torch.tensor(0.0)
            if pid_aug_ids and len(pid_clean_ids) >= 4:
                aug_idx = rng.choice(pid_aug_ids)
                ap_item = pages[aug_idx]
                pos_cid = clean_index.get(ap_item["clean_id"])
                same_shape_negs = [
                    ci for ci in pid_clean_ids
                    if ci != pos_cid and pages[ci]["group"] != ap_item["group"] and (pages[ci]["rows"], pages[ci]["cols"]) == (ap_item["rows"], ap_item["cols"])
                ]
                if pos_cid is not None and len(same_shape_negs) >= 3:
                    cand_cids = [pos_cid] + rng.sample(same_shape_negs, min(5, len(same_shape_negs)))
                    ap_patches, _ = model.forward_vision(ap_item["feat"].float().reshape(-1, 1024), ap_item["rows"], ap_item["cols"])
                    sims_m = []
                    for ci in cand_cids:
                        mp_item = pages[ci]
                        m_patches, _ = model.forward_vision(mp_item["feat"].float().reshape(-1, 1024), mp_item["rows"], mp_item["cols"])
                        sims_m.append((ap_patches * m_patches).sum(dim=-1).mean())
                    logits_m = torch.stack(sims_m) / 0.04
                    loss_master_match = F.cross_entropy(logits_m.unsqueeze(0), torch.tensor([0], dtype=torch.long))

            # Explicit spatial patch separation between DIFFERENT groups sharing the same grid
            loss_master_margin = torch.tensor(0.0)
            sep_cnt = 0
            for i in range(len(page_patches)):
                for j in range(i + 1, len(page_patches)):
                    if page_shapes[i] == page_shapes[j] and page_groups[i] != page_groups[j]:
                        c_ij = (page_patches[i] * page_patches[j]).sum(dim=-1).mean()
                        loss_master_margin = loss_master_margin + F.relu(c_ij - 0.18).pow(2)
                        sep_cnt += 1
            if sep_cnt > 0:
                loss_master_margin = loss_master_margin / sep_cnt

            # Symbol SupCon + Centroid Cosine CE + Negative Margin + SigLIP2 Symbol Gram (88 balanced crops/step)
            loss_sym = torch.tensor(0.0)
            if symbols:
                sym_batch = []
                per_c = 8
                for lbl, pool in sym_by_cls.items():
                    sym_batch.extend(rng.sample(pool, min(per_c, len(pool))))
                rng.shuffle(sym_batch)
                sym_batch = sym_batch[:88]
                sym_pooled, sym_mean, sym_labels, st_p, st_m = [], [], [], [], []
                for sb in sym_batch:
                    raw_s = sb["feat"].float().reshape(-1, 1024)
                    raw_s = raw_s + 0.03 * torch.randn_like(raw_s)
                    sp, sg = model.forward_vision(raw_s, sb["rows"], sb["cols"])
                    sym_pooled.append(sg)
                    mp_v = F.normalize(sp.mean(dim=0), dim=-1)
                    sym_mean.append(mp_v)
                    sym_labels.append(sb["label"])
                    if sb["t_mean"] is not None:
                        st_p.append(sb["t_pooled"].float())
                        st_m.append(sb["t_mean"].float())
                sym_pooled_t = torch.stack(sym_pooled)
                sym_mean_t = torch.stack(sym_mean)
                sym_lbl_t = torch.tensor(sym_labels, dtype=torch.long)

                l_sup = 0.5 * (supcon_loss(sym_pooled_t, sym_lbl_t, 0.12) + supcon_loss(sym_mean_t, sym_lbl_t, 0.12))
                l_cent = 0.5 * (
                    centroid_ce_loss(sym_pooled_t, sym_lbl_t, len(sym_classes), scale=10.0, label_smoothing=0.08)
                    + centroid_ce_loss(sym_mean_t, sym_lbl_t, len(sym_classes), scale=10.0, label_smoothing=0.08)
                )
                sym_q = torch.stack([model.forward_text(phrase_map[rng.choice(SYMBOL_TEXTS[cn])]) for cn in sym_classes])
                y_sym = torch.full((len(sym_batch), len(sym_classes)), -1.0)
                for bi, lbl in enumerate(sym_labels):
                    y_sym[bi, lbl] = 1.0
                l_txt = siglip_loss(sym_pooled_t @ sym_q.T, y_sym, scale, bias)
                l_t_sym = torch.tensor(0.0)
                if len(st_m) == len(sym_batch):
                    tm_s = torch.stack(st_m)
                    tp_s = torch.stack(st_p)
                    l_t_sym = 0.5 * (F.mse_loss(sym_mean_t @ sym_mean_t.T, tm_s @ tm_s.T) + F.mse_loss(sym_pooled_t @ sym_pooled_t.T, tp_s @ tp_s.T))
                loss_sym = 0.5 * l_sup + 0.5 * l_cent + 0.4 * l_txt + 3.0 * l_t_sym

            loss = (
                loss_patch
                + 0.6 * loss_geom
                + 1.6 * loss_teacher_sp
                + 1.0 * loss_teacher_batch
                + 1.5 * loss_scan
                + 1.5 * loss_master_match
                + 3.0 * loss_master_margin
                + 0.4 * loss_page_global
                + 3.0 * loss_sym
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.detach().item())
            n_steps += 1

        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_msg = ""
            if val_pages:
                model.eval()
                with torch.no_grad():
                    zq = torch.stack([model.forward_text(phrase_map[ZONE_QUERIES[zk][0]]) for zk in zone_keys])
                    pos_s = [[] for _ in zone_keys]
                    neg_s = [[] for _ in zone_keys]
                    for vp in val_pages:
                        patches, _ = model.forward_vision(vp["feat"].float().reshape(-1, 1024), vp["rows"], vp["cols"])
                        sims = (patches @ zq.T).numpy()
                        zm = vp["zone_mask"]
                        for k in range(len(zone_keys)):
                            pos_s[k].append(sims[zm[:, k], k])
                            neg_s[k].append(sims[~zm[:, k], k])
                    aucs = [auc_np(np.concatenate(pos_s[k]), np.concatenate(neg_s[k])) for k in range(len(zone_keys))]
                    val_msg = " | val_phrase_AUC=[" + " ".join(f"{zk}:{a:.3f}" for zk, a in zip(zone_keys, aucs)) + "]"
            sc_v = float(model.logit_scale.detach().exp().item())
            bs_v = float(model.logit_bias.detach().item())
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={tot_loss / max(1, n_steps):.4f} scale={sc_v:.2f} bias={bs_v:.2f}{val_msg}", flush=True)

    meta = {
        "version": "2",
        "tap": "post_layernorm_14x14",
        "in_dim": str(model.in_dim),
        "text_in_dim": str(model.text_in_dim),
        "dim": str(model.dim),
        "num_heads": str(model.num_heads),
        "mlp_dim": str(model.mlp_dim),
        "default_max_patches": str(maxp),
        "use_pos_2d": "true" if model.use_pos_2d else "false",
    }
    state = model.export_state()
    for out_path in args.out:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, str(op), metadata=meta)
        print(f"Saved GLM-SigLiT head ({op.stat().st_size / 1e6:.2f} MB) -> {op}")

    if args.parity_out and pages:
        model.eval()
        model.apply_exported_state(load_file(args.out[0]))
        with torch.no_grad():
            p0 = pages[0]
            raw = p0["feat"].float().reshape(-1, 1024)
            patches, pooled = model.forward_vision(raw, p0["rows"], p0["cols"])
            sample_phrases = ["서명 날인 도장", "문서 제목 표제란", "표 테이블"]
            q_vecs = [model.forward_text(phrase_map[sp]).tolist() for sp in sample_phrases]
            parity = {
                "page_id": p0["id"],
                "rows": p0["rows"],
                "cols": p0["cols"],
                "patches_head": patches[:4, :16].tolist(),
                "pooled": pooled.tolist(),
                "phrases": sample_phrases,
                "phrase_vecs": q_vecs,
            }
            Path(args.parity_out).write_text(json.dumps(parity), encoding="utf8")
            print(f"Saved parity fixture -> {args.parity_out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-aug")
    p1.add_argument("--zoro-root", required=True)
    p1.add_argument("--blueprint-root", required=True)
    p1.add_argument("--pid-out", required=True)
    p1.add_argument("--phrases-out", required=True)
    p1.add_argument("--self-distill", default="")
    p1.add_argument("--extra-self-distill", nargs="*", default=[])
    p1.add_argument("--extra-manifests", nargs="*", default=[])
    p1.add_argument("--max-phrases", type=int, default=2600)
    p1.add_argument("--aug-per-master", type=int, default=4)

    p2 = sub.add_parser("train")
    p2.add_argument("--zoro-root", required=True)
    p2.add_argument("--blueprint-root", required=True)
    p2.add_argument("--max-patches", type=int, default=384)
    p2.add_argument("--dim", type=int, default=384)
    p2.add_argument("--num-heads", type=int, default=8)
    p2.add_argument("--mlp-dim", type=int, default=768)
    p2.add_argument("--epochs", type=int, default=45)
    p2.add_argument("--batch-pages", type=int, default=12)
    p2.add_argument("--lr", type=float, default=1.5e-3)
    p2.add_argument("--forms-raw", required=True)
    p2.add_argument("--forms-teacher", default="")
    p2.add_argument("--forms-test-raw", default="")
    p2.add_argument("--pid-manifest", required=True)
    p2.add_argument("--pid-raw", required=True)
    p2.add_argument("--pid-teacher", default="")
    p2.add_argument("--symbols-raw", required=True)
    p2.add_argument("--symbols-teacher", default="")
    p2.add_argument("--extra-sources", nargs="*", default=[])
    p2.add_argument("--extra-symbols", nargs="*", default=[])
    p2.add_argument("--token-embeds", required=True)
    p2.add_argument("--self-distill", default="")
    p2.add_argument("--extra-self-distill", nargs="*", default=[])
    p2.add_argument("--init-from", default="")
    p2.add_argument("--parity-out", default="")
    p2.add_argument("--out", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "prepare-aug":
        cmd_prepare_aug(args)
    elif args.cmd == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
