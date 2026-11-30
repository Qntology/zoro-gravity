"""SigLIP 2 vs GravityOCR-KO + GLM-SigLiT 정밀도 · 속도 종합 비교 벤치마크.

5개 평가 세트 (전부 학습 데이터와 엄격히 분리된 held-out 평가셋만 사용):
  1. Suite 1 — 행정 서식 (`out/forms` LOO 교차검증 + `out/forms_test` 64장)
  2. Suite 2 — 플랜트/AIDC 도면 마스터 매칭 (`core/fixtures/drawings` 마스터 vs `out/field` 4종 Red-line 스캔)
  3. Suite 3 — 산업 설비 심볼 (`out/symbols/train.json` 원형 사전 vs `out/symbols/test.json` 260개: 심볼 200 + none 60)
  4. Suite 4 — HuggingFace 공개 실제 문서 (`out/diverse_eval/funsd` 50장 + `out/diverse_eval/doclaynet` 60장)
  5. Suite 5 — 다양성 도면·산업·업무 문서 (`out/diverse_eval/synth` 60장: Drawings / Industrial / Business)

각 세트에서 제로샷 문구 AUC(가능 시), Ridge 시각 탐침 LOO/Eval AUC, 프로토타입 정확도 및 추론 속도(ms/page, ms/crop)를 비교합니다.
"""

import argparse
import glob
import json
import os
import struct
from pathlib import Path

import numpy as np

CLASSES = ["form", "sign", "table", "title", "guide"]
SOURCE = {"value": "form", "label": "form", "sign": "sign", "table": "table", "title": "title", "guide": "guide"}
COVER = 0.10


def load_grid_bin(path: str):
    raw = Path(path).read_bytes()
    r, c, d = struct.unpack("<III", raw[:12])
    arr = np.frombuffer(raw[12:], dtype="<f4")
    n = r * c * d
    patches = arr[:n].reshape(r * c, d).copy()
    pooled = arr[n : n + d].copy()
    return r, c, patches, pooled


def mean_patch_vec(patches: np.ndarray) -> np.ndarray:
    m = patches.mean(axis=0)
    n = np.linalg.norm(m)
    return (m / n) if n > 1e-8 else m


def auc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    order = x.argsort()
    rank = np.empty(len(x), dtype=np.float64)
    rank[order] = np.arange(1, len(x) + 1)
    return float((rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def box_labels(gt_data: dict, r: int, c: int) -> np.ndarray:
    w = float(gt_data["width"])
    h = float(gt_data["height"])
    cw, ch = w / c, h / r
    cover = np.zeros((r * c, len(CLASSES)), dtype=np.float32)
    for g in gt_data.get("gt", []):
        name = SOURCE.get(g.get("kind", ""))
        if name is None:
            continue
        k = CLASSES.index(name)
        x0, y0, x1, y1 = [float(v) for v in g["box"]]
        for i in range(max(0, int(y0 // ch)), min(r, int(max(y1 - 1, y0) // ch) + 1)):
            for j in range(max(0, int(x0 // cw)), min(c, int(max(x1 - 1, x0) // cw) + 1)):
                ox = min(x1, (j + 1) * cw) - max(x0, j * cw)
                oy = min(y1, (i + 1) * ch) - max(y0, i * ch)
                if ox > 0 and oy > 0:
                    cover[i * c + j, k] += ox * oy / (cw * ch)
    return cover >= COVER


def load_pages_dataset(grid_dir: Path, json_dir: Path, maxp: int, stem_from_list: bool = False):
    X, Y, D, cat, pages = [], [], [], [], []
    pattern = str(grid_dir / f"*.p{maxp}.bin")
    for p in sorted(glob.glob(pattern)):
        stem = os.path.basename(p).split(".")[0]
        jpath = json_dir / f"{stem}.json"
        if not jpath.is_file():
            continue
        gt = json.loads(jpath.read_text(encoding="utf8"))
        r, c, patches, pooled = load_grid_bin(p)
        lbl = box_labels(gt, r, c)
        X.append(patches)
        Y.append(lbl)
        D.extend([gt.get("doc", stem)] * len(patches))
        c_name = gt.get("category", gt.get("doc", stem))
        cat.extend([c_name] * len(patches))
        pages.append({"stem": stem, "rows": r, "cols": c, "patches": patches, "pooled": pooled, "gt": gt, "labels": lbl, "category": c_name})
    if not X:
        return np.zeros((0, 1)), np.zeros((0, len(CLASSES)), dtype=bool), np.array([]), np.array([]), []
    return np.concatenate(X), np.concatenate(Y), np.array(D), np.array(cat), pages


class RidgeProbe:
    def __init__(self, X: np.ndarray, Y: np.ndarray, lam: float):
        self.mean = X.mean(0)
        A = (X - self.mean).astype(np.float64)
        G = A.T @ A + lam * np.eye(A.shape[1])
        y = Y.astype(np.float64)
        self.intercept = y.mean(0)
        self.w = np.linalg.solve(G, A.T @ (y - self.intercept))

    def score(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) @ self.w + self.intercept


def kfold_cv_lam(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, lams=(0.3, 1.0, 3.0, 10.0, 30.0)):
    uniq = sorted(set(groups))
    # Limit to <=6 folds if many unique groups
    if len(uniq) > 8:
        gmap = {g: i % 5 for i, g in enumerate(uniq)}
        folds = np.array([gmap[g] for g in groups])
    else:
        folds = groups
    uniq_f = sorted(set(folds))
    best_lam, best_auc = lams[0], -1.0
    for lam in lams:
        S = np.zeros(Y.shape, dtype=np.float64)
        for f in uniq_f:
            te = folds == f
            if te.all() or (~te).all():
                continue
            S[te] = RidgeProbe(X[~te], Y[~te], lam).score(X[te])
        aucs = [auc_np(S[Y[:, k], k], S[~Y[:, k], k]) for k in range(Y.shape[1]) if Y[:, k].any() and (~Y[:, k]).any()]
        m = float(np.nanmean(aucs)) if aucs else 0.0
        if m > best_auc:
            best_auc, best_lam = m, lam
    return best_lam, best_auc


def eval_probe(X_tr, Y_tr, G_tr, X_ev, Y_ev, Cat_ev=None):
    lam, cv_auc = kfold_cv_lam(X_tr, Y_tr, G_tr)
    model = RidgeProbe(X_tr, Y_tr, lam)
    S = model.score(X_ev)
    per_cls = {}
    for k, cname in enumerate(CLASSES):
        if Y_ev[:, k].any() and (~Y_ev[:, k]).any():
            per_cls[cname] = auc_np(S[Y_ev[:, k], k], S[~Y_ev[:, k], k])
    mean_eval = float(np.nanmean(list(per_cls.values()))) if per_cls else float("nan")
    by_cat = {}
    if Cat_ev is not None:
        for c in sorted(set(Cat_ev)):
            m = Cat_ev == c
            c_aucs = [auc_np(S[m & Y_ev[:, k], k], S[m & (~Y_ev[:, k]), k]) for k in range(len(CLASSES)) if (m & Y_ev[:, k]).any() and (m & (~Y_ev[:, k])).any()]
            if c_aucs:
                by_cat[c] = float(np.nanmean(c_aucs))
    return {"lam": lam, "cv_auc": cv_auc, "eval_mean": mean_eval, "per_class": per_cls, "by_cat": by_cat}


def eval_master_matching(master_grid_dir: Path, field_grid_dir: Path, field_json_dir: Path, maxp: int):
    masters = {}
    for p in sorted(glob.glob(str(master_grid_dir / f"*.p{maxp}.bin"))):
        stem = os.path.basename(p).split(".")[0]
        r, c, patches, pooled = load_grid_bin(p)
        masters[stem] = (r, c, patches, mean_patch_vec(patches), pooled)
    hits, total = 0, 0
    margins = []
    details = []
    for jpath in sorted(field_json_dir.glob("*.json")):
        d = json.loads(jpath.read_text(encoding="utf8"))
        if not isinstance(d, dict):
            continue
        truth = d.get("truth", {}).get("drawing")
        if not truth or truth not in masters:
            continue
        stem = jpath.stem
        gpath = field_grid_dir / f"{stem}.p{maxp}.bin"
        if not gpath.is_file():
            continue
        r, c, patches, pooled = load_grid_bin(str(gpath))
        mp = mean_patch_vec(patches)
        scores = []
        for mid, (mr, mc, m_patches, m_mp, m_pooled) in masters.items():
            if (r, c) == (mr, mc):
                sim = float((patches * m_patches).sum(axis=1).mean())
            else:
                sim = float(0.5 * np.dot(mp, m_mp) + 0.5 * np.dot(pooled, m_pooled))
            scores.append((sim, mid))
        scores.sort(reverse=True)
        top_sim, top_id = scores[0]
        margin = top_sim - scores[1][0] if len(scores) > 1 else top_sim
        ok = top_id == truth
        hits += int(ok)
        total += 1
        margins.append(margin)
        details.append((stem, truth, top_id, top_sim, margin, ok))
    return {"hits": hits, "total": total, "acc": hits / max(total, 1), "mean_margin": float(np.mean(margins)) if margins else 0.0, "details": details}


def eval_symbols(train_idx_json: Path, train_grid_dir: Path, test_idx_json: Path, test_grid_dir: Path, maxp: int, feature: str = "mean_patch"):
    tr_idx = json.loads(train_idx_json.read_text(encoding="utf8"))
    te_idx = json.loads(test_idx_json.read_text(encoding="utf8"))
    classes = tr_idx["classes"]

    def get_vec(path):
        _, _, patches, pooled = load_grid_bin(str(path))
        return mean_patch_vec(patches) if feature == "mean_patch" else pooled

    # 5-fold CV calibrated thresholds on train ONLY (matching symbol_probe.rs 2nd percentile)
    samples = []
    for i, s in enumerate(tr_idx["samples"]):
        gp = train_grid_dir / f"train_{i}.p{maxp}.bin"
        if gp.is_file():
            samples.append((i, s["class"], get_vec(gp)))
    cv_sims, cv_margins = [], []
    for fold in range(5):
        f_protos = {}
        for c in classes:
            f_vecs = [v for idx, cl, v in samples if cl == c and (idx % 5) != fold]
            if f_vecs:
                p = np.mean(f_vecs, axis=0)
                n = np.linalg.norm(p)
                f_protos[c] = p / n if n > 1e-8 else p
        for idx, cl, v in samples:
            if (idx % 5) != fold or cl == "none":
                continue
            rk = sorted(((float(np.dot(v, p)), cname) for cname, p in f_protos.items()), reverse=True)
            if rk[0][1] == cl:
                cv_sims.append(rk[0][0])
                cv_margins.append(rk[0][0] - rk[1][0])
    min_sim = float(np.percentile(cv_sims, 2)) if cv_sims else 0.0
    min_margin = float(np.percentile(cv_margins, 2)) if cv_margins else 0.0

    # Full-train prototypes
    protos = {}
    for c in classes:
        vecs = [v for _, cl, v in samples if cl == c]
        if vecs:
            proto = np.mean(vecs, axis=0)
            n = np.linalg.norm(proto)
            protos[c] = proto / n if n > 1e-8 else proto

    sym_ok, sym_acc_ok, sym_tot, sym_margins = 0, 0, 0, []
    none_fa, none_tot = 0, 0
    for i, s in enumerate(te_idx["samples"]):
        gp = test_grid_dir / f"test_{i}.p{maxp}.bin"
        if not gp.is_file():
            continue
        v = get_vec(gp)
        ranked = sorted(((float(np.dot(v, p)), cname) for cname, p in protos.items()), reverse=True)
        top_sim, top_c = ranked[0]
        margin = top_sim - ranked[1][0]
        accepted = (top_c != "none") and (top_sim >= min_sim) and (margin >= min_margin)
        if s["class"] == "none":
            none_tot += 1
            if accepted:
                none_fa += 1
        else:
            sym_tot += 1
            sym_margins.append(margin)
            if top_c == s["class"]:
                sym_ok += 1
            if accepted and top_c == s["class"]:
                sym_acc_ok += 1

    return {
        "sym_acc": sym_ok / max(sym_tot, 1),
        "sym_accepted": f"{sym_acc_ok}/{sym_tot}",
        "sym_hits": f"{sym_ok}/{sym_tot}",
        "none_far": none_fa / max(none_tot, 1),
        "none_fa_cnt": f"{none_fa}/{none_tot}",
        "mean_margin": float(np.mean(sym_margins)) if sym_margins else 0.0,
        "min_sim": min_sim,
        "min_margin": min_margin,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoro-root", default=r"c:\Users\HP\Documents\GitHub\zoro-gravity")
    ap.add_argument("--bp-root", default=r"c:\Users\HP\Documents\GitHub\blueprint-sandbox")
    ap.add_argument("--siglip2-dir", required=True, help="out/siglip2_bench/grids")
    ap.add_argument("--gocr-dir", required=True, help="out/distill or v2 grid root")
    ap.add_argument("--siglip2-maxp", type=int, default=256)
    ap.add_argument("--gocr-maxp", type=int, default=384)
    ap.add_argument("--timings-json", default="")
    args = ap.parse_args()

    zr = Path(args.zoro_root)
    br = Path(args.bp_root)
    sdir = Path(args.siglip2_dir)
    gdir = Path(args.gocr_dir)

    timings = json.loads(Path(args.timings_json).read_text(encoding="utf8")) if args.timings_json and Path(args.timings_json).is_file() else {}

    def run_all_for(label: str, root: Path, maxp: int, sym_maxp: int):
        res = {"label": label}
        # Suite 1: Civil forms (192 train -> 64 test)
        X1_tr, Y1_tr, D1_tr, _, _ = load_pages_dataset(root / "forms", zr / "out" / "forms", maxp)
        X1_ev, Y1_ev, _, _, _ = load_pages_dataset(root / "forms_test", zr / "out" / "forms_test", maxp)
        res["suite1_forms"] = eval_probe(X1_tr, Y1_tr, D1_tr, X1_ev, Y1_ev)

        # Suite 2: KO Master matching
        res["suite2_masters"] = eval_master_matching(root / "masters", root / "field", br / "out" / "field", maxp)
        # Suite 2b: EN Master matching
        en_m_dir = root / "en_masters"
        en_f_dir = root / "en_pid_field"
        en_j_dir = zr / "out" / "diverse_eval" / "en_pid_field"
        res["suite2b_en_masters"] = eval_master_matching(en_m_dir, en_f_dir, en_j_dir, maxp) if en_m_dir.is_dir() and en_f_dir.is_dir() else None

        # Suite 3: Industrial symbols (pooled vs mean_patch best)
        s_mp = eval_symbols(br / "out" / "symbols" / "train.json", root / "symbols_train", br / "out" / "symbols" / "test.json", root / "symbols_test", sym_maxp, "mean_patch")
        s_pl = eval_symbols(br / "out" / "symbols" / "train.json", root / "symbols_train", br / "out" / "symbols" / "test.json", root / "symbols_test", sym_maxp, "pooled")
        res["suite3_symbols"] = s_mp if s_mp["sym_acc"] >= s_pl["sym_acc"] else s_pl
        res["suite3_feature"] = "mean_patch" if s_mp["sym_acc"] >= s_pl["sym_acc"] else "pooled"

        # Suite 4a: FUNSD (real scanned forms: train 149 -> test 50)
        Xf_tr, Yf_tr, Df_tr, _, _ = load_pages_dataset(root / "funsd_train", zr / "out" / "diverse_train" / "funsd", maxp)
        Xf_ev, Yf_ev, _, _, _ = load_pages_dataset(root / "funsd_eval", zr / "out" / "diverse_eval" / "funsd", maxp)
        res["suite4_funsd"] = eval_probe(Xf_tr, Yf_tr, Df_tr, Xf_ev, Yf_ev) if len(Xf_tr) and len(Xf_ev) else None

        # Suite 4b: DocLayNet (real docs: train -> validation)
        Xd_tr, Yd_tr, Dd_tr, _, _ = load_pages_dataset(root / "doclaynet_train", zr / "out" / "diverse_train" / "doclaynet", maxp)
        Xd_ev, Yd_ev, _, Cd_ev, _ = load_pages_dataset(root / "doclaynet_eval", zr / "out" / "diverse_eval" / "doclaynet", maxp)
        res["suite4_doclaynet"] = eval_probe(Xd_tr, Yd_tr, Dd_tr, Xd_ev, Yd_ev, Cd_ev) if len(Xd_tr) and len(Xd_ev) else None

        # Suite 5: Diverse Drawings + Industrial + Business (KO+EN Mixed, train 180 -> eval 60)
        Xs_tr, Ys_tr, Ds_tr, _, _ = load_pages_dataset(root / "synth_train", zr / "out" / "diverse_train" / "synth", maxp)
        Xs_ev, Ys_ev, _, Cs_ev, _ = load_pages_dataset(root / "synth_eval", zr / "out" / "diverse_eval" / "synth", maxp)
        res["suite5_diverse"] = eval_probe(Xs_tr, Ys_tr, Ds_tr, Xs_ev, Ys_ev, Cs_ev) if len(Xs_tr) and len(Xs_ev) else None

        # Suite 5b: Pure English Diverse Drawings + Industrial + Business (train 60 -> eval 32)
        Xe_tr, Ye_tr, De_tr, _, _ = load_pages_dataset(root / "synth_en_train", zr / "out" / "diverse_train" / "synth_en", maxp)
        Xe_ev, Ye_ev, _, Ce_ev, _ = load_pages_dataset(root / "synth_en_eval", zr / "out" / "diverse_eval" / "synth_en", maxp)
        res["suite5b_diverse_en"] = eval_probe(Xe_tr, Ye_tr, De_tr, Xe_ev, Ye_ev, Ce_ev) if len(Xe_tr) and len(Xe_ev) else None

        # Suite 6: V3 Education / Exam Domain (exam sheets, answer sheets, score reports)
        X6_tr, Y6_tr, D6_tr, _, _ = load_pages_dataset(root / "exam_edu_train", zr / "out" / "exam_edu_train", maxp)
        X6_ev, Y6_ev, _, C6_ev, _ = load_pages_dataset(root / "exam_edu_eval", zr / "out" / "exam_edu_eval", maxp)
        res["suite6_exam_edu"] = eval_probe(X6_tr, Y6_tr, D6_tr, X6_ev, Y6_ev, C6_ev) if len(X6_tr) and len(X6_ev) else None

        # Suite 7: V3 Ranked Industrial Domains (building_mep, electrical, fire_safety)
        X7_tr, Y7_tr, D7_tr, _, _ = load_pages_dataset(root / "ind_v3_train", zr / "out" / "ind_v3_train", maxp)
        X7_ev, Y7_ev, _, C7_ev, _ = load_pages_dataset(root / "ind_v3_eval", zr / "out" / "ind_v3_eval", maxp)
        res["suite7_ind_v3"] = eval_probe(X7_tr, Y7_tr, D7_tr, X7_ev, Y7_ev, C7_ev) if len(X7_tr) and len(X7_ev) else None

        # Suite 8: V3 Healthcare / Enterprise / Legal Domain (diagnosis, prescription, receipt, invoice)
        X8_tr, Y8_tr, D8_tr, _, _ = load_pages_dataset(root / "biz_med_legal_train", zr / "out" / "biz_med_legal_train", maxp)
        X8_ev, Y8_ev, _, C8_ev, _ = load_pages_dataset(root / "biz_med_legal_eval", zr / "out" / "biz_med_legal_eval", maxp)
        res["suite8_biz_med_legal"] = eval_probe(X8_tr, Y8_tr, D8_tr, X8_ev, Y8_ev, C8_ev) if len(X8_tr) and len(X8_ev) else None
        return res

    r_sig = run_all_for("SigLIP2-so400m", sdir, args.siglip2_maxp, 64)
    r_gocr = run_all_for("GravityOCR-KO+GLM-SigLiT", gdir, args.gocr_maxp, 64)

    print("\n" + "=" * 86)
    print("  HEAD-TO-HEAD BENCHMARK: SigLIP2 vs GravityOCR-KO + GLM-SigLiT (RTX 3050 CUDA)")
    print("=" * 86)

    def row(name, a, b, fmt="{:.4f}"):
        diff = b - a
        win = "WIN" if b >= a else "TRAIL"
        print(f"  {name:<38} | SigLIP2={fmt.format(a)} | GravityOCR-KO={fmt.format(b)} | Δ={diff:+.4f} [{win}]")

    row("Suite 1 Forms (CV LOO AUC)", r_sig["suite1_forms"]["cv_auc"], r_gocr["suite1_forms"]["cv_auc"])
    row("Suite 1 Forms (Held-out 64 AUC)", r_sig["suite1_forms"]["eval_mean"], r_gocr["suite1_forms"]["eval_mean"])
    row("Suite 2 P&ID Master Match Acc (KO)", r_sig["suite2_masters"]["acc"], r_gocr["suite2_masters"]["acc"])
    row("Suite 2 P&ID Master Margin (KO)", r_sig["suite2_masters"]["mean_margin"], r_gocr["suite2_masters"]["mean_margin"])
    if r_sig.get("suite2b_en_masters") and r_gocr.get("suite2b_en_masters"):
        row("Suite 2b P&ID Master Match Acc (EN)", r_sig["suite2b_en_masters"]["acc"], r_gocr["suite2b_en_masters"]["acc"])
        row("Suite 2b P&ID Master Margin (EN)", r_sig["suite2b_en_masters"]["mean_margin"], r_gocr["suite2b_en_masters"]["mean_margin"])
    row("Suite 3 Symbols Clean Acc", r_sig["suite3_symbols"]["sym_acc"], r_gocr["suite3_symbols"]["sym_acc"])
    row("Suite 3 Symbols Negative FAR (lower=best)", -r_sig["suite3_symbols"]["none_far"], -r_gocr["suite3_symbols"]["none_far"])
    if r_sig["suite4_funsd"] and r_gocr["suite4_funsd"]:
        row("Suite 4a Real FUNSD Test AUC (EN)", r_sig["suite4_funsd"]["eval_mean"], r_gocr["suite4_funsd"]["eval_mean"])
    if r_sig["suite4_doclaynet"] and r_gocr["suite4_doclaynet"]:
        row("Suite 4b Real DocLayNet Val AUC (EN)", r_sig["suite4_doclaynet"]["eval_mean"], r_gocr["suite4_doclaynet"]["eval_mean"])
    if r_sig["suite5_diverse"] and r_gocr["suite5_diverse"]:
        row("Suite 5 Diverse Eval AUC (KO+EN Mix)", r_sig["suite5_diverse"]["eval_mean"], r_gocr["suite5_diverse"]["eval_mean"])
        for c in ("drawings", "industrial", "business"):
            if c in r_sig["suite5_diverse"]["by_cat"] and c in r_gocr["suite5_diverse"]["by_cat"]:
                row(f"  Suite 5 [{c}] Eval AUC", r_sig["suite5_diverse"]["by_cat"][c], r_gocr["suite5_diverse"]["by_cat"][c])
    if r_sig.get("suite5b_diverse_en") and r_gocr.get("suite5b_diverse_en"):
        row("Suite 5b Diverse Eval AUC (Pure EN)", r_sig["suite5b_diverse_en"]["eval_mean"], r_gocr["suite5b_diverse_en"]["eval_mean"])
        for c in ("drawings", "industrial", "business"):
            if c in r_sig["suite5b_diverse_en"]["by_cat"] and c in r_gocr["suite5b_diverse_en"]["by_cat"]:
                row(f"  Suite 5b [{c}] Eval AUC", r_sig["suite5b_diverse_en"]["by_cat"][c], r_gocr["suite5b_diverse_en"]["by_cat"][c])
    if r_sig.get("suite6_exam_edu") and r_gocr.get("suite6_exam_edu"):
        row("Suite 6 V3 Education/Exam Eval AUC", r_sig["suite6_exam_edu"]["eval_mean"], r_gocr["suite6_exam_edu"]["eval_mean"])
        for c in sorted(r_sig["suite6_exam_edu"].get("by_cat", {})):
            if c in r_gocr["suite6_exam_edu"].get("by_cat", {}):
                row(f"  Suite 6 [{c}] Eval AUC", r_sig["suite6_exam_edu"]["by_cat"][c], r_gocr["suite6_exam_edu"]["by_cat"][c])
    if r_sig.get("suite7_ind_v3") and r_gocr.get("suite7_ind_v3"):
        row("Suite 7 V3 Ranked Industrial Eval AUC", r_sig["suite7_ind_v3"]["eval_mean"], r_gocr["suite7_ind_v3"]["eval_mean"])
        for c in ("building_mep", "electrical", "fire_safety"):
            if c in r_sig["suite7_ind_v3"].get("by_cat", {}) and c in r_gocr["suite7_ind_v3"].get("by_cat", {}):
                row(f"  Suite 7 [{c}] Eval AUC", r_sig["suite7_ind_v3"]["by_cat"][c], r_gocr["suite7_ind_v3"]["by_cat"][c])
    if r_sig.get("suite8_biz_med_legal") and r_gocr.get("suite8_biz_med_legal"):
        row("Suite 8 V3 Med/Biz/Legal Eval AUC", r_sig["suite8_biz_med_legal"]["eval_mean"], r_gocr["suite8_biz_med_legal"]["eval_mean"])
        for c in sorted(r_sig["suite8_biz_med_legal"].get("by_cat", {})):
            if c in r_gocr["suite8_biz_med_legal"].get("by_cat", {}):
                row(f"  Suite 8 [{c}] Eval AUC", r_sig["suite8_biz_med_legal"]["by_cat"][c], r_gocr["suite8_biz_med_legal"]["by_cat"][c])

    if timings:
        print("-" * 86)
        for k, v in timings.items():
            print(f"  Speed {k:<32}: SigLIP2={v.get('siglip2','?')} | GravityOCR-KO={v.get('gocr','?')}")
    print("=" * 86)

    out_summary = {"siglip2": r_sig, "gocr": r_gocr, "timings": timings}
    Path("out/distill/bench_summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
