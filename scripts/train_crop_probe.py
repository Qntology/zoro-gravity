"""크롭용 시각 앵커 학습: GravityOCR-KO + GLM-SigLiT 패치 특징 → 영역 종류 (form · sign · table · title · guide).

사용법:
    # 기존 호환 위치 인자 또는 argparse 옵션 모두 지원:
    python scripts/train_crop_probe.py <특징 폴더> <서식 폴더> <출력.bin> [시험 특징 폴더] [시험 서식 폴더] [교차 검증 앵커 폴더]
    python scripts/train_crop_probe.py --max-patches 384 --feat out/distill/v2_grids/forms --forms out/forms \\
        --extra-source out/diverse_train/funsd/manifest.json::out/distill/v2_grids/funsd_train \\
        --out assets/GravityOCR-KO/crop_probe.bin --test-feat ... --test-forms ... --loo-dir ...

한국어 문구 앵커와 결합하거나 도메인 혼합 학습으로 처음 보는 서식 · 도면 · 산업 · 업무 문서에서도
정확하게 영역(값 · 서명 · 표 · 제목 · 고정 안내문)을 가릅니다.
출력 형식 (little endian): b"ZZP1", u32 k, u32 d, k 개의 (u32 길이, 이름), f32 mean[d], f32 weights[k*d], f32 intercept[k]
"""

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

CLASSES = ["form", "sign", "table", "title", "guide"]
SOURCE = {"value": "form", "label": "form", "sign": "sign", "table": "table", "title": "title", "guide": "guide"}
# 칸의 이 비율 이상을 덮으면 그 종류로 칩니다.
COVER = 0.10


def load_grid(path):
    raw = open(path, "rb").read()
    r, c, d = struct.unpack("<III", raw[:12])
    a = np.frombuffer(raw[12:], dtype="<f4")
    return r, c, a[: r * c * d].reshape(r * c, d)


def labels_of(gt, r, c):
    """칸마다 종류별로 덮인 비율"""
    cw, ch = gt["width"] / c, gt["height"] / r
    cover = np.zeros((r * c, len(CLASSES)), dtype=np.float32)
    for g in gt["gt"]:
        name = SOURCE.get(g["kind"])
        if name is None:
            continue
        k = CLASSES.index(name)
        x0, y0, x1, y1 = g["box"]
        for i in range(max(0, int(y0 // ch)), min(r, int(max(y1 - 1, y0) // ch) + 1)):
            for j in range(max(0, int(x0 // cw)), min(c, int(max(x1 - 1, x0) // cw) + 1)):
                ox = min(x1, (j + 1) * cw) - max(x0, j * cw)
                oy = min(y1, (i + 1) * ch) - max(y0, i * ch)
                cover[i * c + j, k] += max(ox, 0) * max(oy, 0) / (cw * ch)
    return cover >= COVER


def load_set(feat, forms, maxp=384):
    X, Y, D, P = [], [], [], []
    paths = sorted(glob.glob(os.path.join(feat, f"*.p{maxp}.bin")))
    if not paths:
        # fallback to .p256.bin if maxp=384 has no files
        alt = 256 if maxp == 384 else 384
        paths = sorted(glob.glob(os.path.join(feat, f"*.p{alt}.bin")))
    for path in paths:
        stem = os.path.basename(path).split(".")[0]
        jpath = os.path.join(forms, stem + ".json")
        if not os.path.isfile(jpath):
            continue
        gt = json.load(open(jpath, encoding="utf8"))
        r, c, x = load_grid(path)
        X.append(x)
        Y.append(labels_of(gt, r, c))
        doc = gt.get("doc", stem)
        D += [doc] * len(x)
        P += [stem] * len(x)
    return np.concatenate(X), np.concatenate(Y), np.array(D), np.array(P)


def load_manifest_set(manifest_path, feat_dir, maxp=384):
    items = json.load(open(manifest_path, encoding="utf8"))
    X, Y, D, P = [], [], [], []
    for it in items:
        pid = it["id"]
        safe = pid.replace("/", "_").replace("\\", "_")
        fpath = os.path.join(feat_dir, f"{safe}.p{maxp}.bin")
        if not os.path.isfile(fpath):
            continue
        r, c, x = load_grid(fpath)
        X.append(x)
        Y.append(labels_of(it, r, c))
        doc = it.get("group", pid)
        D += [doc] * len(x)
        P += [safe] * len(x)
    if not X:
        return None
    return np.concatenate(X), np.concatenate(Y), np.array(D), np.array(P)


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    rank = np.empty(len(x))
    rank[x.argsort()] = np.arange(1, len(x) + 1)
    return (rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


class Ridge:
    def __init__(self, X, Y, lam):
        self.mean = X.mean(0)
        A = (X - self.mean).astype(np.float64)
        G = A.T @ A + lam * np.eye(A.shape[1])
        y = Y.astype(np.float64)
        self.intercept = y.mean(0)
        self.w = np.linalg.solve(G, A.T @ (y - self.intercept))

    def score(self, X):
        return (X - self.mean) @ self.w + self.intercept


def cv(X, Y, D, lam):
    S = np.zeros(Y.shape)
    uniq = sorted(set(D))
    if len(uniq) > 20:
        gmap = {g: i % 8 for i, g in enumerate(uniq)}
        folds = np.array([gmap[g] for g in D])
    else:
        folds = D
    for doc in sorted(set(folds)):
        te = folds == doc
        if te.all() or (~te).all():
            continue
        S[te] = Ridge(X[~te], Y[~te], lam).score(X[te])
    return [auc(S[Y[:, k], k], S[~Y[:, k], k]) for k in range(len(CLASSES))], S


def save(model, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ZZP1")
        f.write(struct.pack("<II", len(CLASSES), model.w.shape[0]))
        for name in CLASSES:
            b = name.encode()
            f.write(struct.pack("<I", len(b)) + b)
        f.write(model.mean.astype("<f4").tobytes())
        f.write(model.w.T.astype("<f4").tobytes())
        f.write(model.intercept.astype("<f4").tobytes())


def parse_args():
    if len(sys.argv) >= 4 and not sys.argv[1].startswith("-"):
        return argparse.Namespace(
            feat=sys.argv[1],
            forms=sys.argv[2],
            out=[sys.argv[3]],
            test_feat=sys.argv[4] if len(sys.argv) > 5 else "",
            test_forms=sys.argv[5] if len(sys.argv) > 5 else "",
            loo_dir=sys.argv[6] if len(sys.argv) > 6 else "",
            extra_source=[],
            max_patches=384,
        )
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    ap.add_argument("--test-feat", default="")
    ap.add_argument("--test-forms", default="")
    ap.add_argument("--loo-dir", default="")
    ap.add_argument("--extra-source", nargs="*", default=[], help="manifest.json::feat_dir")
    ap.add_argument("--max-patches", type=int, default=384)
    return ap.parse_args()


def main():
    args = parse_args()
    X, Y, D, _ = load_set(args.feat, args.forms, args.max_patches)
    civil_docs = sorted(set(D))
    Xs, Ys, Ds = [X], [Y], [D]
    for spec in args.extra_source:
        mpath, fdir = spec.split("::", 1)
        got = load_manifest_set(mpath, fdir, args.max_patches)
        if got is not None:
            ex, ey, ed, _ = got
            Xs.append(ex)
            Ys.append(ey)
            Ds.append(ed)
            print(f"추가 학습원 {mpath}: 패치 {ex.shape[0]}")

    X_all = np.concatenate(Xs)
    Y_all = np.concatenate(Ys)
    D_all = np.concatenate(Ds)
    print(f"총 패치 {X_all.shape[0]} · 양성 비율 " + " ".join(f"{n} {Y_all[:, k].mean():.2f}" for k, n in enumerate(CLASSES)))

    best, best_lam = -1.0, None
    for lam in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
        a, _ = cv(X_all, Y_all, D_all, lam)
        print(f"λ={lam:<6} 교차검증 AUC " + " ".join(f"{n} {v:.3f}" for n, v in zip(CLASSES, a)))
        m = float(np.nanmean(a))
        if m > best:
            best, best_lam = m, lam

    model = Ridge(X_all, Y_all, best_lam)
    for out_path in args.out:
        save(model, out_path)
        print(f"선택 λ={best_lam} → {out_path}")

    if args.test_feat and args.test_forms:
        Xt, Yt, _, _ = load_set(args.test_feat, args.test_forms, args.max_patches)
        s = model.score(Xt)
        print("시험 세트 AUC " + " ".join(f"{n} {auc(s[Yt[:, k], k], s[~Yt[:, k], k]):.3f}" for k, n in enumerate(CLASSES)))

    if args.loo_dir:
        os.makedirs(args.loo_dir, exist_ok=True)
        for doc in civil_docs:
            keep = D_all != doc
            save(Ridge(X_all[keep], Y_all[keep], best_lam), os.path.join(args.loo_dir, f"crop_probe.{doc}.bin"))


if __name__ == "__main__":
    main()
