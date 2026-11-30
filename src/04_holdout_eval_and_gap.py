"""Bước 4 — (a) Đánh giá trên tập TEST held-out với ngưỡng ĐÃ KHÓA từ tập dev; (b) bảng quota/gap độ phủ.

(a) Ngưỡng đọc từ outputs/summary.json (do bước 3 chọn trên tập dev). Không chỉnh gì trên test.
    Báo P/R kèm khoảng tin cậy bootstrap 95% (2000 lần, seed 16) và chênh lệch TUYỆT ĐỐI so với MD5
    (MD5 có recall 0 → không tính "gấp bao nhiêu lần", slide 52).
(b) Theo slide 57: đếm số scene_id khác nhau mỗi ô, giữ cả ô 0, so với quota -> gap.
    scene_id = phiên thu (sequence) — đơn vị độc lập duy nhất có bằng chứng; số ảnh sau gộp báo kèm
    nhưng KHÔNG gọi là số cảnh (slide 45).

Đầu ra: outputs/holdout_eval.csv, outputs/coverage_gap.csv, in tóm tắt.
"""
import csv, json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
WEATHER_MAP = {"overcast": "cloudy", "clear": "sunny"}
PERIOD_MAP = {"day": "day", "noon": "day", "afternoon": "day", "morning": "day", "dusk": "dusk_dawn", "dawn": "dusk_dawn", "night": "night"}


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)


def prf(pred, y):
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan")
    return tp, fp, fn, p, r


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    summ = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
    ops = summ["operating_points"]
    test = list(csv.DictReader(open(os.path.join(OUT, "review_test", "test_sample.csv"))))
    lab = {r["review_id"]: r for r in csv.DictReader(open(os.path.join(OUT, "review_test", "manual_labels_test.csv"), encoding="utf-8"))}
    R18 = np.load(os.path.join(OUT, "embeddings_resnet18.npy"))
    y = np.array([lab[t["review_id"]]["label"] == "dup" for t in test])
    a = np.array([int(t["a"]) for t in test]); b = np.array([int(t["b"]) for t in test])
    score = {
        "md5 (hash tệp)": (np.array([rows[i]["md5"] == rows[j]["md5"] for i, j in zip(a, b)]), None),
        "pHash Hamming": (np.array([int(t["phash_d"]) for t in test]) <= int(ops["pHash Hamming"]["threshold"]), ops["pHash Hamming"]["threshold"]),
        "dHash Hamming": (np.array([int(t["dhash_d"]) for t in test]) <= int(ops["dHash Hamming"]["threshold"]), ops["dHash Hamming"]["threshold"]),
        "Embedding YOLO cos": (np.array([float(t["emb_cos"]) for t in test]) >= float(ops["Embedding YOLO cos"]["threshold"]), ops["Embedding YOLO cos"]["threshold"]),
        "Embedding ResNet18 cos": (np.array([float(R18[i] @ R18[j]) for i, j in zip(a, b)]) >= float(ops["Embedding ResNet18 cos"]["threshold"]), ops["Embedding ResNet18 cos"]["threshold"]),
        "ResNet18 cos >= 0.99 (auto-merge)": (np.array([float(R18[i] @ R18[j]) for i, j in zip(a, b)]) >= 0.99, 0.99),
    }
    rng = np.random.default_rng(16)
    boots = rng.integers(0, len(y), size=(2000, len(y)))
    out = []
    for name, (pred, th) in score.items():
        tp, fp, fn, p, r = prf(pred, y)
        ps, rs = [], []
        for idx in boots:
            _, _, _, pb, rb = prf(pred[idx], y[idx])
            if not math.isnan(pb): ps.append(pb)
            if not math.isnan(rb): rs.append(rb)
        ci = lambda v: (round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)) if v else ("-", "-")
        out.append(dict(method=name, threshold_from_dev=th, n=len(y), n_dup=int(y.sum()), tp=tp, fp=fp, fn=fn,
                        precision=("-" if math.isnan(p) else round(p, 2)), precision_ci95=ci(ps),
                        recall=round(r, 2), recall_ci95=ci(rs), recall_minus_md5_pp=round(100 * r, 0)))
    with open(os.path.join(OUT, "holdout_eval.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    k = int(y.sum())
    print(f"TEST held-out: {len(y)} cặp ngẫu nhiên, {k} dup -> tỷ lệ trùng {k/len(y):.1%} (Wilson 95% {wilson(k, len(y))})")
    print(f"  so với ước lượng phân tầng từ dev: {summ['est_dup_consecutive_pairs']}/{summ['n_consecutive_pairs']} = "
          f"{summ['est_dup_consecutive_pairs']/summ['n_consecutive_pairs']:.1%}")
    for o in out: print("  ", o)

    # ---- (a2) Kiểm chứng phụ bằng tín hiệu độc lập: tốc độ xe từ OXTS (chỉ KITTI)
    if rows[0].get("speed_mps", "") != "":
        pairs = [p for p in csv.DictReader(open(os.path.join(OUT, "pairs.csv"))) if p["gap"] == "1"]
        sp = np.array([max(float(rows[int(p["a"])]["speed_mps"]), float(rows[int(p["b"])]["speed_mps"])) for p in pairs])
        ys = sp < 0.3        # cả hai khung xe gần như đứng yên (< 0.3 m/s ≈ 1 km/h)
        ph = np.array([int(p["phash_d"]) for p in pairs]); r18 = np.array([float(R18[int(p["a"])] @ R18[int(p["b"])]) for p in pairs])
        print(f"\nProxy tốc độ OXTS: {len(pairs)} cặp liên tiếp, {int(ys.sum())} cặp xe đứng yên (<0.3 m/s)")
        proxy = []
        for name, pred in [("pHash<=%s" % ops["pHash Hamming"]["threshold"], ph <= int(ops["pHash Hamming"]["threshold"])),
                           ("ResNet18>=%s" % ops["Embedding ResNet18 cos"]["threshold"], r18 >= float(ops["Embedding ResNet18 cos"]["threshold"])),
                           ("ResNet18>=0.99", r18 >= 0.99)]:
            tp, fp, fn, p_, r_ = prf(pred, ys)
            proxy.append(dict(method=name, n_pairs=len(pairs), n_stationary=int(ys.sum()), n_pred=int(pred.sum()), tp=tp, fp=fp, fn=fn,
                              share_pred_stationary=round(p_, 3) if not math.isnan(p_) else "-", recall_stationary=round(r_, 3) if not math.isnan(r_) else "-"))
            print("  ", proxy[-1])
        with open(os.path.join(OUT, "speed_proxy_eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(proxy[0].keys())); w.writeheader(); w.writerows(proxy)

    # ---- (b) quota / gap theo slide 57
    keep = {r["path"] for r in csv.DictReader(open(os.path.join(OUT, "dedup_assignments.csv"), encoding="utf-8")) if r["is_rep"] == "1"}
    quota = list(csv.DictReader(open(os.path.join(ROOT, "configs", "quota.csv"), encoding="utf-8")))
    cells = {}
    for r in rows:
        key = (WEATHER_MAP.get(r["weather"], r["weather"] or "unknown"), PERIOD_MAP.get(r["period"], "unknown"))
        c = cells.setdefault(key, {"scenes": set(), "img": 0, "img_dedup": 0})
        c["scenes"].add(r["seq"]); c["img"] += 1; c["img_dedup"] += r["path"] in keep
    res = []
    qkeys = set()
    for q in quota:
        key = (q["weather"], q["time"]); qkeys.add(key); c = cells.get(key, {"scenes": set(), "img": 0, "img_dedup": 0})
        n = len(c["scenes"]); t = int(q["target_scenes"])
        res.append(dict(weather=q["weather"], time=q["time"], target_scenes=t, n_scenes=n, gap_scenes=max(0, t - n),
                        n_images=c["img"], n_images_after_dedup=c["img_dedup"]))
    for key, c in cells.items():     # ô có dữ liệu nhưng không có trong quota -> ghi riêng
        if key not in qkeys:
            res.append(dict(weather=key[0], time=key[1], target_scenes="(không có quota)", n_scenes=len(c["scenes"]), gap_scenes="-",
                            n_images=c["img"], n_images_after_dedup=c["img_dedup"]))
    with open(os.path.join(OUT, "coverage_gap.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
    # Kiểm thử của slide 57: nhiều khung cùng scene_id trong một ô chỉ đếm là 1 cảnh
    n_sess = len({r["seq"] for r in rows})
    assert sum(r["n_scenes"] for r in res) == n_sess, "mỗi phiên thu phải thuộc đúng 1 ô và chỉ đếm 1 lần"
    print("\nQuota/gap (scene_id = phiên thu):")
    for r in res: print("  ", r)
    print("  tổng gap:", sum(r["gap_scenes"] for r in res if isinstance(r["gap_scenes"], int)), "phiên")


if __name__ == "__main__":
    main()
