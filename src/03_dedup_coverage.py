"""Bước 3 — Đánh giá phương pháp phát hiện ảnh gần trùng trên nhãn tay, gộp ảnh, so sánh ma trận độ phủ.

Đầu vào : outputs/manifest.csv, outputs/embeddings.npy, outputs/pairs.csv,
          outputs/review/review_sample.csv + manual_labels.csv (nhãn tay, gán mù)
Đầu ra  : outputs/method_eval.csv, outputs/dedup_assignments.csv, outputs/coverage_*.csv,
          outputs/summary.json, outputs/figures/*.png
"""
import csv, json, os
import imagehash
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
except OSError:
    FONT = ImageFont.load_default()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")

# Ô bắt buộc (tự định nghĩa trước khi xem kết quả)
WEATHER = ["sunny", "cloudy", "rain", "fog"]
WEATHER_MAP = {"overcast": "cloudy", "clear": "sunny"}
PERIOD = ["day", "dusk_dawn", "night"]          # noon/afternoon/morning -> day
PERIOD_MAP = {"noon": "day", "afternoon": "day", "morning": "day", "dusk": "dusk_dawn",
              "dawn": "dusk_dawn", "night": "night"}
OCC = ["thấp (<5%)", "vừa (5–25%)", "cao (≥25%)"]  # diện tích box lớn nhất / ảnh — proxy che khuất gần
DENS = ["thưa (0–3)", "vừa (4–9)", "đông (≥10)"]   # số xe + người phát hiện được
MIN_PER_CELL = 30   # ngưỡng tối thiểu ảnh/ô sau gộp (giả định ngân sách dự án)


def occ_level(f):
    return OCC[0] if f < 0.05 else OCC[1] if f < 0.25 else OCC[2]


def dens_level(n):
    return DENS[0] if n <= 3 else DENS[1] if n <= 9 else DENS[2]


def ham(a, b):
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


# ---------------------------------------------------------------- 1. đánh giá trên nhãn tay
def evaluate(sample, labels, all_gap1):
    y = np.array([labels[s["review_id"]]["label"] == "dup" for s in sample])
    methods = {
        "md5 (hash tệp)": (np.array([0 for s in sample]), "exact"),
        "pHash Hamming": (np.array([int(s["phash_d"]) for s in sample]), "le"),
        "dHash Hamming": (np.array([int(s["dhash_d"]) for s in sample]), "le"),
        "Embedding YOLO cos": (np.array([float(s["emb_cos"]) for s in sample]), "ge"),
        "Embedding ResNet18 cos": (np.array([float(s["r18_cos"]) for s in sample]), "ge"),
    }
    rows = []
    for name, (score, kind) in methods.items():
        if kind == "exact":   # md5 khác nhau ở mọi cặp -> không cặp nào bị coi là trùng
            pred = np.zeros_like(y)
            rows.append(_pr(name, "md5 bằng nhau", pred, y)); continue
        ths = sorted(set(score.tolist()))
        for t in ths:
            pred = score <= t if kind == "le" else score >= t
            rows.append(_pr(name, t, pred, y))
    return rows, y


def _pr(name, t, pred, y):
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(method=name, threshold=t, tp=tp, fp=fp, fn=fn, precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3))


# ---------------------------------------------------------------- 2. gộp theo luồng camera
def dedup_stream(idx, rows, th):
    """Gộp tuần tự: khung mới vào cụm hiện tại nếu pHash tới ẢNH ĐẠI DIỆN (khung đầu cụm) <= th.
    So với đại diện (không so với khung liền trước) để tránh trôi dần (chaining) khi xe bò chậm."""
    clusters, rep = [], None
    for i in idx:
        if rep is not None and ham(rows[i]["phash"], rows[rep]["phash"]) <= th:
            clusters[-1].append(i)
        else:
            rep = i; clusters.append([i])
    return clusters


def matrix(rows, keep, key_r, key_c, R, C):
    M = np.zeros((len(R), len(C)), int)
    for i in keep:
        M[R.index(key_r(rows[i])), C.index(key_c(rows[i]))] += 1
    return M


def heat(ax, M, R, C, title, vmax=None, thr=None):
    ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax or max(M.max(), 1))
    ax.set_xticks(range(len(C)), C, fontsize=8); ax.set_yticks(range(len(R)), R, fontsize=8)
    for a in range(len(R)):
        for b in range(len(C)):
            v = M[a, b]
            col = "white" if v > 0.55 * (vmax or max(M.max(), 1)) else "black"
            txt = str(v) + (" ✗" if thr is not None and v < thr else "")
            ax.text(b, a, txt, ha="center", va="center", fontsize=8, color="crimson" if (thr is not None and v < thr) else col)
    ax.set_title(title, fontsize=9)


def pair_strip(rows, pairs, path, captions):
    W, H = 480, 255
    im = Image.new("RGB", (W * 2 + 8, (H + 30) * len(pairs)), "white")
    d = ImageDraw.Draw(im)
    for k, ((a, b), cap) in enumerate(zip(pairs, captions)):
        y0 = k * (H + 30)
        d.text((6, y0 + 6), cap, fill="black", font=FONT)
        for c, i in enumerate((a, b)):
            im.paste(Image.open(rows[i]["path"]).convert("RGB").resize((W, H)), (c * (W + 8), y0 + 30))
    im.save(path, quality=85)


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    pairs = list(csv.DictReader(open(os.path.join(OUT, "pairs.csv"))))
    sample = list(csv.DictReader(open(os.path.join(OUT, "review", "review_sample.csv"))))
    labels = {r["review_id"]: r for r in csv.DictReader(open(os.path.join(OUT, "review", "manual_labels.csv"), encoding="utf-8"))}
    g1 = [p for p in pairs if p["gap"] == "1"]
    R18 = np.load(os.path.join(OUT, "embeddings_resnet18.npy"))
    for smp in sample:
        smp["r18_cos"] = round(float(R18[int(smp["a"])] @ R18[int(smp["b"])]), 4)

    # --- 1. đánh giá phương pháp
    ev, y = evaluate(sample, labels, g1)
    with open(os.path.join(OUT, "method_eval.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ev[0].keys())); w.writeheader(); w.writerows(ev)
    best = {}
    for r in ev:   # điểm làm việc: F1 cao nhất với precision >= 0.8 (ưu tiên không gộp nhầm)
        if r["precision"] >= 0.8 and (r["method"] not in best or r["f1"] > best[r["method"]]["f1"]):
            best[r["method"]] = r
    print("Điểm làm việc (precision>=0.8):")
    for k, v in best.items(): print("  ", k, v)

    # Ước lượng tỉ lệ cặp liên tiếp là trùng trên TOÀN kho (hiệu chỉnh trọng số theo tầng pHash)
    bins = [tuple(b) for b in json.load(open(os.path.join(OUT, "review", "strata.json")))["bins"]]
    est_dup = 0.0; strata = []
    for lo, hi in bins:
        n_all = sum(lo <= int(p["phash_d"]) <= hi for p in pairs)
        s_in = [s for s in sample if lo <= int(s["phash_d"]) <= hi]
        d_in = sum(labels[s["review_id"]]["label"] == "dup" for s in s_in)
        rate = d_in / len(s_in) if s_in else 0
        est_dup += n_all * rate
        strata.append(dict(bin=f"{lo}-{hi}", n_pairs=n_all, n_reviewed=len(s_in), n_dup=d_in, dup_rate=round(rate, 2)))
    print("Tầng:", strata, "-> ước lượng", round(est_dup), "/", len(pairs), "cặp (cửa sổ 1–30 khung) là trùng")

    # PR plot
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for name, col in [("pHash Hamming", "#2a6fdb"), ("dHash Hamming", "#e08a00"), ("Embedding YOLO cos", "#7a3fb0"), ("Embedding ResNet18 cos", "#1a9e5a")]:
        pts = [r for r in ev if r["method"] == name]
        ax.plot([r["recall"] for r in pts], [r["precision"] for r in pts], "-o", ms=3, label=name, color=col)
    ax.scatter([0], [1], marker="x", color="k", label="md5 (recall 0)")
    ax.set_xlabel("Recall (cặp trùng tìm được)"); ax.set_ylabel("Precision (cặp gộp đúng)")
    ax.set_title(f"Phát hiện cặp gần trùng — {len(sample)} cặp gán nhãn tay ({int(y.sum())} trùng)", fontsize=9)
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "pr_curve.png"), dpi=150)

    # --- 2. gộp
    TH = int(best["pHash Hamming"]["threshold"])
    streams = {}
    for i, r in enumerate(rows): streams.setdefault((r["seq"], r["cam"]), []).append(i)
    keep, assign = [], []
    for key, idx in streams.items():
        for cid, cl in enumerate(dedup_stream(idx, rows, TH)):
            keep.append(cl[0])
            for i in cl:
                assign.append(dict(path=rows[i]["path"], seq=key[0], cam=key[1], cluster=f"{key[0]}_{key[1]}_{cid:03d}",
                                   is_rep=int(i == cl[0]), cluster_size=len(cl)))
    with open(os.path.join(OUT, "dedup_assignments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(assign[0].keys())); w.writeheader(); w.writerows(assign)
    keep_set = set(keep)

    # Điểm làm việc "tích cực": embedding ResNet18 cos tới ảnh đại diện >= ngưỡng (recall cao hơn, có gộp nhầm)
    E = R18   # ResNet18 [R27]: F1 cao nhất trên nhãn tay (xem method_eval.csv)
    TE = float(best["Embedding ResNet18 cos"]["threshold"])
    keep_emb = []
    for key, idx in streams.items():
        rep = None
        for i in idx:
            if rep is None or float(E[i] @ E[rep]) < TE:
                rep = i; keep_emb.append(i)
    # Cận dưới theo ước lượng phân tầng: mỗi cặp liên tiếp trùng ~ bớt 1 ảnh
    n_est_floor = len(rows) - round(sum(
        sum(lo <= int(p["phash_d"]) <= hi for p in g1) * st["dup_rate"]
        for (lo, hi), st in zip(bins, strata)))

    # "Khoảnh khắc": 1 timestamp-index × 7 camera = cùng một cảnh nhìn từ nhiều phía -> không độc lập.
    moments_all = {(r["seq"], r["frame_idx"]) for r in rows}
    moments_kept = {(rows[i]["seq"], rows[i]["frame_idx"]) for i in keep}
    # Ước lượng "cảnh độc lập" thô: các khoảnh khắc còn lại cách nhau >= 5 s trong cùng chuyến
    indep = 0   # theo thời gian thực (ts_ms), không theo chỉ số khung — không phụ thuộc tần số khung
    ts_of = {(r["seq"], r["frame_idx"]): int(r["ts_ms"]) for r in rows}
    for seq in sorted({r["seq"] for r in rows}):
        fr = sorted(ts_of[(s, f)] for s, f in moments_kept if s == seq)
        last = -10**15
        for x in fr:
            if x - last >= 5000: indep += 1; last = x
    all_idx = list(range(len(rows)))

    # --- 3. ma trận độ phủ trước / sau
    per = lambda r: PERIOD_MAP.get(r["period"], r["period"])
    wx = lambda r: WEATHER_MAP.get(r["weather"], r["weather"])
    M1b = matrix(rows, all_idx, wx, per, WEATHER, PERIOD)
    M1a = matrix(rows, keep, wx, per, WEATHER, PERIOD)
    VG = ["city", "residential", "road", "campus"]; vg = lambda r: r["road_type"]; GL = "Loại đường"
    oc = lambda r: occ_level(float(r["max_box_frac"]))
    dn = lambda r: dens_level(int(r["n_vehicle"]) + int(r["n_person"]))
    M2b = matrix(rows, all_idx, vg, oc, VG, OCC); M2a = matrix(rows, keep, vg, oc, VG, OCC)
    M3b = matrix(rows, all_idx, vg, dn, VG, DENS); M3a = matrix(rows, keep, vg, dn, VG, DENS)
    vru = lambda r: "có người" if int(r["n_person"]) > 0 else "không người"
    M4b = matrix(rows, all_idx, vg, vru, VG, ["có người", "không người"])
    M4a = matrix(rows, keep, vg, vru, VG, ["có người", "không người"])

    for name, R, C, Mb, Ma in [("weather_period", WEATHER, PERIOD, M1b, M1a), ("view_occlusion", VG, OCC, M2b, M2a),
                               ("view_density", VG, DENS, M3b, M3a), ("view_person", VG, ["có người", "không người"], M4b, M4a)]:
        with open(os.path.join(OUT, f"coverage_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["row", "col", "before", "after", "after_minus_target"])
            for a in range(len(R)):
                for b in range(len(C)):
                    w.writerow([R[a], C[b], Mb[a, b], Ma[a, b], Ma[a, b] - MIN_PER_CELL])

    fig, axs = plt.subplots(3, 2, figsize=(10, 10.5))
    vmax = int(M1b.max())
    heat(axs[0, 0], M1b, WEATHER, PERIOD, f"Thời tiết × thời điểm — TRƯỚC gộp ({len(rows)} ảnh)", vmax)
    heat(axs[0, 1], M1a, WEATHER, PERIOD, f"Thời tiết × thời điểm — SAU gộp ({len(keep)} ảnh), ✗ < {MIN_PER_CELL}", vmax, MIN_PER_CELL)
    v2 = int(M2b.max())
    heat(axs[1, 0], M2b, VG, OCC, f"{GL} × che khuất gần — TRƯỚC", v2)
    heat(axs[1, 1], M2a, VG, OCC, f"{GL} × che khuất gần — SAU, ✗ < {MIN_PER_CELL}", v2, MIN_PER_CELL)
    v3 = int(M3b.max())
    heat(axs[2, 0], M3b, VG, DENS, f"{GL} × mật độ đối tượng — TRƯỚC", v3)
    heat(axs[2, 1], M3a, VG, DENS, f"{GL} × mật độ đối tượng — SAU, ✗ < {MIN_PER_CELL}", v3, MIN_PER_CELL)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "coverage_before_after.png"), dpi=150)

    # --- 4. ví dụ minh họa
    S = {s["review_id"]: s for s in sample}
    def ab(rid): return (int(S[rid]["a"]), int(S[rid]["b"]))
    def cap(rid, tag): return f"{rid} [{tag}] pHash={S[rid]['phash_d']} dHash={S[rid]['dhash_d']} cos={S[rid]['emb_cos']} — {labels[rid]['note'] or labels[rid]['label']}"
    true_dup = [r for r in S if labels[r]["label"] == "dup" and int(S[r]["phash_d"]) <= TH][:3]
    false_merge = [r for r in S if labels[r]["label"] == "diff" and int(S[r]["phash_d"]) <= TH + 4]
    false_merge = sorted(false_merge, key=lambda r: int(S[r]["phash_d"]))[:3]
    missed = sorted([r for r in S if labels[r]["label"] == "dup" and int(S[r]["phash_d"]) > TH], key=lambda r: -int(S[r]["phash_d"]))[:3]
    pair_strip(rows, [ab(r) for r in true_dup], os.path.join(FIG, "ex_true_duplicates.jpg"), [cap(r, "TRÙNG ĐÚNG") for r in true_dup])
    pair_strip(rows, [ab(r) for r in false_merge], os.path.join(FIG, "ex_false_merge.jpg"), [cap(r, "KHÁC — dễ gộp nhầm") for r in false_merge])
    pair_strip(rows, [ab(r) for r in missed], os.path.join(FIG, "ex_missed_duplicates.jpg"), [cap(r, "TRÙNG BỊ BỎ SÓT") for r in missed])
    # Cụm lớn nhất (xe dừng đèn đỏ)
    big = max(assign, key=lambda a: a["cluster_size"])["cluster"]
    pidx = {r["path"]: k for k, r in enumerate(rows)}
    members = [pidx[a["path"]] for a in assign if a["cluster"] == big]
    W, H = 320, 170; n = min(len(members), 10)
    sel = [members[int(round(t))] for t in np.linspace(0, len(members) - 1, n)]
    im = Image.new("RGB", (W * 5, H * ((n + 4) // 5)), "white")
    for k, i in enumerate(sel): im.paste(Image.open(rows[i]["path"]).convert("RGB").resize((W, H)), ((k % 5) * W, (k // 5) * H))
    im.save(os.path.join(FIG, "ex_largest_cluster.jpg"), quality=85)

    # Thống kê kích thước cụm theo camera
    by_cam = {}
    for (seq, cam), idx in streams.items():
        k = sum(1 for i in idx if i in keep_set)
        by_cam.setdefault(cam, [0, 0]); by_cam[cam][0] += len(idx); by_cam[cam][1] += k

    summary = dict(
        n_images=len(rows), n_unique_md5=len({r["md5"] for r in rows}),
        n_sequences=len({r["seq"] for r in rows}), n_cameras=len({r["cam"] for r in rows}),
        n_moments=len(moments_all), phash_threshold=TH,
        n_after_dedup=len(keep), emb_threshold=TE, n_after_dedup_aggressive=len(keep_emb),
        n_after_dedup_stratified_estimate=n_est_floor,
        aggressive_view_occlusion=matrix(rows, keep_emb, vg, oc, VG, OCC).tolist(),
        aggressive_view_density=matrix(rows, keep_emb, vg, dn, VG, DENS).tolist(),
n_moments_after=len(moments_kept), n_indep_scene_estimate_5s=indep,
        n_clusters_multi=sum(1 for a in assign if a["is_rep"] and a["cluster_size"] > 1),
        largest_cluster=dict(id=big, size=len(members)),
        reviewed_pairs=len(sample), reviewed_dup=int(y.sum()),
        borderline=sum(labels[s["review_id"]]["borderline"] == "1" for s in sample),
        est_dup_consecutive_pairs=round(est_dup), n_consecutive_pairs=len(pairs), strata=strata,
        operating_points={k: v for k, v in best.items()},
        per_camera_before_after={c: v for c, v in sorted(by_cam.items())},
        metadata_conditions=sorted({(r["weather"], r["period"]) for r in rows}),
        brightness_range=[min(float(r["brightness"]) for r in rows), max(float(r["brightness"]) for r in rows)],
        min_per_cell=MIN_PER_CELL,
        examples=dict(true_dup=true_dup, false_merge=false_merge, missed=missed),
    )
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("strata", "view_map")}, ensure_ascii=False, indent=1, default=str))
    for nm, R, C, Mb, Ma in [("W×P", WEATHER, PERIOD, M1b, M1a), ("View×Occ", VG, OCC, M2b, M2a), ("View×Dens", VG, DENS, M3b, M3a), ("View×Person", VG, ["có người", "không người"], M4b, M4a)]:
        print(nm, C); [print("  ", R[a], Mb[a].tolist(), "->", Ma[a].tolist()) for a in range(len(R))]


if __name__ == "__main__":
    main()
