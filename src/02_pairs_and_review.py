"""Bước 2 — Khoảng cách giữa các cặp khung liên tiếp + lấy mẫu cặp để kiểm tra bằng mắt.

Chỉ so sánh trong cùng (sequence, camera): ảnh khác camera cùng thời điểm là góc nhìn khác,
không phải ảnh trùng (nhưng cũng không phải cảnh độc lập — xem bước 3).

Đầu ra:
  outputs/pairs.csv                     : mọi cặp (i, i+1) và (i, i+2) trong cùng luồng camera
  outputs/review/review_sample.csv      : 60 cặp lấy mẫu phân tầng theo pHash (để gán nhãn tay)
  outputs/review/sheet_XX.jpg           : ảnh ghép cặp (trái | phải) có mã cặp, để xem bằng mắt
"""
import csv, json, os, random
import imagehash
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
REV = os.path.join(OUT, "review")
# KITTI 10 Hz: cặp trong cùng drive cách nhau 1..30 khung (0.1–3 s); tầng pHash hợp với phân phối 10 Hz
MAX_GAP = 30
BINS = [(0, 2), (3, 5), (6, 9), (10, 14), (15, 20), (21, 64)]


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    E = np.load(os.path.join(OUT, "embeddings.npy"))
    return rows, E


def ham(a, b):
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


def main():
    random.seed(16)
    os.makedirs(REV, exist_ok=True)
    rows, E = load()
    streams = {}
    for i, r in enumerate(rows):
        streams.setdefault((r["seq"], r["cam"]), []).append(i)

    pairs = []
    for (seq, cam), idx in streams.items():
        for gap in range(1, MAX_GAP + 1):
            for a, b in zip(idx, idx[gap:]):
                pairs.append(dict(pair_id=f"{seq[-2:]}_{cam}_{rows[a]['frame_idx']}_{rows[b]['frame_idx']}",
                                  a=a, b=b, seq=seq, cam=cam, gap=gap,
                                  phash_d=ham(rows[a]["phash"], rows[b]["phash"]),
                                  dhash_d=ham(rows[a]["dhash"], rows[b]["dhash"]),
                                  emb_cos=round(float(E[a] @ E[b]), 4)))
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys())); w.writeheader(); w.writerows(pairs)

    ph = np.array([p["phash_d"] for p in pairs if p["gap"] == 1])
    print("gap1 pairs:", len(ph), "pHash dist percentiles 5/25/50/75/95:", np.percentile(ph, [5, 25, 50, 75, 95]))

    # Lấy mẫu phân tầng theo pHash trên MỌI cặp trong cửa sổ 1..MAX_GAP khung (thuật toán gộp so với
    # ảnh đại diện có thể cách vài giây) — tầng chốt trước khi gán nhãn, lưu vào strata.json.
    bins = BINS
    per_bin = 10
    json.dump(dict(bins=bins, max_gap=MAX_GAP, per_bin=per_bin, seed=16), open(os.path.join(REV, "strata.json"), "w"))
    sample = []
    for lo, hi in bins:
        cand = [p for p in pairs if lo <= p["phash_d"] <= hi]
        sample += random.sample(cand, min(per_bin, len(cand)))
    random.shuffle(sample)  # xáo để người xem không biết điểm số khi gán nhãn
    for k, p in enumerate(sample):
        p["review_id"] = f"R{k:02d}"
    with open(os.path.join(REV, "review_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["review_id"] + [k for k in sample[0] if k != "review_id"])
        w.writeheader(); w.writerows(sample)

    # Ảnh ghép: mỗi sheet 6 cặp, mỗi cặp 1 hàng (trái | phải); không in điểm số (gán nhãn mù)
    W, H = 640, 340
    for s in range(0, len(sample), 6):
        chunk = sample[s:s + 6]
        sheet = Image.new("RGB", (W * 2 + 10, H * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for j, p in enumerate(chunk):
            for c, key in enumerate(("a", "b")):
                im = Image.open(rows[p[key]]["path"]).convert("RGB").resize((W, H))
                sheet.paste(im, (c * (W + 10), j * H))
            d.rectangle([0, j * H, 120, j * H + 34], fill="black")
            d.text((8, j * H + 8), p["review_id"], fill="yellow", font_size=24)
        sheet.save(os.path.join(REV, f"sheet_{s // 6:02d}.jpg"), quality=85)
    print("review pairs:", len(sample), "sheets:", (len(sample) + 5) // 6)


if __name__ == "__main__":
    main()
