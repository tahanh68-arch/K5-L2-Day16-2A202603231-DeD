"""Bước 2b — Tập TEST held-out: 60 cặp (cùng drive, cách 1–30 khung) lấy NGẪU NHIÊN ĐƠN GIẢN (seed 2026),
không trùng với 60 cặp dev (review_sample.csv). Gán nhãn mù TRƯỚC khi chạy đánh giá; ngưỡng đã được
khóa từ tập dev (slide 51: chốt quy tắc trước khi đo).

Vì lấy ngẫu nhiên đơn giản (không phân tầng), tỷ lệ 'dup' trên tập này là ước lượng không chệch
tỷ lệ cặp trùng của toàn kho — dùng để đối chiếu với ước lượng phân tầng từ tập dev.

Đầu ra: outputs/review_test/test_sample.csv, outputs/review_test/sheet_XX.jpg
"""
import csv, os, random
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
REV = os.path.join(OUT, "review_test")
SEED, N = 2026, 60


def main():
    os.makedirs(REV, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    pairs = list(csv.DictReader(open(os.path.join(OUT, "pairs.csv"))))   # mọi cặp trong cửa sổ 1..30 khung
    dev = {r["pair_id"] for r in csv.DictReader(open(os.path.join(OUT, "review", "review_sample.csv")))}
    pool = [p for p in pairs if p["pair_id"] not in dev]
    random.seed(SEED)
    sample = random.sample(pool, N)
    for k, p in enumerate(sample):
        p["review_id"] = f"T{k:02d}"
    with open(os.path.join(REV, "test_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["review_id"] + [k for k in sample[0] if k != "review_id"])
        w.writeheader(); w.writerows(sample)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    W, H = 640, 340
    for s in range(0, N, 6):
        chunk = sample[s:s + 6]
        sheet = Image.new("RGB", (W * 2 + 10, H * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for j, p in enumerate(chunk):
            for c, key in enumerate(("a", "b")):
                sheet.paste(Image.open(rows[int(p[key])]["path"]).convert("RGB").resize((W, H)), (c * (W + 10), j * H))
            d.rectangle([0, j * H, 120, j * H + 34], fill="black")
            d.text((8, j * H + 4), p["review_id"], fill="yellow", font=font)
        sheet.save(os.path.join(REV, f"sheet_{s // 6:02d}.jpg"), quality=85)
    print("test pairs:", N, "pool:", len(pool))


if __name__ == "__main__":
    main()
