"""Bước 1 — Lập chỉ mục kho ảnh và trích đặc trưng.

Đầu ra:
  outputs/manifest.csv   : 1 dòng / ảnh (drive, frame, ts, metadata, md5, phash, dhash, độ sáng, đếm vật thể, mức che khuất)
  outputs/embeddings.npy : embedding YOLO (chuẩn hóa L2), cùng thứ tự với manifest

Chạy: python src/01_index_features.py --data "D:/LAB AI20K/data_kitti_raw"
"""
import argparse, csv, glob, hashlib, json, os

import imagehash
import numpy as np
from PIL import Image, ImageStat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
PERSON = {"person"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def enumerate_kitti(root):
    """KITTI raw: <drive>/image_02/data/*.png, image_02/timestamps.txt, oxts/data/*.txt.
    Metadata thời tiết/thời điểm/loại đường lấy từ configs/kitti_drive_meta.csv (gán bằng mắt theo
    từng drive, ghi rõ trong README) — KITTI raw không có trường weather."""
    from datetime import datetime
    meta = {r["drive"]: r for r in csv.DictReader(open(os.path.join(ROOT, "configs", "kitti_drive_meta.csv"), encoding="utf-8"))}
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*_drive_*"))):
        drive = os.path.basename(d)
        m = meta.get(drive, {})
        ts = [l.strip() for l in open(os.path.join(d, "image_02", "timestamps.txt")) if l.strip()]
        imgs = sorted(glob.glob(os.path.join(d, "image_02", "data", "*.png")))
        for i, f in enumerate(imgs):
            t = datetime.strptime(ts[i][:26], "%Y-%m-%d %H:%M:%S.%f")
            ox = os.path.join(d, "oxts", "data", os.path.basename(f).replace(".png", ".txt"))
            speed = ""
            if os.path.exists(ox):
                v = [float(x) for x in open(ox).read().split()]
                speed = round(float(np.hypot(v[8], v[9])), 3)   # vf, vl (m/s) theo devkit OXTS
            rows.append(dict(path=f.replace("\\", "/"), seq=drive, cam="image_02", group=m.get("road_type", "?"),
                             frame_idx=i, ts_ms=int(t.timestamp() * 1000), weather=m.get("weather", "?"),
                             period=m.get("period", "?"), road_type=m.get("road_type", "?"), speed_mps=speed))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti"], default="kitti")   # giữ cờ để tương thích run_all/notebook
    ap.add_argument("--data", default="D:/LAB AI20K/data_kitti_raw")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "yolo26m.pt"))
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    rows = enumerate_kitti(args.data)
    print("images:", len(rows))

    for r in rows:
        im = Image.open(r["path"]).convert("RGB")
        r["md5"] = md5(r["path"])
        r["phash"] = str(imagehash.phash(im, hash_size=8))
        r["dhash"] = str(imagehash.dhash(im, hash_size=8))
        r["brightness"] = round(ImageStat.Stat(im.convert("L")).mean[0], 1)
        r["width"], r["height"] = im.size

    from ultralytics import YOLO
    model = YOLO(args.model)
    paths = [r["path"] for r in rows]
    B = 4
    embs = []
    for s in range(0, len(paths), B):
        batch = paths[s:s + B]
        res = model.predict(batch, conf=args.conf, verbose=False, imgsz=960)
        for r, p in zip(rows[s:s + B], res):
            names = [p.names[int(c)] for c in p.boxes.cls.tolist()]
            xyxy = p.boxes.xyxy.cpu().numpy() if len(names) else np.zeros((0, 4))
            area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) / (r["width"] * r["height"])
            r["n_vehicle"] = sum(n in VEH for n in names)
            r["n_person"] = sum(n in PERSON for n in names)
            r["max_box_frac"] = round(float(area.max()) if len(area) else 0.0, 4)
        e = model.embed(batch, verbose=False, imgsz=640)
        embs.extend([t.cpu().numpy().ravel() for t in e])
        print(f"  {min(s + B, len(paths))}/{len(paths)}", end="\r")
    E = np.stack(embs).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    np.save(os.path.join(OUT, "embeddings.npy"), E)

    with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\nsaved manifest + embeddings", E.shape)


if __name__ == "__main__":
    main()
