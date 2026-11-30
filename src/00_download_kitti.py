"""Bước 0 — Tải KITTI raw (synced+rectified) cho 8 drive, chỉ giữ camera màu trái (image_02) + oxts (GPS/IMU: tốc độ xe — bằng chứng độc lập xe đứng yên).

Điều kiện: người dùng đã có tài khoản KITTI (cvlibs.net) và chấp nhận điều khoản
("The datasets may only be used for non-commercial purposes"). Nguồn [R13].
Mỗi zip ~0.1–0.8 GB (gồm cả LiDAR); sau khi trích image_02 thì zip bị xóa để tiết kiệm đĩa.

Chạy: python src/00_download_kitti.py --out "D:/LAB AI20K/data_kitti_raw"
"""
import argparse, os, shutil, urllib.request, zipfile

DRIVES = [
    "2011_09_26_drive_0001", "2011_09_26_drive_0002", "2011_09_26_drive_0017", "2011_09_26_drive_0048",
    "2011_09_26_drive_0060", "2011_09_26_drive_0020", "2011_09_26_drive_0052", "2011_09_28_drive_0016",
]
URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{d}/{d}_sync.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/LAB AI20K/data_kitti_raw")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for d in DRIVES:
        dst = os.path.join(args.out, d)
        if os.path.isdir(os.path.join(dst, "image_02", "data")):
            print("skip", d); continue
        zp = os.path.join(args.out, d + ".zip")
        print("download", d, flush=True)
        with urllib.request.urlopen(URL.format(d=d)) as r, open(zp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                # chỉ lấy .../<drive>_sync/image_02/{data/*.png,timestamps.txt}; chặn đường dẫn lạ
                sub = next((k for k in ("image_02", "oxts") if f"/{k}/" in m), None)
                if sub is None or m.endswith("/") or ".." in m:
                    continue
                rel = m.split(f"/{sub}/", 1)[1]
                target = os.path.join(dst, sub, *rel.split("/"))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(m) as s, open(target, "wb") as t:
                    shutil.copyfileobj(s, t)
        os.remove(zp)
        n = len(os.listdir(os.path.join(dst, "image_02", "data")))
        print("  ok", d, n, "frames", flush=True)


if __name__ == "__main__":
    main()
