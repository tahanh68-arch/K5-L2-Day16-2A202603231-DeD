"""Bước 1b — Embedding ResNet18 (ImageNet, torchvision) [R27] để so sánh với embedding YOLO.

Lấy vector 512 chiều sau global-average-pool (bỏ lớp fc), chuẩn hóa L2.
Đầu ra: outputs/embeddings_resnet18.npy (cùng thứ tự với outputs/manifest.csv)
"""
import csv, os
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    w = ResNet18_Weights.IMAGENET1K_V1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = resnet18(weights=w); m.fc = torch.nn.Identity(); m.eval().to(dev)
    tf = w.transforms()
    embs = []
    with torch.no_grad():
        for s in range(0, len(rows), 32):
            x = torch.stack([tf(Image.open(r["path"]).convert("RGB")) for r in rows[s:s + 32]]).to(dev)
            embs.append(m(x).cpu().numpy())
            print(f"  {min(s + 32, len(rows))}/{len(rows)}", end="\r")
    E = np.concatenate(embs).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    np.save(os.path.join(OUT, "embeddings_resnet18.npy"), E)
    print("\nsaved", E.shape)


if __name__ == "__main__":
    main()
