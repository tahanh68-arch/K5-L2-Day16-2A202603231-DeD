"""Bước 5 — Gán nhãn và rà soát 120 cặp ảnh trên CVAT (tag cấp ảnh), rồi kéo kết quả về CSV.

Mỗi cặp = 1 ảnh ghép: khung A (trên) | khung B (dưới), góc trái ghi mã cặp (R.. = dev, T.. = test).
Không in điểm pHash/cosine lên ảnh -> người gán nhãn không bị ảnh hưởng bởi thuật toán (gán nhãn mù).
Thực hiện gán nhãn dưới dạng tag `dup`/`diff` (+ thuộc tính `borderline`) trên giao diện CVAT.
Lệnh `pull` đồng bộ nhãn từ CVAT về manual_labels*.csv (lưu bản sao lưu ở *_round1.csv).

  python src/05_cvat_review.py build                                   # tạo ảnh ghép
  python src/05_cvat_review.py push --host http://localhost:8080 --user <tên>
  python src/05_cvat_review.py pull --host http://localhost:8080 --user <tên>

Mật khẩu CVAT đọc từ biến môi trường CVAT_PASSWORD hoặc hỏi khi chạy; không lưu xuống đĩa.
Cần cvat-sdk (pip install cvat-sdk).
"""
import argparse, csv, getpass, os, shutil

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
IMG = os.path.join(OUT, "cvat_review", "images")
TASK = "D16-2A202603236-PairReview"
SETS = [("review", "review_sample.csv", "manual_labels.csv"),
        ("review_test", "test_sample.csv", "manual_labels_test.csv")]


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
    items = []
    for d, samp, lab in SETS:
        s = {r["review_id"]: r for r in csv.DictReader(open(os.path.join(OUT, d, samp)))}
        for r in csv.DictReader(open(os.path.join(OUT, d, lab), encoding="utf-8")):
            p = s[r["review_id"]]
            items.append(dict(rid=r["review_id"], set=d, label=r["label"], borderline=r["borderline"], note=r["note"],
                              a=rows[int(p["a"])]["path"], b=rows[int(p["b"])]["path"]))
    return items


def build(items):
    os.makedirs(IMG, exist_ok=True)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    paths = []
    for it in items:
        A, B = Image.open(it["a"]).convert("RGB"), Image.open(it["b"]).convert("RGB")
        W = max(A.width, B.width)
        im = Image.new("RGB", (W, A.height + B.height + 8), "white")
        im.paste(A, (0, 0)); im.paste(B, (0, A.height + 8))
        d = ImageDraw.Draw(im)
        for y, t in [(0, f"{it['rid']}  A"), (A.height + 8, f"{it['rid']}  B")]:
            d.rectangle([0, y, 150, y + 38], fill="black"); d.text((8, y + 4), t, fill="yellow", font=font)
        p = os.path.join(IMG, f"{it['rid']}.jpg")
        im.save(p, quality=92); paths.append(p)
    print("ảnh ghép:", len(paths), "->", IMG)
    return paths


def connect(host, user):
    from cvat_sdk import make_client
    pw = os.environ.get("CVAT_PASSWORD") or getpass.getpass(f"Mật khẩu CVAT cho {user}: ")
    return make_client(host, credentials=(user, pw))


def push(args, items):
    from cvat_sdk.api_client import models
    from cvat_sdk.core.proxies.tasks import ResourceType
    paths = build(items)
    with connect(args.host, args.user) as c:
        if [t for t in c.tasks.list() if t.name == TASK]:
            raise SystemExit(f"Task {TASK} đã tồn tại — xóa trên CVAT trước khi push lại.")
        attr = [dict(name="borderline", mutable=False, input_type="checkbox", values=["false"], default_value="false")]
        spec = models.TaskWriteRequest(name=TASK, labels=[
            models.PatchedLabelRequest(name="dup", type="tag", color="#e8590c", attributes=attr),
            models.PatchedLabelRequest(name="diff", type="tag", color="#1c7ed6", attributes=attr)])
        task = c.tasks.create_from_data(spec=spec, resource_type=ResourceType.LOCAL, resources=paths,
                                        data_params=dict(image_quality=90, sorting_method="predefined"))
        lab = {l.name: l for l in task.get_labels()}
        frames = [os.path.splitext(os.path.basename(f.name))[0] for f in task.get_frames_info()]
        by = {it["rid"]: it for it in items}
        tags = []
        for i, rid in enumerate(frames):
            L = lab[by[rid]["label"]]; spec_id = L.attributes[0].id
            tags.append(models.LabeledImageRequest(frame=i, label_id=L.id, attributes=[
                models.AttributeValRequest(spec_id=spec_id, value="true" if by[rid]["borderline"] == "1" else "false")]))
        task.set_annotations(models.LabeledDataRequest(tags=tags))
        print(f"Đã tạo task {TASK} (id {task.id}) với {len(frames)} ảnh, nạp sẵn {len(tags)} tag.")
        print(f"Mở: {args.host.rstrip('/')}/tasks/{task.id}")


def pull(args, items):
    with connect(args.host, args.user) as c:
        t = [t for t in c.tasks.list() if t.name == TASK]
        if not t:
            raise SystemExit(f"Không thấy task {TASK}.")
        task = c.tasks.retrieve(t[0].id)
        lab = {l.id: l for l in task.get_labels()}
        frames = [os.path.splitext(os.path.basename(f.name))[0] for f in task.get_frames_info()]
        ann = task.get_annotations()
    got = {}
    for tg in ann.tags:
        L = lab[tg.label_id]
        bl = any(a.value == "true" for a in tg.attributes)
        got.setdefault(frames[tg.frame], []).append((L.name, bl))
    missing = [it["rid"] for it in items if it["rid"] not in got]
    multi = [r for r, v in got.items() if len({x[0] for x in v}) > 1]
    if missing or multi:
        raise SystemExit(f"Thiếu tag: {missing}  |  Nhiều tag mâu thuẫn: {multi} — sửa trên CVAT rồi pull lại.")
    changed = []
    for d, _, labf in SETS:
        p = os.path.join(OUT, d, labf)
        bak = p.replace(".csv", "_round1.csv")
        if not os.path.exists(bak):
            shutil.copy(p, bak)
        old = list(csv.DictReader(open(bak, encoding="utf-8")))
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["review_id", "label", "borderline", "note", "reviewed_by"])
            for r in old:
                name, bl = got[r["review_id"]][0]
                if name != r["label"]:
                    changed.append((r["review_id"], r["label"], name))
                w.writerow([r["review_id"], name, int(bl), r["note"], args.user])
    n = len(items)
    print(f"Đã ghi nhãn rà soát cho {n} cặp. Đổi nhãn: {len(changed)}/{n} -> đồng thuận {1 - len(changed)/n:.1%}")
    for x in changed: print("  ", x)
    print("Tiếp theo: python src/03_dedup_coverage.py && python src/04_holdout_eval_and_gap.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "push", "pull"])
    ap.add_argument("--host", default="http://localhost:8080")
    ap.add_argument("--user")
    a = ap.parse_args()
    items = load()
    if a.cmd == "build":
        build(items)
    elif not a.user:
        raise SystemExit("Cần --user")
    else:
        (push if a.cmd == "push" else pull)(a, items)


if __name__ == "__main__":
    main()
