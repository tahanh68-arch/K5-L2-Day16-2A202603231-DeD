# Day 16 — Đề D: Tìm lỗ hổng độ phủ bị che bởi ảnh gần trùng (KITTI raw)

**Nhóm:** NHOM-2A202603231-DeD · **Lớp:** AI20K cohort 5 (L2) · **Ngày:** 30/11/2026
**Dữ liệu:** KITTI raw [R13], 8 drive · **Chạy lại:** `./run_all.ps1` trên máy, hoặc [day16_colab.ipynb](day16_colab.ipynb) trên Google Colab

> **Kết luận ngắn**
> * Kho có 749 ảnh, MD5 xác nhận cả 749 đều duy nhất. Thực tế đây là **8 phiên thu**, và theo GPS/IMU thì xe **đứng yên trong 401/741 cặp khung liên tiếp (54%)**.
> * Trên **tập test held-out** (60 cặp ngẫu nhiên, ngưỡng khóa trước từ tập dev), khoảng **37% cặp là ảnh trùng** (CI 95%: 26–49%). MD5 có recall 0.
> * **YOLO26m đạt tiêu chí precision của H2 trên tập test:** precision 0.83 (5/6), nhưng recall chỉ 0.23 (5/22). pHash có precision 0.67, recall 0.18; ResNet18 có precision 0.55, recall 0.50. Kết quả YOLO26m ủng hộ H2 trên mẫu test này, nhưng CI 95% của precision còn rộng (0.50–1.00). Recall thấp và các ca gộp sai cho thấy phương pháp toàn ảnh còn hạn chế: ở 10 Hz, xe đứng yên nhưng người đi bộ và xe đạp vẫn di chuyển, tạo thông tin gán nhãn mới mà hash hoặc embedding toàn ảnh có thể bỏ qua.
> * Sau gộp (pHash = 0) còn **447 ảnh**. Lỗ hổng chính vẫn là điều kiện thu: **cả 8 phiên đều trời nắng, ban ngày**, nên 11/12 ô thời tiết × thời điểm có 0 phiên, tổng thiếu **16 phiên**. Ngoài ra, gộp trùng làm lộ thêm các ô *campus*, *road* và *residential* có dưới 30 ảnh.

---

## Mục lục đối chiếu yêu cầu nộp bài (slide 53) và rubric (slide 54)

| Yêu cầu | Ở đâu |
|---|---|
| Mã + cách chạy, phiên bản thư viện, tham số, seed | §8, [requirements.txt](requirements.txt), [run_all.ps1](run_all.ps1), [day16_colab.ipynb](day16_colab.ipynb) |
| Nguồn, giấy phép, ID mẫu, cách chia tập, lý do chọn, quyền của mô hình | §3 |
| Bảng so sánh, ma trận, ảnh minh họa, ca thất bại | §5 |
| Vấn đề, tài liệu, lựa chọn kỹ thuật, giới hạn, kế hoạch, đóng góp | §1, §2, §6, §7, §9 |
| Thử thách bổ sung (+15) | 5 phương pháp; tập dev/test tách riêng; bootstrap CI; kiểm chứng độc lập bằng tốc độ OXTS (§5.3) |

## 1. Đề cương

| Mục | Nội dung |
|---|---|
| Vấn đề | Đội thu thập báo cáo đã đủ số ảnh, nhưng ảnh là các khung liên tiếp của cùng chuyến xe. Số ảnh không phản ánh số tình huống. |
| Câu hỏi | Sau khi gộp ảnh gần trùng và đếm theo cảnh, những điều kiện nào thực sự còn thiếu? |
| Giả thuyết | **H1:** hash tệp không phát hiện được ảnh gần trùng. **H2:** hash cảm nhận hoặc embedding phát hiện được với precision ≥ 0.8 trên tập test. **H3:** gộp trùng không làm đầy được ô nào; lỗ hổng thật nằm ở điều kiện thu. |
| Chỉ số | Precision/Recall cặp trùng (có mẫu số và CI 95%). Số ảnh và số phiên mỗi ô trước/sau gộp. Gap so với quota. |
| Đối chứng | MD5 hash tệp. |
| Quy tắc chốt trước khi đo (slide 51) | Ngưỡng chọn trên **dev**: F1 cao nhất với precision ≥ 0.8. Sau đó đo **một lần** trên **test**, không chỉnh lại. Ô bắt buộc và quota ([configs/quota.csv](configs/quota.csv)) được định nghĩa trước khi xem kết quả. |

## 2. Nghiên cứu: vì sao chọn kỹ thuật này

* **pHash** — Zauner (2010). Phương pháp: lấy DCT của ảnh xám 32×32, giữ khối tần số thấp 8×8 rồi nhị phân hóa thành 64 bit. Khoảng cách Hamming nhỏ nghĩa là hai ảnh có cùng cấu trúc toàn cục. Cách này hợp với ảnh trùng do xe đứng yên. Điểm yếu đã biết: pHash mù với vật nhỏ di chuyển.
* **Embedding + similarity search** [R10, R11]: FiftyOne Brain nhúng ảnh bằng CNN pretrained rồi so cosine. PoC làm tương đương bằng **ResNet18 ImageNet** [R27] và **YOLO26m COCO** (`model.embed()`), chạy offline với ít phụ thuộc.
* **Đếm theo phiên thu:** KITTI [R13] tổ chức dữ liệu theo *drive*, nuScenes [R15] theo *scene*, và chọn keyframe thưa vì các khung liền nhau mang thông tin dư thừa. Vì vậy bài **định nghĩa ảnh trùng là cặp ảnh không thêm thông tin gán nhãn**, và dùng **drive làm `scene_id`** khi đếm độ phủ (slide 57).
* **Tín hiệu độc lập:** KITTI raw có GPS/IMU (OXTS) đồng bộ 10 Hz. Tốc độ xe cho biết xe có đứng yên hay không, mà không cần nhìn ảnh. Bài dùng tín hiệu này để kiểm chứng chéo nhãn tay (§5.3).

## 3. Dữ liệu và quyền sử dụng

| Thuộc tính | Giá trị |
|---|---|
| Nguồn | **KITTI raw data**, bản *synced + rectified* [R13]. https://www.cvlibs.net/datasets/kitti/raw_data.php. Tải bằng [src/00_download_kitti.py](src/00_download_kitti.py). |
| Giấy phép / điều khoản | Học viên đã đăng ký tài khoản KITTI và chấp nhận điều khoản: *"The datasets may only be used for non-commercial purposes"*. KITTI thường được công bố theo CC BY-NC-SA 3.0, nhưng trang hiện tại không ghi rõ tên giấy phép nên bài chỉ dẫn điều khoản ở trên. Repo **không chứa ảnh gốc**; script sẽ tải lại. |
| Lý do chọn | KITTI là nguồn gợi ý của đề D (slide 41). Dữ liệu là chuỗi khung liên tiếp 10 Hz từ cùng chuyến xe, khớp đúng mô tả đề. Có OXTS để kiểm chứng độc lập. Có nhiều loại đường: city, residential, road, campus. |
| Mẫu | 8 drive: `2011_09_26_drive_{0001,0002,0017,0020,0048,0052,0060}`, `2011_09_28_drive_0016`. Chỉ dùng camera màu trái `image_02` (1242×375) + `oxts`. Tổng **749 khung**, nằm trong khung "5–15 đoạn video". |
| Metadata | KITTI raw **không có trường thời tiết**. Thời tiết, thời điểm và loại đường được **gán bằng mắt theo từng drive** trong [configs/kitti_drive_meta.csv](configs/kitti_drive_meta.csv). Giờ thu từ `timestamps.txt` là 12:36–14:34, xác nhận ban ngày. |
| ID mẫu | `path` (drive/frame) trong `outputs/manifest.csv`. Mỗi cặp có `pair_id = <drive>_<cam>_<i>_<j>` trong `outputs/pairs.csv`. |
| Chia tập | Ứng viên là mọi cặp trong cùng drive cách nhau **1–30 khung** (0.1–3 s), tổng 18 786 cặp. Cửa sổ này dài vì thuật toán gộp so mỗi khung với ảnh đầu cụm, có thể cách vài giây. **Dev:** 60 cặp phân tầng theo 6 khoảng pHash, seed 16 ([strata.json](outputs/review/strata.json)). Chỉ dùng chọn ngưỡng. **Test:** 60 cặp ngẫu nhiên đơn giản, seed 2026, không trùng dev. Chỉ dùng đo. Các ảnh ghép không hiển thị điểm số; cả 5 thành viên cùng kiểm tra, sửa và tổng hợp nhãn cuối. Dev/test tách theo cặp, không tách theo drive: có 10 ảnh và 7 drive chung. Kết quả đánh giá các cặp chưa dùng chọn ngưỡng trong cùng kho; không diễn giải là đánh giá trên phiên thu độc lập. |
| Hạn chế | 1 camera, 8 drive cùng thành phố Karlsruhe, cùng tháng 9/2011. Mật độ và che khuất là proxy từ detector. |

**Quyền của mô hình**

| Mô hình | Giấy phép | Cách dùng |
|---|---|---|
| YOLO26m (Ultralytics) | AGPL-3.0 | Chỉ suy luận, cho mục đích học tập |
| ResNet18 (torchvision) [R27] | Mã nguồn BSD-3; trọng số học trên ImageNet | Chỉ suy luận, phi thương mại |

## 4. Triển khai

```
src/00_download_kitti.py        tải 8 drive, chỉ giữ image_02 + oxts (xóa zip)
src/01_index_features.py        md5, pHash, dHash; YOLO26m (đếm xe/người, box lớn nhất) + embedding; tốc độ OXTS
src/01b_resnet18_embed.py       embedding ResNet18 [R27]
src/02_pairs_and_review.py      mọi cặp 1–30 khung trong cùng drive; tập DEV + ảnh ghép gán nhãn mù
src/02b_holdout_sample.py       tập TEST ngẫu nhiên + ảnh ghép gán nhãn mù
src/03_dedup_coverage.py        PR trên DEV, chọn ngưỡng, gộp tuần tự, ma trận độ phủ, ví dụ
src/04_holdout_eval_and_gap.py  đo trên TEST với ngưỡng đã khóa (bootstrap CI); proxy OXTS; quota/gap
src/05_cvat_review.py           đẩy 120 cặp lên CVAT dưới dạng tag dup/diff để gán nhãn trực quan, rồi kéo nhãn về CSV
```

**Quy tắc gán nhãn** (áp dụng giống nhau cho dev và test):
* **dup** nếu gán nhãn ảnh thứ hai không thêm thông tin: cùng vị trí, cùng các đối tượng, bố cục gần như giữ nguyên.
* **diff** nếu xe đã đi đáng kể, **có đối tượng xuất hiện hoặc biến mất** (kể cả người đi bộ, xe đạp), hoặc người/xe di chuyển nhiều.
* Ca khó quyết định được đánh cờ `borderline`: dev 19/60, test 21/60.

**Gộp:** chạy tuần tự trong mỗi drive. Khung mới được so với **khung đầu cụm**, không so với khung liền trước, để tránh trôi dần.

**Ô bắt buộc:**
* Thời tiết × thời điểm, đếm theo **phiên**.
* **Loại đường** {city, residential, road, campus} × che khuất gần {< 5%, 5–25%, ≥ 25% diện tích ảnh của box lớn nhất}.
* Loại đường × mật độ {0–3, 4–9, ≥ 10 xe + người}.
* Ngưỡng đủ: ≥ 30 ảnh / ô sau gộp.

## 5. Kết quả

### 5.1 Tập DEV — dùng để chọn ngưỡng (60 cặp phân tầng, 22 dup)

| Phương pháp | Ngưỡng chọn | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| MD5 | bằng nhau | 0 | 0 | 22 | — | 0.00 |
| pHash Hamming | = 0 | 4 | 0 | 18 | 1.00 | 0.18 |
| dHash Hamming | = 0 | 4 | 1 | 18 | 0.80 | 0.18 |
| Embedding YOLO26m cos | ≥ 0.9989 | 6 | 1 | 16 | 0.86 | 0.27 |
| Embedding ResNet18 cos | ≥ 0.9713 | 13 | 3 | 9 | 0.81 | 0.59 |

![PR dev](outputs/figures/pr_curve.png)

Ngay trên dev, muốn giữ precision ≥ 0.8 thì pHash phải chọn ngưỡng 0, tức chỉ gộp các khung có cùng pHash; điều này không có nghĩa ảnh giống hệt ở mức pixel. Nới ngưỡng lên là bắt đầu gộp nhầm các cặp có người hoặc xe đạp di chuyển.

### 5.2 Tập TEST tách theo cặp — kết quả chính (60 cặp ngẫu nhiên, 22 dup, ngưỡng không chỉnh)

| Phương pháp | Ngưỡng (từ dev) | TP | FP | FN | Precision [CI 95%] | Recall [CI 95%] | Recall so với MD5 |
|---|---|---|---|---|---|---|---|
| **MD5 — đối chứng** | bằng nhau | 0 | 0 | 22 | — (0 dự đoán) | **0.00** | — |
| pHash Hamming | = 0 | 4 | 2 | 18 | 0.67 [0.25–1.00] | 0.18 [0.04–0.36] | +18 điểm % |
| dHash Hamming | = 0 | 1 | 1 | 21 | 0.50 [0.00–1.00] | 0.05 [0.00–0.16] | +5 điểm % |
| Embedding YOLO26m cos | ≥ 0.9989 | 5 | 1 | 17 | **0.83** [0.50–1.00] | 0.23 [0.06–0.42] | +23 điểm % |
| **Embedding ResNet18 cos** | ≥ 0.9713 | 11 | 9 | 11 | 0.55 [0.33–0.76] | **0.50** [0.29–0.71] | **+50 điểm %** |
| ResNet18 cos | ≥ 0.99 | 4 | 5 | 18 | 0.44 [0.12–0.80] | 0.18 [0.05–0.36] | +18 điểm % |

Bootstrap 2000 lần, seed 16. MD5 có recall 0 nên chỉ báo chênh lệch tuyệt đối (slide 52).

**Đọc kết quả**
* **H1 được xác nhận.** MD5 có recall 0 trên cả dev và test.
* **Kết quả YOLO26m ủng hộ H2 trên mẫu test này, nhưng độ bất định còn lớn.**
  * YOLO26m đạt precision 5/6 = 0.83, vượt tiêu chí ≥ 0.8 đã đặt. Tuy nhiên, CI 95% là 0.50–1.00 nên chưa đủ cơ sở khẳng định precision đạt ngưỡng này trên toàn kho.
  * Recall của YOLO26m là 5/22 = 0.23, cho thấy phương pháp còn bỏ sót nhiều cặp trùng. Bài không đặt trước ngưỡng recall tối thiểu cho H2; recall thấp là giới hạn thực tế, không phải tiêu chí để bác bỏ H2.
  * ResNet18 tìm được một nửa số cặp trùng, nhưng cứ 20 cặp nó gộp thì 9 cặp là gộp nhầm.
  * Precision của các phương pháp hash và ResNet18 đều tụt từ dev sang test, tức ngưỡng chọn trên dev không tổng quát được.
* **Tỷ lệ trùng:** tập test (lấy ngẫu nhiên từ các cặp còn lại sau khi loại dev) cho 22/60 = **36.7%** (Wilson CI 25.6–49.3%). Ước lượng phân tầng từ dev là 45.0%, nằm gần cận trên của CI.

### 5.3 Kiểm chứng độc lập bằng tốc độ xe (OXTS) — 741 cặp khung liên tiếp

Ở 401/741 cặp (54%), cả hai khung có tốc độ < 0.3 m/s, tức xe đứng yên. Đây là tín hiệu không dùng ảnh. Đối chiếu với các cặp mà từng phương pháp quyết định gộp:

| Phương pháp | Số cặp đề xuất gộp | Trong đó xe thực sự đứng yên | Tỷ lệ cặp xe đứng yên bị bắt được |
|---|---|---|---|
| pHash = 0 | 302 | **264 (87%)** | 66% |
| ResNet18 ≥ 0.9713 | 691 | 369 (53%) | 92% |
| ResNet18 ≥ 0.99 | 315 | 268 (85%) | 67% |

Nhìn theo tín hiệu "xe đứng yên", pHash = 0 khá đáng tin: 87% các cặp nó gộp đúng là lúc xe đứng yên. ResNet18 ở ngưỡng chọn từ dev gộp gần như mọi cặp liên tiếp (691/741), kể cả lúc xe đang chạy.

Nhưng **xe đứng yên chưa có nghĩa là ảnh trùng.** Trong các drive xe đứng yên (0017, 0060, campus 0016), người đi bộ và xe đạp vẫn di chuyển. Theo nhãn tay, phần lớn các cặp đó là *diff*. Đây là lý do recall trên nhãn tay thấp hơn nhiều so với recall theo proxy tốc độ.

### 5.4 Số ảnh trước/sau gộp và ma trận độ phủ

| Mức đếm | Trước | Sau gộp (pHash = 0) |
|---|---|---|
| Ảnh | 749 | **447** (−40%) |
| Cụm có ≥ 2 khung | — | 75 cụm. Cụm lớn nhất: 40 khung (drive 0060, giao lộ đèn đỏ) |
| Đoạn cách nhau ≥ 5 s (**chỉ là ước lượng thô**) | — | 17 |
| Phiên thu = `scene_id` | **8** | 8 |

> Bài **không** gọi số cụm hay số ảnh sau gộp là số cảnh độc lập (slide 45). Đơn vị độc lập duy nhất có bằng chứng là **8 drive**.

**(a) Thời tiết × thời điểm, đếm theo phiên** ([coverage_gap.csv](outputs/coverage_gap.csv))

| | day | dusk/dawn | night |
|---|---|---|---|
| sunny | **8 phiên** (749 → 447 ảnh) ✓ quota 2 | 0 / 2 ✗ | 0 / 2 ✗ |
| cloudy | 0 / 2 ✗ | 0 / 1 ✗ | 0 / 1 ✗ |
| rain | 0 / 2 ✗ | 0 / 1 ✗ | 0 / 2 ✗ |
| fog | 0 / 1 ✗ | 0 / 1 ✗ | 0 / 1 ✗ |

Tổng gap là **16 phiên**. Ma trận giống hệt nhau trước và sau gộp, vì gộp không tạo thêm ô mới (**H3 được xác nhận**).

**(b) Loại đường × che khuất gần / mật độ, đếm theo ảnh, ngưỡng 30**

![coverage](outputs/figures/coverage_before_after.png)

| Ô | Trước | Sau | Nhận xét |
|---|---|---|---|
| campus × đông (≥ 10) | 183 | **59** | Giảm mạnh nhất (−68%), vì xe đứng yên suốt drive |
| road × che khuất cao | 77 | 39 | Vẫn đủ ngưỡng, nhưng **chỉ đến từ 1 drive** (0052, kẹt xe sau xe tải) |
| road × vừa (4–9) | 41 | **17 ✗** | **Chỉ lộ ra là thiếu sau khi gộp** |
| residential × thấp | 39 | **28 ✗** | **Chỉ lộ ra là thiếu sau khi gộp** |
| campus × thấp | 184 | 58 | |
| city/residential/campus × che khuất cao | 0 | 0 ✗ | Không có trong kho |
| road × thưa, campus × thưa | 0 | 0 ✗ | Không có trong kho |

### 5.5 Ví dụ đúng/sai (đều nằm trong các cặp dev đã gán nhãn)

| Loại | Cặp | Điểm | Giải thích |
|---|---|---|---|
| **Trùng đúng** | R08 (0060, khung 58↔63), R16, R33 (campus) | pHash 0, cos ≥ 0.999 | Xe đứng yên, cảnh không đổi. [ex_true_duplicates.jpg](outputs/figures/ex_true_duplicates.jpg) |
| **Khác nhưng điểm rất giống** | R10 (0060, 31↔56), R52 (campus 40↔57), R57 (0060, 2↔20) | pHash 2, YOLO cos ≈ 0.997 | Xe đứng yên ở giao lộ hoặc campus, nhưng **xe đạp hoặc người đi bộ biến mất, hay ô tô rời khỏi khung**. Bố cục toàn ảnh gần như không đổi nên mọi phương pháp đều muốn gộp. [ex_false_merge.jpg](outputs/figures/ex_false_merge.jpg) |
| **Trùng bị bỏ sót** | R22, R00 (0020, pHash 16 / 14), R53 (0052, pHash 14) | | Xe bò chậm trong đường hẹp hoặc kẹt xe, khung hình dịch vài pixel, nên hash đổi dù nội dung không đổi. [ex_missed_duplicates.jpg](outputs/figures/ex_missed_duplicates.jpg) |
| **Gộp sai trong cụm lớn nhất** | Drive 0060, 40 khung | pHash = 0 | Cụm 4 giây ở đèn đỏ có **người đi xe đạp băng qua**. Đây là đối tượng VRU hiếm nhưng vẫn bị gộp chung. [ex_largest_cluster.jpg](outputs/figures/ex_largest_cluster.jpg) |

### 5.6 Kiểm tra gộp sai theo cụm thực tế

Đối chiếu 120 cặp đã gán nhãn với `outputs/dedup_assignments.csv`: 10 cặp có hai ảnh nằm trong cùng cụm; trong đó 8 cặp có nhãn `dup`, 2 cặp có nhãn `diff`. Hai ca gộp sai thực tế là **T40** (drive 0060, khung 4–7) và **T42** (campus 0016, khung 26–28). Xem `evidence/pairs.csv` và `evidence/pair_provenance.csv`. Tỷ lệ 2/10 chỉ mô tả các cặp đã kiểm và thực sự cùng cụm, không ước lượng tỷ lệ lỗi của mọi cụm trong kho.

Các cặp R10/R52/R57 ở §5.5 minh họa nguy cơ khi nới ngưỡng; không coi chúng là minh chứng thuật toán pHash=0 thực tế đã gộp. Kiểm định cặp theo ngưỡng ở §5.2 và quyết định gộp tuần tự theo ảnh đại diện là hai phép đo khác nhau.

## 6. Giới hạn

1. **Cả 5 thành viên cùng kiểm tra, sửa và tổng hợp nhãn cuối cho 120 cặp ảnh** (60 dev, 60 test). CSV lưu nhãn đã tổng hợp; trường `reviewed_by=admin` là tên tài khoản công cụ, không đại diện cho số người tham gia. Có 40/120 cặp borderline. Báo cáo dùng nhãn tổng hợp làm mốc đối chiếu; không suy ra chỉ số đồng thuận độc lập từ hai phiên bản nhãn tổng hợp.
2. Dev/test không trùng cặp nhưng chung 10 ảnh và 7 drive, nên các cặp có tương quan theo phiên thu. Bootstrap theo cặp chưa tính hết tương quan này. Mỗi tập chỉ 60 cặp, nên CI rộng (ví dụ precision của pHash trên test: 0.25–1.00).
3. Metadata thời tiết và loại đường do học viên gán bằng mắt, KITTI không cung cấp.
4. Che khuất và mật độ là proxy từ YOLO26m, không phải nhãn thật.
5. Chỉ 8 drive trong cùng một thành phố, 1 camera. Ô "road × che khuất cao" dựa hoàn toàn vào 1 drive.
6. Tốc độ OXTS chỉ là proxy cho "xe đứng yên", không phải "ảnh trùng" (§5.3).

### 6b. Quyền riêng tư và pháp lý

* Ảnh KITTI có **người đi đường và biển số xe nhìn rõ**. Theo Luật 91/2025/QH15 [R21] và Nghị định 356/2025/NĐ-CP [R22], đây là dữ liệu có thể nhận diện cá nhân.
* Repo không chứa ảnh gốc. Ảnh ghép thu nhỏ trong `outputs/figures` và `outputs/review*` chỉ dùng trong lớp học. Nếu công khai repo, phải làm mờ biển số và khuôn mặt trước.
* Điều khoản KITTI chỉ cho phép dùng phi thương mại. Không phân phối lại dữ liệu; người khác muốn chạy lại phải tự đăng ký tài khoản.

## 7. Kế hoạch thu bù và đề xuất quy trình

| Ưu tiên | Ô thiếu | Hành động | Mục tiêu |
|---|---|---|---|
| P0 | sunny × night, rain × day/night | Thu thêm phiên với cùng rig, cùng các loại đường | 6 phiên |
| P1 | sunny × dusk/dawn (2), cloudy × day (2), cloudy × dusk/dawn (1), cloudy × night (1), rain × dusk/dawn (1) | Thu đủ từng ô chưa có dữ liệu | 7 phiên |
| P1 | fog | Thu theo cơ hội, hoặc lấy từ nguồn có giấy phép như BDD100K [R12] / nuScenes [R15]. Phải ghi rõ lệch miền. | 3 phiên |
| P2 | city/residential/campus × che khuất cao; road × thưa; road/residential sau gộp | Thêm drive kẹt xe trong phố và đường quốc lộ vắng. Cần nhiều drive cho mỗi ô, không chỉ 1. | ≥ 30 ảnh / ô, ≥ 2 drive / ô |

**Quy trình gộp đề xuất** (rút ra từ §5.2, §5.3, §5.5):
1. **Ứng viên gộp:** tốc độ OXTS < 0.3 m/s **và** pHash ≤ 2.
2. **Không gộp** khi số người, xe đạp hoặc xe máy phát hiện được thay đổi giữa hai khung, hoặc khi có box của các đối tượng này dịch chuyển đáng kể. Đây là điều kiện chặn lỗi ở R10/R52/R57 và ở cụm lớn nhất.
3. Các cặp còn lại có ResNet18 cos ≥ 0.97 thì **đưa vào hàng chờ cho người xem**, không tự động gộp.
4. Bước tiếp theo nên thử: so sánh theo vùng hoặc theo đối tượng thay vì toàn ảnh, ví dụ IoU giữa các box của khung đầu cụm và khung mới.

## 8. Cách chạy lại

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt     # Python 3.12.10; ultralytics 8.4.214; torch 2.7.1; torchvision 0.22.1; ImageHash 4.3.2
# Cần tài khoản KITTI + chấp nhận điều khoản. yolo26m.pt đặt trong models/ (hoặc để Ultralytics tự tải)
./run_all.ps1
```
Trên Colab: mở [day16_colab.ipynb](day16_colab.ipynb), tải lên `project.zip` (thư mục bài) rồi chạy lần lượt các ô.

| Tham số | Giá trị |
|---|---|
| Seed | 16 (dev phân tầng, bootstrap) · 2026 (test ngẫu nhiên) |
| Cửa sổ cặp | 1–30 khung trong cùng drive |
| Các tầng pHash của dev | 0–2, 3–5, 6–9, 10–14, 15–20, ≥ 21 (mỗi tầng 10 cặp) |
| YOLO26m | `conf=0.35`, `imgsz=960`, batch 4 · embedding `imgsz=640` |
| pHash/dHash | `hash_size=8` |
| Ngưỡng chọn trên dev | pHash = 0 · dHash = 0 · YOLO cos ≥ 0.9989 · ResNet18 cos ≥ 0.9713 |
| Đứng yên (OXTS) | ‖(vf, vl)‖ < 0.3 m/s |
| Độ phủ | `MIN_PER_CELL=30` · che khuất < 5 / 5–25 / ≥ 25% · mật độ 0–3 / 4–9 / ≥ 10 |

**Kiểm chứng chạy lại trên Google Colab (T4 GPU):** notebook [day16_colab.ipynb](day16_colab.ipynb) đã được chạy lại từ đầu: tải KITTI, trích đặc trưng, rồi đánh giá. Kết quả lưu trong [outputs_colab/](outputs_colab/). Các con số khớp **hoàn toàn** với bản chạy trên máy:
* tập dev/test giống hệt nhau (do seed cố định);
* ngưỡng chọn trên dev giống hệt;
* bảng `holdout_eval.csv`, `coverage_gap.csv`, `speed_proxy_eval.csv` trùng khớp;
* 447 ảnh sau gộp, cụm lớn nhất 40 khung.

Đầu ra nằm trong `outputs/`: `manifest.csv`, `pairs.csv`, `method_eval.csv` (dev), `holdout_eval.csv` (test), `speed_proxy_eval.csv`, `dedup_assignments.csv`, `coverage_*.csv`, `coverage_gap.csv`, `summary.json`, `figures/`, `run_log_*.txt`.

## 9. Thành viên và phân công hoàn thiện

Cả 5 thành viên cùng kiểm tra, sửa và tổng hợp nhãn cho 120 cặp ảnh. Phân công bên dưới là trách nhiệm rà soát, hoàn thiện và bàn giao; không dùng lịch sử commit mới để suy ngược tác giả của toàn bộ mã cũ.

| Thành viên | Mã học viên | Trách nhiệm bàn giao |
|---|---|---|
| Đinh Tuấn Thành | 2A202603231 | Dữ liệu và nguồn gốc; rà soát phần phụ trách và bàn giao 2 commit. |
| Hà Khánh | 2A202603221 | Đặc trưng và phương pháp; rà soát phần phụ trách và bàn giao 2 commit. |
| Nguyễn Mạnh Quang | 2A202603241 | Gộp ảnh và độ phủ; rà soát phần phụ trách và bàn giao 2 commit. |
| Dương Quang Chung | 2A202603217 | Đánh giá dev/test; rà soát phần phụ trách và bàn giao 2 commit. |
| Nguyễn Thị Ngọc | 2A202603236 | Báo cáo và hồ sơ nộp; rà soát phần phụ trách và bàn giao 2 commit. |

Công cụ: Python, PyTorch, Torchvision, Ultralytics, ImageHash, Pillow, NumPy, Matplotlib và CVAT. Codex hỗ trợ rà soát, chuẩn hóa hồ sơ nộp và chuẩn bị gói bàn giao; các thành viên kiểm tra thay đổi trước khi commit bằng tài khoản của mình.

## Tài liệu tham khảo (đánh số theo slide Day 16)

* [R10] FiftyOne — Similarity Search · [R11] FiftyOne Brain API
* [R12] BDD100K — giấy phép · [R13] KITTI — bộ dữ liệu và bản quyền · [R15] nuScenes và nuImages
* [R21] Luật 91/2025/QH15 · [R22] Nghị định 356/2025/NĐ-CP · [R27] Torchvision — ResNet18
* Geiger, A., Lenz, P., Stiller, C., Urtasun, R. (2013). *Vision meets Robotics: The KITTI Dataset*. IJRR.
* Zauner, C. (2010). *Implementation and Benchmarking of Perceptual Image Hash Functions*.
* Caesar, H. et al. (2020). *nuScenes*. CVPR.

## 10. Hồ sơ chuẩn đề D và bước demo không cần tải dữ liệu

Các tệp nộp đặt tại gốc repo: `submission.json`, `data_manifest.csv`, `evidence/quota.csv`, `evidence/observations.csv`, `evidence/pairs.csv`.

```powershell
python src/06_export_submission.py
python src/07_validate_submission.py
```

Lệnh đầu xuất lại hồ sơ từ kết quả đã lưu; lệnh sau kiểm tra liên kết ID, quota, cờ gộp và nhãn đối chiếu. Đây là bước demo có thể chạy lại, không thay cho việc nhóm thực hiện buổi demo với người chấm.

`sample_id` là drive/camera/frame; `scene_id` và `group_id` trong manifest đều là drive. Có 749 mẫu, 12 ô quota và 120 cặp đã kiểm. `grouped=true` chỉ khi hai ảnh thực sự nằm trong cùng cụm của `dedup_assignments.csv`, không suy từ ví dụ có điểm số gần ngưỡng. Đọc `evidence/audit_summary.json` để xem số cặp gộp sai thực tế đã kiểm.

Ngày truy cập trong manifest là ngày rà soát lại metadata nguồn (30/11/2026), không phải ngày tải ảnh gốc. Quyền dùng cho bài học phi thương mại kế thừa khai báo đăng ký/chấp nhận điều khoản tại §3; không suy ra quyền phân phối lại ảnh. Các gói đưa lên Git không kèm ảnh ghép KITTI; nhóm giữ bản ảnh để demo theo quyền truy cập phù hợp và có thể tái tạo bằng pipeline. Không tự gán giấy phép cho mã và dữ liệu của bên thứ ba.

Các hình PR và độ phủ là số liệu tổng hợp. Đường dẫn ảnh `.jpg` trong §5 dùng cho bản làm việc tại máy, có thể chưa tồn tại trong bản Git chỉ chứa mã và số liệu.
