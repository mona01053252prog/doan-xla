# Các nội dung cần bổ sung cho báo cáo

## Mục tiêu

Bổ sung các phần còn thiếu để báo cáo thể hiện đầy đủ:

1. Thuật toán có thể tái hiện.
2. Lý do lựa chọn phương pháp Frangi.
3. Cách đánh giá có kiểm soát và giải thích đúng phạm vi.

---

## 1. Dùng code thật làm nguồn cho phần thuật toán

Không nên tự viết một thuật toán giả khác với chương trình trong folder. Báo cáo
cần được đối chiếu trực tiếp với:

- `retina/data/prep.py`: đọc ảnh, mask FOV và Ground Truth;
- `retina/vessels/pipeline.py`: tiền xử lý, Frangi, Otsu, hậu xử lý và đánh giá;
- `scripts/tune.py`: thử `factor` và `min_size`.

Pseudo-code chỉ là bản tóm tắt để người đọc dễ theo dõi, không phải bằng chứng
thực nghiệm. Nếu không bị yêu cầu riêng, có thể bỏ pseudo-code và đưa các đoạn
code quan trọng vào phụ lục, còn chương phương pháp giải thích bằng lưu đồ và
văn bản.

### 1.1. Các đoạn code thực tế cần trích vào phụ lục

Trích nguyên văn hoặc gần nguyên văn các hàm sau từ `retina/vessels/pipeline.py`, không tự
đổi tham số:

```python
def vesselness(rgb, fov):
    g = rgb[:, :, 1]
    g = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(float) / 255.0

    fov_in = cv2.erode(
        fov.astype(np.uint8),
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (15, 15)
        ),
    ).astype(bool)
    bg = g[fov].mean()
    g = np.where(fov, g, bg)

    v = frangi(
        g,
        sigmas=[1.5, 2, 2.5, 3],
        black_ridges=True,
    )
    v[~fov_in] = 0
    return v, fov_in
```

```python
def segment(rgb, fov, min_size=100, factor=0.4):
    v, fov_in = vesselness(rgb, fov)
    v = v / (v[fov_in].max() + 1e-9)
    t = factor * threshold_otsu(np.sqrt(v[fov_in]))
    mask = (np.sqrt(v) > t) & fov_in
    mask = binary_opening(mask, disk(1))
    mask = remove_small_objects(mask, min_size)
    return mask, v
```

```python
def metrics(pred, gt, score, fov):
    p, g, s = pred[fov], gt[fov], score[fov]
    tp = (p & g).sum()
    tn = (~p & ~g).sum()
    fp = (p & ~g).sum()
    fn = (~p & g).sum()
    return dict(
        Acc=(tp + tn) / (tp + tn + fp + fn),
        Sens=tp / (tp + fn),
        Spec=tn / (tn + fp),
        Dice=2 * tp / (2 * tp + fp + fn),
        IoU=tp / (tp + fp + fn),
        AUC=roc_auc_score(g, s),
    )
```

Khi viết phần thuyết minh, phải đối chiếu các đoạn trên với code hiện tại.
Đặc biệt không được mô tả Gaussian Blur trong một thứ tự khác, không được
ghi ngưỡng là `Otsu` thuần túy vì code thực tế dùng:

```python
t = 0.4 * threshold_otsu(np.sqrt(v[fov_in]))
```

### 1.2. Code đọc dữ liệu cần được mô tả đúng

Từ `retina/data/prep.py`, báo cáo cần nói rõ `load_split()` đọc:

```python
rgb = np.array(Image.open(p).convert("RGB"))
mask = (np.array(Image.open(mp[0])) > 0) if mp else None
gt = (np.array(Image.open(gp[0])) > 0) if gp else None
```

Điều này giải thích vì sao ảnh test có thể chạy dự đoán nhưng không tính được
Dice/IoU khi không có file Ground Truth.

### 1.3. Khuyến nghị trình bày

- Trong chương phương pháp: dùng lưu đồ + giải thích từng hàm thật.
- Trong phụ lục: đưa code thật của `vesselness()`, `segment()`,
  `metrics()` và phần đọc dữ liệu.
- Chỉ thêm pseudo-code nếu giảng viên yêu cầu riêng; nếu thêm, phải sinh
  trực tiếp từ code thật và kiểm tra từng dòng với `retina/vessels/pipeline.py`.

---

## 2. Bổ sung lý do lựa chọn phương pháp Frangi

Thêm một mục, ví dụ:

> **2.x. Lý do lựa chọn phương pháp Frangi**

Nên giải thích rằng mạch máu võng mạc có đặc trưng dạng đường ống/dải dài,
vì vậy Frangi phù hợp để phát hiện cấu trúc dạng ống ở nhiều tỷ lệ.

Có thể thêm bảng tổng quan:

| Phương pháp | Ưu điểm | Hạn chế |
|---|---|---|
| Green channel + Otsu | Đơn giản, tốc độ nhanh | Nhạy với ánh sáng và nhiễu |
| Gabor filter | Phát hiện kết cấu theo hướng | Cần nhiều hướng và tham số |
| Matched filter | Phù hợp mô hình mạch dạng tuyến | Nhạy với hướng và độ rộng mạch |
| Frangi filter | Phù hợp cấu trúc dạng ống, hỗ trợ đa tỷ lệ | Có thể bỏ sót mạch rất nhỏ |

Phần kết luận nên nêu:

> Frangi được lựa chọn vì mô hình hóa tốt cấu trúc dạng ống của mạch máu và
> cho phép phát hiện các mạch có kích thước khác nhau. Các bước CLAHE, Otsu
> và hậu xử lý hình thái học được sử dụng để tăng tương phản, tạo mask nhị
> phân và loại bỏ nhiễu.

Không cần triển khai đầy đủ Gabor hoặc matched filter nếu phạm vi đồ án
không yêu cầu. Chỉ cần trình bày cơ sở lựa chọn và có baseline/ablation để
chứng minh pipeline được chọn là hợp lý.

---

## 3. Đưa bảng baseline/ablation vào báo cáo

Đã có kết quả thực nghiệm cần đưa vào phần kết quả:

| Phương pháp | Dice | IoU |
|---|---:|---:|
| Green + CLAHE + Otsu | 0.3335 | 0.2024 |
| Frangi + Otsu | 0.6108 | 0.4431 |
| Frangi + morphology | 0.7214 | 0.5677 |

Giải thích:

- Green + CLAHE + Otsu là baseline đơn giản.
- Frangi + Otsu cho thấy tác động của bộ lọc phát hiện cấu trúc dạng ống.
- Frangi + morphology là phương pháp đầy đủ.
- Dice tăng từ 0.6108 lên 0.7214 sau khi thêm hậu xử lý hình thái học.

File kết quả hiện có:

- `output/baseline_comparison.csv`
- `output/metrics_per_image.png`
- `output/metrics_train.csv`
- `output/segmentation_result.png`

---

## 4. Bổ sung phân tích độ nhạy tham số

Đưa kết quả từ `scripts/tune.py` vào báo cáo, không chỉ để trong code.

Các tham số đã thử:

- `factor`: 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0.
- `min_size`: 30, 60, 100.

Kết quả lựa chọn:

```text
factor = 0.4
min_size = 100
Dice trên nhóm A = 0.7113
Dice trên nhóm B = 0.7315
```

Nên thêm bảng hoặc biểu đồ để giải thích xu hướng:

- factor quá thấp: dễ nhận nhầm nhiễu;
- factor quá cao: bỏ sót mạch;
- min_size quá nhỏ: còn nhiều vùng nhiễu;
- min_size quá lớn: mất các mạch nhỏ.

Nếu có thời gian, có thể thử thêm một thí nghiệm nhỏ với các bộ `sigma`
khác nhau hoặc tham số CLAHE. Không cần mở rộng quá nhiều nếu không đủ thời
gian.

---

## 5. Làm rõ cách chia dữ liệu và phạm vi kết quả

Phải ghi rõ trong báo cáo:

- DRIVE có 20 ảnh training và 20 ảnh test trong dữ liệu đang sử dụng.
- Training có Ground Truth để tính các chỉ số.
- Test DRIVE hiện không có Ground Truth đi kèm, nên chỉ xuất mask dự đoán.
- Các chỉ số `Dice = 0.7214`, `IoU = 0.5677`, `Sensitivity = 0.6979`,
  `Specificity = 0.9651`, `AUC = 0.9008` là kết quả trên 20 ảnh training.
- HRF có 45 ảnh kèm Ground Truth mạch và FOV; kết quả external evaluation
  được lưu riêng trong `output/hrf_external_metrics.csv`.
- IDRiD2 có mask cho MA, HE, EX, SE và OD; số mask không đồng đều giữa các
  lớp. File annotation vắng mặt phải được xem là chưa có annotation, không tự
  quy thành nhãn âm tính.

Không nên gọi các chỉ số này là kết quả trên test set.

Nên ghi rõ quy trình tuning:

```text
Nhóm A: dùng để chọn factor và min_size.
Nhóm B: dùng để kiểm tra lại bộ tham số đã chọn.
```

Nếu báo cáo đưa thêm kết quả chạy trên toàn bộ 20 ảnh training, cần chú thích
đó là kết quả tham khảo trên toàn bộ training set, không phải đánh giá độc lập.

---

## 6. Bổ sung phân tích kết quả tốt và kết quả kém

Nên chọn ít nhất:

- một ảnh có Dice cao;
- một ảnh có Dice trung bình;
- một ảnh có Dice thấp.

Phân tích các vùng:

- mạch lớn thường được phát hiện tốt;
- mạch nhỏ và mảnh dễ bị bỏ sót;
- vùng sáng không đồng đều có thể tạo false positive;
- chất lượng và độ tương phản ảnh ảnh hưởng đến kết quả.

Nên dùng ảnh:

```text
Ảnh gốc | Ground Truth | Prediction | Error map
```

và giải thích màu trên error map:

- trắng: dự đoán đúng;
- đỏ: false positive;
- xanh: false negative.

---

## 7. Nêu hạn chế và hướng phát triển

Thêm một mục ngắn:

### Hạn chế

- Với DRIVE, các chỉ số đã báo cáo hiện là trên training; test DRIVE không có
  Ground Truth trong dữ liệu sử dụng.
- HRF đã được dùng làm đánh giá ngoài với tham số cố định. Dice trung bình
  hiện tại là 0.3294; khác biệt độ phân giải và tỷ lệ pixel so với DRIVE có
  thể ảnh hưởng đáng kể, nên cần phân tích thêm trước khi kết luận.
- Mô hình baseline IDRiD2 đã được huấn luyện và đánh giá riêng, nhưng metric
  trên test còn thấp; chưa đủ tin cậy để dự đoán mức bệnh hoặc định vị tổn thương.
- Phương pháp còn bỏ sót một số mạch nhỏ.
- Kết quả phụ thuộc vào độ sáng, độ tương phản và chất lượng ảnh.
- Frangi và các tham số hiện tại chưa chắc tối ưu cho bộ dữ liệu khác.

### Hướng phát triển

- Nghiên cứu chuẩn hóa tỷ lệ ảnh/đặc trưng đa tỷ lệ, sau đó đánh giá lại trên
  HRF mà không tinh chỉnh trên tập đánh giá.
- Cải thiện riêng mô hình phân đoạn tổn thương IDRiD2 và bộ phân loại mức độ
  bệnh; giữ nguyên tập test cho đến khi chốt phương pháp và báo cáo metric phù
  hợp cho từng bài toán.
- Thử adaptive threshold hoặc nhiều cấu hình Frangi.
- So sánh thêm với Gabor/matched filter.
- So sánh với phương pháp học sâu như U-Net nếu phạm vi môn học cho phép.

---

## 9. Trạng thái code mở rộng với HRF và IDRiD2

- `app.py` cho phép chọn phân đoạn mạch trên DRIVE/HRF, xem Ground Truth
  IDRiD2, xem dự đoán lesion của baseline, và chạy baseline phân độ DR.
  Ground Truth và dự đoán được ghi nhãn riêng. Hình Ground Truth được lưu tại
  `output/idrid2/<split>/<label>/`; hình dự đoán lưu tại
  `output/idrid2/inference/<split>/<label>/`.
- `retina/vessels/quality.py` tính độ sáng, tương phản, tỷ lệ pixel tối/sáng, phương
  sai Laplacian và một proxy tần số cao. Đây là chỉ báo mô tả ảnh, không phải
  kết luận ảnh có nhiễu hay không; code không tự động khử nhiễu.
- Chạy `python -m scripts.evaluate_hrf` để đánh giá toàn bộ HRF bằng pipeline mạch hiện
  tại. Kết quả theo từng ảnh được ghi vào
  `output/hrf_external_metrics.csv`; không chọn tham số dựa trên HRF.
- Đánh giá toàn bộ 45 ảnh HRF với tham số cố định hiện cho Dice trung bình
  `0.3294`, IoU `0.1990`, Sensitivity `0.8199`, Specificity `0.6817` và AUC
  `0.7932`. Đây là kết quả external evaluation của pipeline hiện tại, không
  phải chẩn đoán bệnh và không nên so sánh trực tiếp với điểm DRIVE nếu chưa
  phân tích khác biệt độ phân giải và quy trình gán nhãn.
- Một hình tổng hợp minh họa Ground Truth của MA, HE, EX, SE và OD được lưu
  trong `output/idrid2/training/<label>/`; các hình này minh họa annotation
  của dữ liệu, không phải dự đoán từ mô hình.

---

## 10. Baseline IDRiD2: kết quả và giới hạn

Đã huấn luyện baseline phân độ trên 413 ảnh train và đánh giá một lần trên
103 ảnh test chính thức. Các ảnh thuộc bài toán phân độ không phải các ảnh
thuộc bài toán phân đoạn lesion; không ghép kết quả của hai mô hình như thể
chúng đến từ cùng một ảnh.

| Bài toán | Macro-F1 test | Balanced accuracy | Quadratic weighted kappa |
|---|---:|---:|---:|
| Phân độ DR (0–4) | 0.2462 | 0.2477 | 0.1453 |
| Nhãn nguy cơ phù hoàng điểm theo IDRiD2 (0–2) | 0.3045 | 0.5162 | 0.3883 |

Đây là kết quả yếu. Đặc biệt, macro-F1 phân độ DR thấp; mô hình chưa đủ cơ sở
để đưa ra nhận định nguy cơ bệnh cho ảnh mới. Điểm đầu ra của mô hình không
được hiệu chuẩn, không được gọi là xác suất lâm sàng. Báo cáo lưu tại
`output/idrid2/evaluation/grading_summary.json` và dự đoán từng ảnh tại
`output/idrid2/evaluation/grade_test_predictions.csv` và
`output/idrid2/evaluation/edema_risk_test_predictions.csv`.

Các bộ phát hiện MA/HE/EX/SE được huấn luyện riêng trên tập phân đoạn và đánh
giá trên 27 ảnh test có annotation (SE có 14 ảnh được gán nhãn). Dice trung
bình test:

| Tổn thương | Dice | IoU | Sensitivity |
|---|---:|---:|---:|
| MA | 0.0157 | 0.0079 | 0.7393 |
| HE | 0.1005 | 0.0566 | 0.6412 |
| EX | 0.1782 | 0.1055 | 0.7202 |
| SE | 0.0744 | 0.0398 | 0.3472 |

Dice rất thấp dù sensitivity ở một số lớp cao, cho thấy có nhiều dự đoán dương
tính giả; không trình bày các overlay này như kết quả phát hiện tổn thương
đáng tin cậy. Màn hình ứng dụng chỉ dùng để minh họa baseline nghiên cứu và
hiển thị cảnh báo; không dùng để chẩn đoán, sàng lọc hay hướng dẫn điều trị.
Các summary và metric từng ảnh được lưu tại `output/idrid2/evaluation/`.

Lệnh tái tạo các kết quả:

```powershell
py -3.14 -m scripts.train_idrid_models --task grading --jobs 1
py -3.14 -m scripts.train_idrid_models --task lesions --jobs -1
```

---

## 8. Bổ sung sơ đồ thuật toán vào báo cáo

Không chỉ đưa code; báo cáo cần có **flowchart thuật toán** để người đọc thấy
trình tự xử lý. Nên đặt sơ đồ ở đầu chương phương pháp, trước phần giải thích
chi tiết từng bước.

### 8.1. Sơ đồ cần dùng

Sử dụng flowchart kỹ thuật theo luồng chính:

```text
(BẮT ĐẦU)
     |
     v
 / Đọc ảnh RGB, mask FOV /
     |
     v
< Còn ảnh chưa xử lý? >
     | Có
     v
+----------------------------------+
| Tiền xử lý                      |
| Green channel                   |
| CLAHE -> Gaussian Blur          |
| Giới hạn theo FOV               |
+----------------------------------+
     |
     v
+----------------------------------+
| Xác định vùng FOV hợp lệ        |
| Erode mask bằng kernel 15 x 15  |
+----------------------------------+
     |
     v
+----------------------------------+
| Frangi filter đa tỷ lệ          |
| sigma = [1.5, 2, 2.5, 3]       |
+----------------------------------+
     |
     v
+----------------------------------+
| Chuẩn hóa vesselness            |
| Lấy căn bậc hai                 |
| T = 0.4 x Otsu                  |
+----------------------------------+
     |
     v
+----------------------------------+
| Hậu xử lý hình thái học         |
| Opening disk(1)                |
| Xóa vùng nhỏ hơn 100 pixel      |
+----------------------------------+
     |
     v
 / Lưu vessel mask /
     |
     v
< Có Ground Truth? >
     | Có                         | Không
     v                            v
+-------------------------+   / Chỉ lưu mask test /
| Tính metrics            |          |
| Dice, IoU, AUC, ...     |          |
+-------------------------+          |
     |______________________________/
                    |
                    v
          < Xử lý ảnh tiếp theo >
                    |
          Không còn ảnh -> (KẾT THÚC)
```

Khi vẽ chính thức trong Word/PowerPoint, thay các ký hiệu văn bản bằng:

| Thành phần | Ký hiệu flowchart |
|---|---|
| Bắt đầu / kết thúc | Oval (Terminator) |
| Đọc ảnh hoặc lưu mask | Bình hành (Data) |
| Một bước xử lý | Chữ nhật (Process) |
| Điều kiện rẽ nhánh | Hình thoi (Decision) |
| Hướng thực hiện | Mũi tên (Connector) |

### 8.2. Cách bố trí sơ đồ

- Đặt luồng xử lý chính theo một cột từ trên xuống dưới.
- Đặt nhánh `Có/Không` ở hai bên hình thoi, không để mũi tên cắt qua
  các khối khác.
- Hình thoi thứ nhất là `Còn ảnh chưa xử lý?`; nhánh `Có` đi vào pipeline,
  nhánh `Không` đi đến `KẾT THÚC`.
- Hình thoi thứ hai là `Có Ground Truth?`; nhánh `Có` đi đến đánh giá,
  nhánh `Không` chỉ lưu mask.
- Sau khi xử lý xong một ảnh, mũi tên quay về điều kiện `Còn ảnh chưa xử lý?`.
- Các khối xử lý nên cùng chiều rộng và được đánh số theo thứ tự.

### 8.3. Đối chiếu sơ đồ với code thật

| Khối trên sơ đồ | Code nguồn |
|---|---|
| Đọc ảnh, FOV, Ground Truth | `retina/data/prep.py -> load_split()` |
| Green channel, CLAHE, Gaussian Blur | `retina/vessels/pipeline.py -> vesselness()` |
| Erode FOV | `retina/vessels/pipeline.py -> vesselness()` |
| Frangi đa tỷ lệ | `retina/vessels/pipeline.py -> vesselness()` |
| Chuẩn hóa, căn bậc hai, Otsu | `retina/vessels/pipeline.py -> segment()` |
| Opening, xóa vùng nhỏ | `retina/vessels/pipeline.py -> segment()` |
| Metrics | `retina/vessels/pipeline.py -> metrics()` |
| Thử factor và min_size | `scripts/tune.py` |

Không vẽ bước không có trong code. Đặc biệt, `retina/data/prep.py` có hàm
`preprocess()` để tạo ảnh minh họa, nhưng pipeline phân đoạn chính sử dụng
`vesselness()` trong `retina/vessels/pipeline.py`; sơ đồ phải lấy `retina/vessels/pipeline.py` làm nguồn
chuẩn.

Tên hình đề xuất:

> **Hình 3.x. Flowchart thuật toán phân đoạn mạch máu võng mạc trên ảnh DRIVE**

File sơ đồ SVG đã tạo để tham khảo:

- `output/technical_algorithm_flowchart.svg`
- `output/system_flowchart.svg`

---

## 9. Checklist gửi Claude kiểm tra

- [ ] Đã có flowchart kỹ thuật với oval, bình hành, chữ nhật và hình thoi.
- [ ] Flowchart có luồng lặp xử lý từng ảnh và nhánh training/test.
- [ ] Mỗi khối trong flowchart đều đối chiếu được với code thật.
- [ ] Không vẽ bước không tồn tại trong `retina/vessels/pipeline.py`.
- [ ] Đã đưa các đoạn code thật, ngắn và cốt lõi vào phần phương pháp.
- [ ] Đã đưa code đầy đủ vào phụ lục thay vì dán toàn bộ vào chương chính.
- [ ] Đã giải thích vì sao chọn Frangi.
- [ ] Đã đưa bảng baseline/ablation vào báo cáo.
- [ ] Đã đưa phân tích độ nhạy `factor` và `min_size`.
- [ ] Đã phân biệt rõ training và test.
- [ ] Không gọi kết quả training là kết quả test.
- [ ] Đã phân tích ảnh tốt, ảnh trung bình và ảnh kém.
- [ ] Đã nêu hạn chế và hướng phát triển.
- [ ] Sơ đồ flowchart khớp với code thực tế.

## Đối chiếu hai cấu hình trên 45 ảnh HRF

Đối chiếu theo mã ảnh trong `output/hrf_external_metrics.csv` (kết quả gốc đã lưu)
và `output/hrf_normalized_metrics.csv` (chạy lại với chuẩn hóa). Mỗi ảnh có
trọng số bằng nhau. Không cộng gộp điểm ảnh của cả bộ.

| Cấu hình | Dice | IoU | Độ nhạy | Độ đặc hiệu | AUC |
|---|---:|---:|---:|---:|---:|
| Độ phân giải gốc | 0.3294 | 0.1990 | 0.8199 | 0.6817 | 0.7932 |
| Chuẩn hóa đường kính vùng quan sát về khoảng 540 px | 0.6112 | 0.4436 | 0.7040 | 0.9398 | 0.9302 |

Dice tăng trên 45/45 ảnh. Theo nhóm tên tệp, Dice trung bình của dr tăng
từ 0.2917 lên 0.5535, g từ 0.3017 lên 0.6076 và h từ 0.3949 lên 0.6724.
Chuẩn hóa giúp giảm tỷ lệ nhận nhầm nền thành mạch nhưng làm bỏ sót nhiều
điểm mạch hơn. Precision sau chuẩn hóa đạt 0.5557. Chưa thể kết luận các
mạch bị bỏ sót chủ yếu là mạch nhỏ nếu chưa phân tích theo đường kính.

Đây là so sánh bổ sung sau khi đã xem kết quả HRF ban đầu. Giữ cả hai dòng
khi trình bày. Cần một bộ dữ liệu độc lập mới để xác nhận cấu hình được chọn.

Chạy lại từ thư mục gốc với `python -m scripts.evaluate_hrf --normalize-scale`.
