# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót — Nhóm `NHOMVINT023`

> **Tóm tắt kết quả PoC (Zero-Leakage, CPU Reproducible):** Trên kho `pool` gồm **169 ảnh COCO val2017 hợp lệ (non-ND)** với tỷ lệ lỗi nền **35/169 (20,7%)**, phương pháp **Hybrid (Cross-Model FPN + SAHI 2×2 + Low-Conf + ResNet18 Seed Similarity) + Diversity Guard** đạt **18/20 ảnh (90,0%)** chứa lỗi bỏ sót người nhỏ (`height < 64 px`) ở ngân sách `K = 20`, vượt **+65,0 điểm phần trăm (gấp 3,60×)** so với đối chứng lấy mẫu ngẫu nhiên (`seed = 16`: **5/20 = 25,0%**) và vượt xa phân phối ngẫu nhiên 100 seed (`4,16 ± 1,79 / 20`, trung vị `4/20`, `p_MC = 0,0000`, `p_hypergeom = 8,896e-13`).

## Cấu trúc thư mục bài nộp

- [submission.json](submission.json) — Cấu hình chuẩn `day16-codex-v1`, khóa giao thức thử nghiệm trước khi mở nhãn `pool`.
- [data_manifest.csv](data_manifest.csv) — Sổ nguồn 300 ảnh (31 `dev`, 169 `pool`, 100 `excluded` vì giấy phép NoDerivs), kèm SHA-256 và kiểm quyền từng ảnh.
- [evidence/selected.csv](evidence/selected.csv) — Top `K = 20` ảnh của `baseline` và `proposed`, cột `verified` (`true`/`false`) và đường dẫn bằng chứng.
- [evidence/verification_details.csv](evidence/verification_details.csv) — Chi tiết số người thật, số người nhỏ bị bỏ sót, chiều cao từng box bỏ sót và điểm thành phần của từng ảnh trong top 20.
- [evidence/dev_slice_metrics.csv](evidence/dev_slice_metrics.csv) — Độ phủ recall theo lát cắt chiều cao trên tập `dev`.
- [evidence/ablation_methods.csv](evidence/ablation_methods.csv) — *(+15đ thử thách bổ sung)* So sánh 5 phương pháp đơn lẻ/tổng hợp và 5 phép loại bỏ thành phần (ablation) tại `K ∈ {10, 15, 20, 30}` cùng AP/AUROC trên toàn kho `pool`.
- [evidence/multi_seed_baseline.csv](evidence/multi_seed_baseline.csv) — *(+15đ thử thách bổ sung)* Phân phối đối chứng ngẫu nhiên qua 100 seed (`0..99`).
- [evidence/charts/](evidence/charts/) — Biểu đồ phân tích lỗi trên `dev`, so sánh các phương pháp trên `pool`, kiểm toán quản trị dữ liệu ([data_governance_audit.png](evidence/charts/data_governance_audit.png)), kiểm định thống kê ablation + 100-seed ([ablation_stats_analysis.png](evidence/charts/ablation_stats_analysis.png)) và kiểm định độ nhạy `h < 32 px` + phân tích lỗi FP/FN ([error_sensitivity_analysis.png](evidence/charts/error_sensitivity_analysis.png)).
- [evidence/data_governance_audit.json](evidence/data_governance_audit.json) — Báo cáo kiểm toán chi tiết giấy phép COCO/Flickr, phân phối cosine chéo tập (`5.239` cặp) & trong kho `pool` (`14.196` cặp) và kiểm tra chống rò rỉ.
- [evidence/ablation_stats_report.json](evidence/ablation_stats_report.json) — Báo cáo tái lập không nhãn 10 phương pháp, đóng góp biên từng thành phần, ma trận Spearman/Jaccard, khoảng tin cậy Wilson 95% và kiểm định Fisher/Hypergeometric.
- [evidence/error_sensitivity_audit.json](evidence/error_sensitivity_audit.json) — Báo cáo kiểm định độ nhạy ngưỡng chiều cao (`h < 16..64 px`), kiểm tra toàn vẹn 7 ảnh overlay và chẩn đoán định lượng bộ lọc `IoA / inside_ratio` trên các ca FP/FN.
- [evidence/overlays/](evidence/overlays/) — 7 ảnh minh họa trực quan (3 ca trúng, 2 ca báo sai của `proposed`, 1 ca trượt của `baseline`, 1 ca bỏ sót ngoài top-20) kèm đầy đủ ghi công nguồn & giấy phép CC.
- [src/run_poc.py](src/run_poc.py), [src/validate_submission.py](src/validate_submission.py), [src/audit_data_governance.py](src/audit_data_governance.py), [src/analyze_ablation_stats.py](src/analyze_ablation_stats.py) & [src/analyze_error_sensitivity.py](src/analyze_error_sensitivity.py) — Mã nguồn PoC chạy lại được trên CPU, kiểm tra toàn vẹn bài nộp, kiểm toán quản trị dữ liệu, kiểm định thống kê ablation và phân tích lỗi/độ nhạy độc lập.
- [tests/test_data_governance.py](tests/test_data_governance.py), [tests/test_ablation_stats.py](tests/test_ablation_stats.py) & [tests/test_error_sensitivity.py](tests/test_error_sensitivity.py) — Bộ `unittest` tự động kiểm chứng manifest, phân loại giấy phép, không rò rỉ dữ liệu, ablation, 100-seed, độ nhạy `h < 32 px`, 7 ảnh overlay và tính di động của notebook.
- [docs/DEMO_GUIDE_DINH_THANH_VINH.md](docs/DEMO_GUIDE_DINH_THANH_VINH.md), [docs/DEMO_GUIDE_NGUYEN_KHANH_TUNG.md](docs/DEMO_GUIDE_NGUYEN_KHANH_TUNG.md) & [docs/DEMO_GUIDE_PHAM_DUC_THO.md](docs/DEMO_GUIDE_PHAM_DUC_THO.md) — Tài liệu chuẩn bị demo & phản biện Q&A cho phần Quản trị dữ liệu, phần Ablation/Thống kê và phần Kiểm chứng overlay/Phân tích lỗi & Độ nhạy.
- [notebooks/day16_trackA_poc.ipynb](notebooks/day16_trackA_poc.ipynb) — Notebook tổng hợp có đầy đủ kết quả chạy thực tế và hình ảnh.

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

1. **Phạm vi và phát biểu vấn đề:**
   - Bộ phát hiện nhẹ dùng trên thiết bị biên **SSDlite320 MobileNetV3-Large** (đầu vào resize về `320 × 320`) đạt recall khá tốt với người kích thước lớn, nhưng chỉ số trung bình che khuất nhóm lỗi nghiêm trọng ở người đứng xa hoặc kích thước nhỏ (Slide 7, 42).
   - **Định nghĩa lỗi mục tiêu (`protocol.target_failure`):** Ảnh chứa ít nhất **1 nhãn gốc `person` không phải đám đông (`iscrowd = 0`) có chiều cao `h < 64 px`** trong tọa độ ảnh gốc (tương đương `< 32 px` sau khi SSDlite320 thu nhỏ ảnh COCO ~640 px về `320 × 320`) mà mô hình chính `SSDlite320_MobileNetV3_Large` (ngưỡng tin cậy `conf >= 0,30`, khớp tham lam 1-1 ở `IoU >= 0,50`) **bỏ sót**.
   - **Phân tích trên tập `dev` (31 ảnh, 86 nhãn `person` non-crowd):** Recall của `SSDlite320` giảm mạnh theo chiều cao đối tượng: `>= 128 px` đạt **75,0% (27/36)**, `64–128 px` đạt **8,3% (2/24)**, còn `< 64 px` rơi xuống **0,0% (0/26)** (`0/10` ở `< 32 px` và `0/16` ở `32–64 px`), xuất hiện trên **9/31 ảnh hạt giống** trên `dev`.

   ![Dev slice recall](evidence/charts/dev_error_analysis.png)

2. **Giả thuyết:**
   - Trong kho ảnh **chưa gán nhãn (`pool`)**, thu thập ngẫu nhiên chỉ đạt tỷ lệ trúng xấp xỉ tỷ lệ nền tự nhiên (~20%). Nếu kết hợp tín hiệu không cần nhãn gồm: (i) bất đồng liên mô hình với một bộ phát hiện hai giai đoạn có tháp đặc trưng (FPN) trên vật thể nhỏ, (ii) bất đồng đa tỉ lệ nội tại bằng cắt lưới chồng lấn trên chính SSDlite320, (iii) dự đoán `person` tin cậy thấp gần ngưỡng (`0,05 <= conf < 0,30`), và (iv) độ tương đồng đặc trưng thị giác tới các ảnh hạt giống lỗi trên tập `dev`, kết hợp lọc gần trùng — ta có thể khai thác được lô ảnh chứa lỗi người nhỏ với độ chính xác (mining precision) cao hơn rõ rệt so với lấy mẫu ngẫu nhiên ở cùng ngân sách `K = 20`.

3. **Tài liệu kỹ thuật đã tham khảo và lý do chọn phương pháp:**
   - **Lin et al. (CVPR 2017) — Feature Pyramid Networks for Object Detection (FPN) & Torchvision Faster R-CNN ResNet50-FPN v2 `[R26]`:** Kiến trúc FPN giữ bản đồ đặc trưng độ phân giải cao kết hợp ngữ nghĩa sâu, giúp giữ khả năng phát hiện vật thể nhỏ (`h < 64 px`) nơi bộ dò một giai đoạn độ phân giải thấp `320 × 320` (SSDlite320) bị mất tín hiệu. Trên bài toán thực tế, `FasterRCNN_ResNet50_FPN_V2` đóng vai trò *teacher/second-opinion* khi khai thác kho ảnh chưa nhãn trên máy chủ offline.
   - **Akyon et al. (ICIP 2022) — Slicing Aided Hyper Inference (SAHI):** Chia ảnh thành các ô lưới chồng lấn (2×2 chồng 20%) đưa qua chính `SSDlite320` giúp tăng độ phân giải hiệu dụng của người nhỏ gấp ~1,67× mà không cần huấn luyện lại hay dùng mô hình nặng khác.
   - **Wang & Zhao (CVPR 2025) — Uncertainty Meets Diversity `[R03]` & FiftyOne Similarity Search `[R10]`:** Gợi ý kết hợp tín hiệu bất định (dự đoán tin cậy thấp `0,05–0,30` của SSDlite320), truy vấn embedding gần ảnh lỗi mẫu (ResNet18 `[R27]` cosine max-sim, Slide 16 & 58), và bộ lọc đa dạng (tránh chọn các ảnh quá giống nhau trong ngân sách nhỏ).
   - **Công thức điểm xếp hạng đã chốt trước khi mở nhãn `pool`:**
     $$S_{\text{hybrid}}(x) = 0{,}50 \cdot S_{\text{fpn}}(x) + 0{,}25 \cdot S_{\text{sahi}}(x) + 0{,}15 \cdot S_{\text{unc}}(x) + 0{,}10 \cdot \max(0, S_{\text{emb}}(x))$$
     sau đó chọn top `K = 20` theo thứ tự giảm dần có kiểm tra đa dạng (`cosine < 0,92` và `dHash Hamming > 6`).

---

### Dữ liệu và quyền sử dụng

1. **Nguồn dữ liệu & lý do chọn:**
   - Sử dụng lại tập ảnh công khai **COCO 2017 Validation** đã tải hợp lệ từ buổi học trước (`DAY10/data_source/` gồm `coco_panoptic250_calib` 50 ảnh và `coco_panoptic250` 250 ảnh; nhãn gốc từ `instances_val2017.json`, `cache/annotations_trainval2017.zip`).
   - Toàn bộ ảnh đều được thu công khai từ Flickr; nhóm **không tự thu dữ liệu người tham gia** nên không phát sinh hồ sơ đồng ý cá nhân (nhưng vẫn tuân thủ nguyên tắc không gửi ảnh lên dịch vụ AI bên ngoài chưa phê duyệt, Slide 18).

2. **Kiểm tra giấy phép từng ảnh và loại trừ rủi ro pháp lý (`data_manifest.csv`):**
   - Nhãn gốc COCO 2017 dùng giấy phép **CC BY 4.0** `[R19]`. Tuy nhiên, **từng ảnh COCO có giấy phép Flickr khác nhau** (Slide 29–30 `[R20]`).
   - Vì bài nộp có vẽ khung bao minh họa trực quan lên ảnh (tạo bản phái sinh), nhóm kiểm tra trường `license` của từng ảnh và **chặn toàn bộ 100 ảnh mang điều khoản NoDerivs (ND)** (`role=excluded`, `rights_status=blocked`, `share_allowed=no`):
     - `CC BY-NC-ND 2.0`: **81 ảnh** (loại).
     - `CC BY-ND 2.0`: **19 ảnh** (loại).
   - **200 ảnh hợp lệ còn lại** (`rights_status=allowed`, `approved_use=lab`, `share_allowed=yes`, phục vụ mục đích học tập/lab phi thương mại):
     - **`dev` (31 ảnh từ `coco_panoptic250_calib`):** 9 `CC BY 2.0`, 10 `CC BY-NC 2.0`, 12 `CC BY-NC-SA 2.0`.
     - **`pool` (169 ảnh từ `coco_panoptic250`):** 43 `CC BY 2.0`, 29 `CC BY-NC 2.0`, 74 `CC BY-NC-SA 2.0`, 23 `CC BY-SA 2.0`.
     - *(Lưu ý thương mại: Nếu triển khai sản phẩm thương mại ngoài phạm vi lab, cần tiếp tục loại các ảnh `NC` và chỉ giữ 75 ảnh `CC BY` / `CC BY-SA`.)*
   - **Quyền sử dụng mô hình:** Cả 3 mô hình Torchvision (`ssdlite320_mobilenet_v3_large`, `fasterrcnn_resnet50_fpn_v2`, `resnet18`) và bộ thư viện PyTorch/Torchvision đều phát hành theo giấy phép **BSD-3-Clause**.

3. **Cách chia tập, chống rò rỉ dữ liệu & kiểm tra trùng lặp:**
   - **Tách tập tuyệt đối:** `dev` (31 ảnh, 9 ảnh hạt giống lỗi) dùng để xác định lát cắt lỗi và làm kho ảnh mẫu; `pool` (169 ảnh) đóng vai trò kho **chưa gán nhãn**. Trong [src/run_poc.py](src/run_poc.py), hàm `select_pool_candidates()` **không nhận** tham số nhãn gốc; nhãn `pool` từ `instances_val2017.json` chỉ được nạp ở hàm `evaluate_and_export()` sau khi danh sách `baseline` và `proposed` đã khóa.
   - **Kiểm tra trùng lặp:** Đạt **0 cặp trùng chính xác SHA-256** và **0 cặp gần trùng dHash** (`8×8`, Hamming `<= 6`) trên toàn bộ 200 ảnh `dev + pool`. Độ tương đồng cosine ResNet18 lớn nhất giữa `dev` và `pool` là **0,8680**, xác nhận không có rò rỉ khung hình trùng lặp giữa hai tập.

4. **Giới hạn của bộ dữ liệu:**
   - COCO val2017 là ảnh đời sống đa ngữ cảnh (công viên, bãi biển, sân thể thao, đường phố), **có khoảng cách miền (domain gap)** so với camera hành trình ô tô thực tế (Slide 37). Số lượng ảnh kho `pool` (`169` ảnh) phù hợp quy mô PoC lab nhưng không thay thế cho bước nghiệm thu trên dữ liệu thực tế của dự án.

---

### Cài đặt và chạy lại

1. **Môi trường & phiên bản thư viện ([requirements.txt](requirements.txt)):**
   - Hệ điều hành: macOS (`x86_64`, 12 CPU threads; chạy toàn bộ trên CPU để tránh lỗi `torchvision::nms` chưa hỗ trợ trên MPS ở PyTorch 2.2.2).
   - Python `3.11.18`, `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4`, `pillow==13.0.0`, `matplotlib==3.11.2`.

2. **Lệnh cài đặt & chạy lại đầy đủ:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install -r requirements.txt

   # Chạy lại từ cache (mất ~8 giây, tái tạo toàn bộ CSV, biểu đồ, ảnh overlay)
   python3 src/run_poc.py

   # Hoặc chạy lại toàn bộ inference từ đầu không dùng cache (~14 phút trên CPU, tự tải weight nếu chưa có)
   python3 src/run_poc.py --no-cache

   # Kiểm tra tính toàn vẹn của bài nộp (0 lỗi)
   python3 src/validate_submission.py
   ```

3. **Bước chạy nhanh khi demo trực tiếp (`< 3 giây`, hỗ trợ cả Windows & máy không có thư mục ảnh gốc Day 10):**
   ```bash
   python3 src/run_poc.py --demo-step
   ```
   Lệnh này chạy lại toàn bộ Stage 0 (kiểm tra manifest/giấy phép), Stage 2a (phân tích lát cắt `dev`), Stage 2b (xếp hạng không nhãn trên `pool`), và Stage 3 (đối chiếu nhãn sau khi khóa danh sách) từ `outputs/inference_cache.json`. Trên máy Windows hoặc máy không có thư mục `DAY10/data_source` cục bộ, lệnh tự động chuyển sang chế độ offline replay từ `data_manifest.csv` và `outputs/inference_cache.json` (hoặc gọi tường minh `python src/run_poc.py --offline-demo`).

4. **Kiểm toán quản trị dữ liệu & chạy unit tests (Windows PowerShell / macOS / Linux):**
   ```bash
   python src/audit_data_governance.py
   python src/validate_submission.py
   python -m unittest discover -s tests -v
   ```

5. **Kiểm định độc lập Ablation, 100-seed & tính di động Notebook (chạy thuần thư viện chuẩn Python với `--no-plot`, hoặc kèm `matplotlib` để xuất biểu đồ):**
   ```bash
   python3 src/analyze_ablation_stats.py --no-plot
   python3 -m unittest tests/test_ablation_stats.py -v
   ```

6. **Kiểm định độ nhạy `h < 32 px`, 7 ảnh overlay & phân tích lỗi FP/FN (`IoA / inside_ratio`):**
   ```bash
   python3 src/analyze_error_sensitivity.py --no-plot
   python3 -m unittest tests/test_error_sensitivity.py -v
   ```

---

### Đối chứng và kết quả

1. **Kết quả chính tại ngân sách `K = 20` trên kho `pool` (`N = 169` ảnh, 35 ảnh có lỗi mục tiêu = `20,71%`):**

| Phương pháp | K | Số ảnh trúng (`verified=true`) | Tỷ lệ trúng (Precision@20) | Chênh lệch so với Baseline | Nguồn bằng chứng |
|---|---:|---:|---:|---:|---|
| **Baseline: Lấy mẫu ngẫu nhiên (`seed=16`)** | 20 | **5 / 20** | **25,0%** | — | [evidence/selected.csv](evidence/selected.csv) |
| **Baseline phân phối 100 seed (`seed=0..99`)** | 20 | **4,16 ± 1,79 / 20** (min 0, max 9) | **20,8%** | — | [evidence/multi_seed_baseline.csv](evidence/multi_seed_baseline.csv) |
| **Proposed: Hybrid + Diversity Guard** | 20 | **18 / 20** | **90,0%** | **+65,0 điểm % (gấp 3,60×)** | [evidence/selected.csv](evidence/selected.csv) |

- **Độ ý nghĩa thống kê:** So với phân phối ngẫu nhiên 100 seed (`0..99`), không có seed ngẫu nhiên nào đạt `>= 18/20` (`p_MC = 0,0000`); xác suất siêu bội chính xác để bốc ngẫu nhiên được `>= 18/20` ảnh lỗi từ kho 35/169 là **`p = 8,896 × 10⁻¹³`**.
- **Giao thoa (`overlap`):** Có 3 ảnh xuất hiện ở cả danh sách `baseline` và `proposed` (`coco-000000008844`, `coco-000000017627`, `coco-000000018491`); cả 3 đều nhất quán `verified=true`.
- **Kiểm tra độ nhạy ngưỡng chiều cao (`h < 32 px`):** Nếu siết chặt người nhỏ xuống `h < 32 px` (tỷ lệ nền `26/169 = 15,38%`), `baseline` chỉ tìm được **1/20 (5,0%)** còn `proposed` tìm được **16/20 (80,0%)**, chênh lệch **+75,0 điểm phần trăm**.

2. ***(+15đ Thử thách bổ sung)* So sánh đa phương pháp & Ablation theo thành phần ([evidence/ablation_methods.csv](evidence/ablation_methods.csv)):**

| Mã phương pháp | Chiến lược | P@10 | P@15 | P@20 (Trúng/20) | P@30 | Pool AP | Pool AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_seed16` | Lấy mẫu ngẫu nhiên (`seed=16`) | 20,0% | 26,7% | **25,0% (5/20)** | — | 0,2071 | 0,5000 |
| `M1_resnet18_emb_sim` | ResNet18 Embedding Similarity | 30,0% | 20,0% | **30,0% (6/20)** | 33,3% | 0,3359 | 0,7166 |
| `M2_low_conf_small` | Low-Conf Small Person (`0,05–0,30`) | 80,0% | 80,0% | **75,0% (15/20)** | 56,7% | 0,6453 | 0,8820 |
| `M3_sahi_tiled` | SAHI 2×2 Tiled SSDlite320 | 70,0% | 66,7% | **70,0% (14/20)** | 60,0% | 0,5055 | 0,7012 |
| `M4_fpn_disagreement` | Faster R-CNN ResNet50-FPN v2 | 100,0% | 100,0% | **100,0% (20/20)** | 80,0% | 0,9224 | 0,9763 |
| `Ablation_no_FPN` | Hybrid bỏ FPN (`SAHI+Unc+Emb`) | 80,0% | 80,0% | **75,0% (15/20)** | 63,3% | 0,6516 | 0,8800 |
| `Ablation_no_SAHI` | Hybrid bỏ SAHI | 100,0% | 100,0% | **85,0% (17/20)** | 86,7% | 0,9042 | 0,9744 |
| `Ablation_no_Unc` | Hybrid bỏ Low-Conf | 90,0% | 93,3% | **85,0% (17/20)** | 80,0% | 0,8364 | 0,9680 |
| `Ablation_no_Emb` | Hybrid bỏ EmbSim | 90,0% | 93,3% | **90,0% (18/20)** | 83,3% | 0,8646 | 0,9684 |
| `Ablation_no_Div` | Hybrid bỏ Diversity Guard | 90,0% | 93,3% | **90,0% (18/20)** | 83,3% | 0,8635 | 0,9684 |
| `proposed` | **Hybrid (FPN+SAHI+Unc+Emb) + Div** | 90,0% | 93,3% | **90,0% (18/20)** | **83,3%** | **0,8635** | **0,9684** |

![Method comparison and Precision@K](evidence/charts/method_comparison.png)

![Ablation and 100-seed statistical analysis](evidence/charts/ablation_stats_analysis.png)

> **Nhận xét trung thực từ Ablation:** Trong kho 169 ảnh COCO này, `M4_fpn_disagreement` đơn lẻ đạt **20/20 (100%)** tại `K = 20` và `AP = 0,9224`, cao hơn `proposed` (`18/20 = 90%`, `AP = 0,8635`) vì các trọng số `0,25·SAHI + 0,15·Unc + 0,10·Emb` đã đẩy 2 ca false positive của SAHI/Low-Conf vào top-20; nhóm giữ nguyên công thức đã chốt trên `dev` để tuân thủ nguyên tắc *zero-leakage* (Slide 51). Ngược lại, tại `K = 30`, `proposed` đạt **25/30 (83,3%)** vượt `M4` (**24/30 = 80,0%**), và khi không có mô hình nặng FPN (`Ablation_no_FPN`: chỉ dùng chính SSDlite320 qua SAHI + Low-Conf + EmbSim), hệ thống vẫn đạt **15/20 (75,0%)**, gấp 3× so với ngẫu nhiên!
>
> **Về `Ablation_no_Div` (`diversity_skipped = 0`):** Trên toàn bộ `14.196` cặp nội bộ kho `pool` (các ảnh Flickr độc lập), cặp gần nhau nhất chỉ có ResNet18 cosine `0,8531 < 0,92` (và tối đa `0,8531` trong top-20 `proposed`), nên bộ lọc đa dạng chưa phải loại bỏ mẫu nào trên bộ COCO này. Tuy nhiên, cơ chế này vẫn đóng vai trò hàng rào bảo vệ (*guardrail*) bắt buộc khi triển khai trên luồng video/camera hành trình thực tế có nhiều khung hình liên tiếp (Slide 24). Về mặt thống kê tại `K = 20`, khoảng tin cậy **Wilson 95%** của `proposed` là **`[69,90%, 97,21%]`** tách biệt hoàn toàn với `baseline` **`[11,19%, 46,87%]`** (kiểm định Fisher một phía `p = 3,430 × 10⁻⁵`).

---

### Phân tích lỗi và bước tiếp theo

1. **Minh họa trực quan các ca trúng (`verified=true`):**
   - **Ca trúng #1 — `coco-000000014439` (rank 3, `hybrid=0,847`, `CC BY 2.0`, 8 người nhỏ bị bỏ sót):** SSDlite320 phát hiện được 4 người lớn thả diều ở tiền cảnh nhưng bỏ sót toàn bộ 8 người đứng xa trên bãi cỏ (`14,1–56,3 px`). Cả FPN (`0,998`) và SAHI (`0,554`) cùng bắt được nhóm người xa này.
     ![Proposed Hit 1](evidence/overlays/proposed_hit_1_coco-000000014439.png)
   - **Ca trúng #2 — `coco-000000007511` (rank 5, `hybrid=0,806`, `CC BY-SA 2.0`, 12 người nhỏ bị bỏ sót):** Người chơi diều đứng sát camera (`SSD 1,00`) chiếm hết sự chú ý, còn 12 người dọc bờ biển phía xa (`8,0–32,4 px`) bị SSDlite320 bỏ sót hoàn toàn.
     ![Proposed Hit 2](evidence/overlays/proposed_hit_2_coco-000000007511.png)
   - **Ca trúng #3 — `coco-000000018491` (rank 8, `hybrid=0,785`, `CC BY-SA 2.0`, 1 người nhỏ `58,2 px` bị bỏ sót):** Khán giả ngồi ở góc trên bên trái sân bóng chày bị hàng rào và người phía trước che khuất một phần (`h=58 px`), bị SSDlite320 bỏ sót nhưng FPN phát hiện ở `0,944`.
     ![Proposed Hit 3](evidence/overlays/proposed_hit_3_coco-000000018491.png)

2. **Phân tích các ca thất bại và ca đối chứng (`verified=false` & FN ngoài top-20):**
   - **Ca báo sai #1 — `coco-000000013291` (rank 7, `hybrid=0,793`, `fpn=0,900`, `sahi=0,985`, `CC BY 2.0`):** Toàn bộ 4 người chơi đĩa đều có kích thước lớn và đã được SSDlite320 phát hiện. Tuy nhiên cả FPN và SAHI đều tạo ra các hộp nhỏ giả (ví dụ mảnh cánh tay/phần cắt rìa trái của người mặc áo xanh không khớp `IoU >= 0,50` với hộp toàn thân của SSDlite320), khiến bộ xếp hạng lầm tưởng đó là một người nhỏ bị bỏ sót.
     ![Proposed False Alarm 1](evidence/overlays/proposed_fp_1_coco-000000013291.png)
   - **Ca báo sai #2 — `coco-000000005001` (rank 16, `hybrid=0,694`, `fpn=0,932`, `CC BY 2.0`):** Đây là một phát hiện thú vị về **lỗi thiếu nhãn trong chính dữ liệu gốc COCO**: ở phía sau lễ cắt băng khánh thành có những khuôn mặt/đầu người thật nhỏ bị che khuất một phần mà FPN phát hiện được (`FPN 0,93`, `FPN 0,27`), nhưng nhãn gốc COCO không gán box cho các đầu người nhỏ này nên quy tắc tự động ghi `verified=false`. Thực tế `n_gt_person = 13` trên ảnh này phản ánh quy ước của COCO khi giới hạn số lượng box cá thể (`iscrowd=0`) và gộp đám đông dày đặc phía sau vào vùng `iscrowd=1`.
     ![Proposed False Alarm 2](evidence/overlays/proposed_fp_2_coco-000000005001.png)
   - **Ca đối chứng Baseline trượt — `coco-000000017029` (baseline rank 5, `hybrid=0,060`, `CC BY 2.0`):** Ảnh chỉ có chó bắt đĩa và ô tô, không có người (`n_gt_person=0`), cho thấy vì sao lấy mẫu ngẫu nhiên tiêu tốn 75% ngân sách gán nhãn (`15/20`) vào các ảnh không có lỗi mục tiêu.
     ![Baseline Miss 1](evidence/overlays/baseline_miss_1_coco-000000017029.png)
   - **Ca bỏ sót ngoài top-20 — `coco-000000001000` (`hybrid=0,584`, `fpn=0,893`, `sahi=0,000`, `CC BY 2.0`, 2 người nhỏ bị bỏ sót):** Hai người ở hàng sau đội tennis (`h=41 px`, `46 px`) bị che khuất bởi các em nhỏ phía trước; SAHI 2×2 cho điểm `0,0` do đường cắt tile đi qua hoặc vẫn còn các em phía trước che khuất, kéo điểm hybrid xuống dưới ngưỡng top-20.
     ![Pool Missed FN 1](evidence/overlays/pool_missed_fn_1_coco-000000001000.png)

3. **Giới hạn hiện tại & tuyên bố phạm vi trung thực:**
   - **Không suy rộng sang hiệu năng sau huấn luyện (Slide 51):** PoC này mới chứng minh **khả năng khai thác đúng ảnh chứa lỗi (`90%` vs `25%`)**, **không** tuyên bố recall của mô hình SSDlite320 đã tăng sau khi huấn luyện lại vì chưa chạy vòng fine-tune + đo lại trên tập `test` độc lập.
   - **Giới hạn của tín hiệu Embedding (`M1 = 30%`):** Embedding toàn ảnh bằng ResNet18 bị chi phối bởi bối cảnh chung (bãi cỏ, đường phố) nên khó nhận ra sự hiện diện của một người `15–40 px` ở góc ảnh; thực tế `Ablation_no_Emb` vẫn giữ nguyên `18/20 (90%)`.
   - **Hộp con trùng lên hộp cha:** Khi teacher FPN chỉ phát hiện một phần cơ thể (đầu/tay) nằm bên trong hộp người lớn của SSDlite320, `IoU < 0,50` khiến bộ chấm điểm tưởng là người nhỏ độc lập (như `coco-000000013291`).

4. **Bước tiếp theo (Actionable Next Steps):**
   - Bổ sung quy tắc **IoA (Intersection over Area của box nhỏ với box lớn đã phát hiện)** hoặc ngưỡng chứa trong (`inside_ratio < 0,80`) để loại các mảnh cắt một phần cơ thể như `coco-000000013291` trước khi xếp hạng. Kiểm định thực nghiệm trong [src/analyze_error_sensitivity.py](src/analyze_error_sensitivity.py) xác nhận ngưỡng `IoA >= 0,80` kéo `s_sahi` của `coco-000000013291` từ `0,9848 -> 0,0000` và `s_hybrid` từ `0,7935 -> 0,5473` (tự động loại khỏi top-20), trong khi giữ nguyên `s_fpn = 0,9324` của `coco-000000005001`.
   - Gửi 20 ảnh đã chọn (hoặc top-30) sang quy trình gán nhãn/kiểm tra rà soát lại các ca thiếu nhãn gốc như `coco-000000005001`.
   - Sau khi gán nhãn bổ sung, huấn luyện lại SSDlite320 (kèm giữ đủ mẫu thông thường, Slide 26) và đánh giá lại trên tập `test` độc lập tách theo cảnh/chuyến xe, đặc biệt trên dữ liệu camera hành trình thực tế của dự án.

   ![Height sensitivity and top-20 FP/FN diagnosis](evidence/charts/error_sensitivity_analysis.png)

---

### Demo và đóng góp

1. **Phân công & đóng góp của 4 thành viên nhóm `NHOMVINT023`:**

| Thành viên | Mã học viên | Phần phụ trách chính | Phần hiểu & giải thích khi demo |
|---|---|---|---|
| **Võ Tiến Phát** | `2A202603130` | Triển khai code PoC (`src/run_poc.py`), script kiểm thử (`src/validate_submission.py`), chạy thực nghiệm & đóng gói notebook (`notebooks/day16_trackA_poc.ipynb`). | Chạy `python3 src/run_poc.py --demo-step`, giải thích quy trình tách nhãn chống rò rỉ và ca báo sai do hộp con `coco-000000013291`. |
| **Nguyễn Khánh Tùng** | `2A202603144` | Nghiên cứu tài liệu kỹ thuật (FPN, SAHI, Uncertainty+Diversity `[R03]`), thiết kế giả thuyết, đối chứng & thử thách bổ sung ablation + 100-seed (`evidence/ablation_methods.csv`); viết [src/analyze_ablation_stats.py](src/analyze_ablation_stats.py), [tests/test_ablation_stats.py](tests/test_ablation_stats.py), biểu đồ [ablation_stats_analysis.png](evidence/charts/ablation_stats_analysis.png), sửa lỗi đường dẫn chạy đa nền tảng của [notebooks/day16_trackA_poc.ipynb](notebooks/day16_trackA_poc.ipynb) & tài liệu [DEMO_GUIDE_NGUYEN_KHANH_TUNG.md](docs/DEMO_GUIDE_NGUYEN_KHANH_TUNG.md). | Chạy `python3 src/analyze_ablation_stats.py --no-plot` & `unittest`, giải thích đóng góp biên qua bảng Ablation (`M1–M4`, 5 phép loại bỏ), vì sao `diversity_skipped=0`, khoảng tin cậy Wilson 95%, kiểm định Fisher & Hypergeometric p-value. |
| **Đinh Thành Vinh** | `2A202603044` | Quản trị dữ liệu (`rights_checked_by=DinhThanhVinh`), kiểm tra giấy phép từng ảnh COCO/Flickr, lọc loại 100 ảnh ND, viết [src/audit_data_governance.py](src/audit_data_governance.py), [tests/test_data_governance.py](tests/test_data_governance.py), biểu đồ [data_governance_audit.png](evidence/charts/data_governance_audit.png), hỗ trợ chạy `--demo-step` offline trên Windows & chuẩn bị tài liệu demo. | Chạy `python src/audit_data_governance.py` & `unittest`, giải thích phân loại giấy phép (`75` thương mại BY/SA, `125` NC lab-only, `100` ND bị chặn), `0` trùng lặp SHA-256/dHash và phân bố cosine chéo tập (`5.239` cặp, max `0,8680 < 0,92`). |
| **Phạm Đức Thọ** | `2A202603182` | Kiểm chứng bằng mắt trên 7 ảnh overlay, phân tích ca lỗi FP/FN, kiểm tra độ nhạy `h < 32 px`, viết [src/analyze_error_sensitivity.py](src/analyze_error_sensitivity.py), [tests/test_error_sensitivity.py](tests/test_error_sensitivity.py), biểu đồ [error_sensitivity_analysis.png](evidence/charts/error_sensitivity_analysis.png), tài liệu [DEMO_GUIDE_PHAM_DUC_THO.md](docs/DEMO_GUIDE_PHAM_DUC_THO.md) và hoàn thiện báo cáo `README.md`. | Chạy `python src/analyze_error_sensitivity.py --no-plot` & `unittest`, trình bày trực quan 3 ca trúng, giải thích ca hộp con `coco-000000013291` (kiểm chứng lọc `IoA >= 0,80`), ca thiếu nhãn gốc `coco-000000005001`, độ nhạy `h < 32 px` (`16/20` vs `1/20`) cùng các bước tiếp theo. |

2. **Thử thách bổ sung (+15 điểm) đã hoàn thành:**
   - So sánh 5 phương pháp (`baseline_seed16`, `M1`–`M4`, `proposed`) và 5 cấu hình ablation loại bỏ từng thành phần qua 4 mức ngân sách `K ∈ {10, 15, 20, 30}` + toàn kho AP/AUROC trong [evidence/ablation_methods.csv](evidence/ablation_methods.csv).
   - Chạy lại đối chứng ngẫu nhiên **100 seed (`0..99`)** kèm kiểm định Monte Carlo & phân phối siêu bội trong [evidence/multi_seed_baseline.csv](evidence/multi_seed_baseline.csv).
   - Kiểm tra độ nhạy định nghĩa lỗi tại `h < 32 px` trong [outputs/summary.json](outputs/summary.json).

3. **Tài liệu tham khảo:**
   - `[R03]` Wang & Zhao, CVPR 2025 — *Uncertainty Meets Diversity*.
   - `[R10]` FiftyOne — *Similarity Search* (`docs.voxel51.com`).
   - `[R19]` COCO — *Terms of Use & Annotations CC BY 4.0* (`cocodataset.org`).
   - `[R20]` Creative Commons — *FAQ* (`creativecommons.org`).
   - `[R26]` Torchvision — *SSDLite320 & Faster R-CNN ResNet50-FPN v2* (`docs.pytorch.org`).
   - `[R27]` Torchvision — *ResNet18* (`docs.pytorch.org`).
   - Lin et al., CVPR 2017 — *Feature Pyramid Networks for Object Detection*.
   - Akyon et al., ICIP 2022 — *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)*.
