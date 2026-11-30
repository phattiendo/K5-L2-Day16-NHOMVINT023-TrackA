# Hướng dẫn Demo & Phản biện (Q&A) — Phạm Đức Thọ (`2A202603182`)

> **Nhóm:** `NHOMVINT023` | **Đề:** Day 16 · Đề A (Khai thác lỗi bỏ sót người nhỏ `h < 64 px`)  
> **Vai trò phụ trách:** Kiểm chứng trực quan 7 ảnh overlay, Phân tích ca lỗi FP/FN & kiểm định cơ chế lọc hộp con (`IoA / inside_ratio`), Kiểm tra độ nhạy chiều cao (`h < 32 px`) & Hoàn thiện báo cáo `README.md`.

---

## 1. Checklist chạy Live Demo (`< 3 giây`, Windows / macOS / Linux)

Mở PowerShell tại thư mục gốc repo `K5-L2-Day16-NHOMVINT023-TrackA` và chạy lần lượt các lệnh sau:

1. **Chạy kiểm định phân tích lỗi, 7 ảnh overlay & độ nhạy `h < 32 px` (chạy thuần thư viện chuẩn Python với `--no-plot`, hoặc bỏ `--no-plot` khi có `matplotlib` để xuất lại biểu đồ):**
   ```powershell
   python src/analyze_error_sensitivity.py --no-plot
   # Hoặc kèm vẽ lại biểu đồ 2 panel (nếu Python có matplotlib):
   python src/analyze_error_sensitivity.py
   ```
   - **Ý nghĩa:**
     - Quét độ nhạy chiều cao `h < {16, 24, 32, 48, 64} px` trực tiếp từ `evidence/verification_details.csv` và đối chiếu khớp với `outputs/summary.json`.
     - Kiểm tra đủ **7/7 ảnh overlay** trong `evidence/overlays/` (toàn vẹn PNG, thuộc `role=pool`, giấy phép non-ND `CC BY 2.0` / `CC BY-SA 2.0`, khớp `selected.csv`).
     - Chẩn đoán định lượng 2 ca báo sai (`FP #1 coco-000000013291` & `FP #2 coco-000000005001`) bằng bộ lọc `IoA / inside_ratio >= 0,80` trực tiếp trên `outputs/inference_cache.json`.
   - **Kết quả kỳ vọng:** `[PASS] ERROR & SENSITIVITY AUDIT PASSED (0 errors).`

2. **Chạy demo tái lập PoC offline:**
   ```powershell
   python src/run_poc.py --demo-step
   ```

3. **Kiểm tra toàn vẹn hồ sơ bài nộp:**
   ```powershell
   python src/validate_submission.py
   ```
   - **Kết quả kỳ vọng:** `[PASS] ALL CHECKS PASSED: manifest=300 (dev=31, pool=169, excluded=100), selected=(20 baseline + 20 proposed), overlays=7`

4. **Chạy bộ unit test phần Phân tích lỗi & Độ nhạy (thuần thư viện chuẩn Python):**
   ```powershell
   python -m unittest tests/test_error_sensitivity.py -v
   ```
   - **Kết quả kỳ vọng:** `Ran 6 tests ... OK`

---

## 2. Kịch bản trình bày 2 phút (Phần của Phạm Đức Thọ)

> *"Chào thầy/cô và các bạn, em là Phạm Đức Thọ (`2A202603182`), phụ trách phần **Kiểm chứng bằng mắt trên 7 ảnh overlay, phân tích nguyên nhân lỗi FP/FN, kiểm tra độ nhạy `h < 32 px` và đề xuất bước tiếp theo** cho nhóm `NHOMVINT023`."*
>
> 1. **Trình bày trực quan 3 ca trúng (`proposed`, `verified=true`):**
>    - **`coco-000000014439` (rank 3, `hybrid=0,847`):** SSDlite320 bắt tốt 4 người lớn thả diều ở tiền cảnh nhưng bỏ sót toàn bộ **8 người đứng xa** (`14,1–56,3 px`). Cả FPN (`0,998`) và SAHI (`0,554`) đều phát hiện ra.
>    - **`coco-000000007511` (rank 5, `hybrid=0,806`):** Người chơi diều sát camera (`SSD 1,00`) khiến **12 người dọc bờ biển phía xa** (`8,0–32,4 px`) bị bỏ sót hoàn toàn.
>    - **`coco-000000018491` (rank 8, `hybrid=0,785`):** Khán giả sân bóng chày (`58,2 px`) bị hàng rào và người phía trước che khuất một phần, được FPN (`0,944`) phát hiện chính xác.
>    - Tính tổng trên top-20, `proposed` gom được **101 cá thể người nhỏ bị bỏ sót** (chiều cao trung vị **`19,2 px`**), gấp **11,2×** so với `baseline` (**9 cá thể**, trung vị **`38,4 px`**).
>
> 2. **Giải thích trung thực 2 ca báo sai (`verified=false`) & 1 ca bỏ sót ngoài top-20:**
>    - **FP #1 — `coco-000000013291` (rank 7, `hybrid=0,793`):** Lỗi **hộp con nằm trong hộp cha**. Khi SAHI 2×2 cắt ngang một người lớn ở rìa tile, hộp cắt có chiều cao `63,97 px < 64 px` và `IoU < 0,50` với hộp toàn thân của SSDlite320 nên bị chấm nhầm `s_sahi = 0,985`. Em đã kiểm định trong `src/analyze_error_sensitivity.py`: nếu thêm bộ lọc **`IoA / inside_ratio >= 0,80`**, điểm SAHI của ảnh này rơi từ **`0,9848 -> 0,0000`** và `s_hybrid` giảm từ **`0,7935 -> 0,5473`**, **tự động loại khỏi top-20** (dưới ngưỡng rank-20 là `0,6343`).
>    - **FP #2 — `coco-000000005001` (rank 16, `hybrid=0,694`):** Đây là **lỗi thiếu nhãn gốc của COCO** chứ không phải mô hình đoán sai. Ảnh dừng ở đúng **13 box cá thể (`n_gt_person=13`)** theo quy ước đám đông COCO (`iscrowd=1`), nên các đầu người nhỏ thật phía sau lễ cắt băng khánh thành không có box GT. Bộ lọc `IoA` giữ nguyên `s_fpn = 0,9324`, chứng minh đây là đối tượng thật nằm ngoài các hộp SSD hiện có — rất giá trị để gửi rà soát nhãn trước khi huấn luyện lại.
>    - **FN ngoài top-20 — `coco-000000001000` (`hybrid=0,584`):** Hai người hàng sau (`41 px`, `46 px`) bị che khuất bởi các em nhỏ phía trước; FPN bắt được (`0,893`) nhưng SAHI trả `0,000`, kéo điểm thấp hơn ngưỡng top-20 đúng `0,050`.
>
> 3. **Kiểm tra độ nhạy `h < 32 px` và bước tiếp theo:**
>    - Khi siết chặt ngưỡng người siêu nhỏ xuống **`h < 32 px`** (tỷ lệ nền `26/169 = 15,38%`), `baseline` tụt xuống chỉ còn **1/20 (5,0%)** còn `proposed` vẫn giữ **16/20 (80,0%)**, chênh lệch tăng lên **+75,0 điểm % (gấp 16×, `p_hypergeom = 1,958 × 10⁻¹²`)**.
>    - **Bước tiếp theo:** (1) Bổ sung bộ lọc `IoA / inside_ratio < 0,80` để loại lỗi hộp con như `13291`; (2) Gửi top-20/30 sang gán nhãn bổ sung & rà soát các ca thiếu nhãn gốc như `5001`; (3) Fine-tune SSDlite320 kèm giữ mẫu thông thường và đánh giá trên tập `test` độc lập (đặc biệt trên dữ liệu camera hành trình thực tế).

---

## 3. Bộ câu hỏi phản biện (Q&A) trọng tâm

**Câu 1: Tại sao `coco-000000005001` có người thật nhỏ phía sau nhưng hệ thống vẫn phải chấm `verified=false`? Sao nhóm không sửa tay thành `true` cho thành 19/20?**  
- *Trả lời:* Để giữ tính **khách quan, tái lập tự động và không thiên vị sau khi mở nhãn** (Slide 51), quy tắc `verification_rule` đã khóa trong `submission.json` quy định chấm tự động bằng nhãn `iscrowd=0` từ `instances_val2017.json`. Nhóm giữ nguyên `verified=false` (18/20 = 90%) trong số liệu chính, đồng thời phân tích rõ nguyên nhân thiếu nhãn gốc trong báo cáo để chứng minh giá trị rà soát dữ liệu thực tế (Slide 33–34).

**Câu 2: Bộ lọc `IoA / inside_ratio >= 0,80` đề xuất cho ca `coco-000000013291` hoạt động thế nào? Có làm tụt các ca trúng thật không?**  
- *Trả lời:* `IoU` chia phần giao cho **hợp** của 2 hộp nên khi 1 hộp nhỏ nằm gọn trong hộp người lớn, `IoU` rất nhỏ (`< 0,50`) khiến bộ xếp hạng tưởng là 2 người khác nhau. Ngược lại, **`IoA` (Intersection over Area của hộp nhỏ)** đo tỷ lệ diện tích hộp nhỏ nằm bên trong hộp SSDlite320 đã phát hiện. Trên `coco-000000013291`, hộp cắt tile của SAHI (`score=0,9848, h=63,97 px`) bị bắt gọn bởi `IoA >= 0,80`, kéo `s_sahi` về `0,0` và kéo `s_hybrid` từ `0,7935` xuống `0,5473` (ra khỏi top-20), trong khi đa số các ca trúng thật (người đứng xa tách biệt khỏi hộp lớn) có `IoA ≈ 0` nên không bị ảnh hưởng.

**Câu 3: Ý nghĩa của phép kiểm tra độ nhạy `h < 32 px` là gì?**  
- *Trả lời:* Phép kiểm tra độ nhạy xác minh rằng ưu thế của phương pháp không phụ thuộc vào việc "chọn khéo" ngưỡng `64 px`. Khi siết khó hơn xuống `h < 32 px` (tương đương `< 16 px` ở đầu vào `320 × 320` của SSDlite320), lấy mẫu ngẫu nhiên gần như thất bại (`1/20 = 5%`), còn `proposed` vẫn đạt `16/20 = 80%` (`+75 điểm %`, `p = 1,958 × 10⁻¹²`), chứng tỏ bộ xếp hạng đặc biệt mạnh ở nhóm người rất xa/rất nhỏ.

**Câu 4: Tại sao `coco-000000001000` (FN ngoài top-20) có `s_fpn = 0,893` khá cao mà vẫn trượt top-20?**  
- *Trả lời:* Vì công thức Hybrid chốt trước có trọng số `0,50·FPN + 0,25·SAHI + 0,15·Unc + 0,10·Emb`. Ở ảnh này, 2 người nhỏ đứng sau bị che khuất nặng và rơi gần đường cắt tile 2×2 khiến `s_sahi = 0,0`, làm `s_hybrid = 0,5840`, kém ngưỡng rank-20 (`0,6343`) đúng `0,0503`. Đây là sự đánh đổi đã được ghi nhận rõ khi dùng tổ hợp đa tín hiệu thay vì chỉ phụ thuộc duy nhất vào một teacher.

**Câu 5: Kiểm chứng 7 ảnh overlay có đảm bảo không vi phạm bản quyền khi vẽ khung bao không?**  
- *Trả lời:* Có. Script `src/analyze_error_sensitivity.py` tự động kiểm tra toàn bộ 7 file PNG trong `evidence/overlays/`: cả 7 ảnh đều thuộc `role=pool`, `rights_status=allowed`, không chứa điều khoản NoDerivs (`5` ảnh `CC BY 2.0` và `2` ảnh `CC BY-SA 2.0`) và có ghi công nguồn + giấy phép ngay trên ảnh.

---

## 4. Hướng dẫn Commit & Tạo Pull Request dưới tên Phạm Đức Thọ

### Bước 1: Tạo nhánh riêng & cấu hình Git
```powershell
cd "e:\New folder (22)\K5-L2-Day16-NHOMVINT023-TrackA"
git checkout -b feat/pham-duc-tho-error-sensitivity
git config user.name "Pham Duc Tho"
git config user.email "<email-github-cua-ban>"
```

### Bước 2: Add & Commit các file đóng góp của bạn
```powershell
git status
git add src/analyze_error_sensitivity.py tests/test_error_sensitivity.py evidence/error_sensitivity_audit.json evidence/charts/error_sensitivity_analysis.png docs/DEMO_GUIDE_PHAM_DUC_THO.md README.md
git commit -m "feat(error-analysis): add h<32px sensitivity audit, 7-overlay & FP/FN IoA diagnostics, unit tests, and demo guide (Pham Duc Tho)"
```

### Bước 3: Push nhánh & mở Pull Request vào repo nhóm
```powershell
git push -u origin feat/pham-duc-tho-error-sensitivity
```
Sau đó mở link GitHub hiện ra trên terminal để tạo **Pull Request** từ `feat/pham-duc-tho-error-sensitivity` -> `main`.
