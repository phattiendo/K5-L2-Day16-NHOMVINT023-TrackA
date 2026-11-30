# Hướng dẫn Demo & Phản biện (Q&A) — Đinh Thành Vinh (`2A202603044`)

> **Nhóm:** `NHOMVINT023` | **Đề:** Day 16 · Đề A (Khai thác lỗi bỏ sót người nhỏ `h < 64 px`)  
> **Vai trò phụ trách:** Quản trị dữ liệu (*Data Governance*), Kiểm duyệt giấy phép COCO/Flickr, Chống rò rỉ dữ liệu & Kiểm thử tự động.

---

## 1. Checklist chạy Live Demo trên Windows (`< 5 giây`)

Mở PowerShell tại thư mục gốc repo `K5-L2-Day16-NHOMVINT023-TrackA` và chạy lần lượt 4 lệnh sau:

1. **Chạy kiểm toán quản trị dữ liệu độc lập (xuất JSON & biểu đồ 2 panel):**
   ```powershell
   python src/audit_data_governance.py
   ```
   - **Ý nghĩa:** Kiểm tra toàn bộ `data_manifest.csv` (`300` dòng, `rights_checked_by=DinhThanhVinh`), xác nhận `100/100` ảnh NoDerivs (ND) bị chặn, kiểm tra phân bố cosine ResNet18 trên **5.239 cặp chéo tập (`dev × pool`)** và **14.196 cặp nội bộ `pool`**, xác nhận `0` rò rỉ vào `inference_cache.json` / `selected.csv` / `overlays/`, và tái lập xếp hạng không nhãn khớp **20/20** với `evidence/selected.csv`.
   - **Kết quả kỳ vọng:** `[PASS] DATA GOVERNANCE AUDIT PASSED (0 errors).`

2. **Chạy demo tái lập PoC trên Windows (không cần thư mục Day 10 của Phát):**
   ```powershell
   python src/run_poc.py --demo-step
   ```
   - **Ý nghĩa:** Tự động chuyển sang chế độ *offline demo replay* trên Windows từ `data_manifest.csv` và `outputs/inference_cache.json` (không ghi đè file kết quả đã chốt), tái lập danh sách `baseline` (`5/20 = 25,0%`) và `proposed` (`18/20 = 90,0%`, `+65,0 điểm %`, `3,60×`, `p_hypergeom = 8,896e-13`).

3. **Kiểm tra toàn vẹn hồ sơ bài nộp:**
   ```powershell
   python src/validate_submission.py
   ```
   - **Kết quả kỳ vọng:** `[PASS] ALL CHECKS PASSED: manifest=300 (dev=31, pool=169, excluded=100), selected=(20 baseline + 20 proposed), overlays=7`

4. **Chạy bộ unit test tự động:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
   - **Kết quả kỳ vọng:** `Ran 7 tests ... OK`

---

## 2. Kịch bản trình bày 2 phút (Phần của Đinh Thành Vinh)

> *"Chào thầy/cô và các bạn, em là Đinh Thành Vinh (`2A202603044`), phụ trách phần **Quản trị dữ liệu, kiểm duyệt giấy phép và chống rò rỉ (Data Governance & Anti-Leakage)** cho nhóm `NHOMVINT023`."*
>
> 1. **Về nguồn và lọc giấy phép (`300 -> 100 bị chặn -> 200 hợp lệ`):**
>    - Nhóm tái sử dụng 300 ảnh COCO 2017 Validation từ Day 10 (`50` ảnh calib và `250` ảnh kho). Dù file nhãn `instances_val2017.json` mang giấy phép `CC BY 4.0`, **từng ảnh COCO lại kế thừa giấy phép Flickr riêng**.
>    - Vì bài PoC có vẽ bounding box minh họa lên ảnh để nộp lên GitHub (tạo bản phái sinh — *derivative work*), nhóm bắt buộc loại bỏ toàn bộ **100 ảnh mang điều khoản NoDerivs (ND)**: gồm **81 ảnh `CC BY-NC-ND 2.0`** và **19 ảnh `CC BY-ND 2.0`**, đánh dấu `role=excluded`, `rights_status=blocked`, `share_allowed=no`.
>    - Trong **200 ảnh hợp lệ** (`31 dev`, `169 pool`), có **75 ảnh dùng được cho cả thương mại (`CC BY 2.0`: 52, `CC BY-SA 2.0`: 23)** và **125 ảnh chỉ dùng phi thương mại/lab (`CC BY-NC 2.0`: 39, `CC BY-NC-SA 2.0`: 86)**. Tất cả 7 ảnh overlay nộp minh họa đều chọn trong nhóm `CC BY 2.0` (5 ảnh) và `CC BY-SA 2.0` (2 ảnh) kèm link nguồn & ghi công đầy đủ.
>
> 2. **Về kiểm tra trùng lặp và chống rò rỉ `dev` ↔ `pool`:**
>    - Trên 200 ảnh hoạt động (`31 dev`, `169 pool`), kiểm tra ghi nhận **0 cặp trùng chính xác SHA-256** và **0 cặp gần trùng dHash** (`Hamming <= 6`).
>    - Em viết thêm script độc lập `src/audit_data_governance.py` tính ma trận cosine ResNet18 cho toàn bộ **5.239 cặp `dev × pool`**: trung vị là **`0,5284`**, bách phân vị thứ 95 là **`0,6605`**, và cặp giống nhau nhất là **`coco-000000060102` (dev) ↔ `coco-000000022935` (pool)** với cosine **`0,8680`**, thấp hơn rõ rệt ngưỡng gần trùng **`0,92`** (`0` cặp vượt ngưỡng). Tương tự trong nội bộ `pool` (**14.196 cặp**), cặp cao nhất là **`0,8531`** (`0` cặp `>= 0,92`).
>    - Ngoài ra, `outputs/inference_cache.json` chỉ chứa đúng **200 ID hợp lệ** (`0` ảnh ND), và hàm chọn mẫu `select_pool_candidates()` hoàn toàn không đọc nhãn gốc `pool` trước khi chốt top-20.

---

## 3. Bộ câu hỏi phản biện (Q&A) hay gặp

### A. Câu hỏi về Data Governance & Giấy phép (Trọng tâm của Vinh)

**Câu 1: Tại sao file nhãn COCO là `CC BY 4.0` mà nhóm vẫn phải lọc từng ảnh và loại tới 100 ảnh ND?**  
- *Trả lời:* Giấy phép `CC BY 4.0` của COCO chỉ áp dụng cho **tập nhãn (annotations JSON)**, còn **từng file ảnh JPEG** giữ nguyên giấy phép Flickr của tác giả gốc (`license_id` 1–8). Theo Creative Commons (`[R20]`), giấy phép **ND (NoDerivs)** cho phép chia sẻ nguyên trạng nhưng **không cho phép phân phối bản phái sinh** (như vẽ bounding box / chú thích đè lên ảnh trong `evidence/overlays/`). Do đó nhóm chặn toàn bộ 100 ảnh ND ngay tại Stage 0 và ghi nhận rõ trong `data_manifest.csv`.

**Câu 2: Nếu doanh nghiệp đưa pipeline này vào sản phẩm thương mại thì 200 ảnh trên có dùng hết được không?**  
- *Trả lời:* **Không.** Trong 200 ảnh hợp lệ cho lab, có **125 ảnh mang điều khoản NC (NonCommercial)** (`39 CC BY-NC 2.0` + `86 CC BY-NC-SA 2.0`, gồm `22` ở `dev` và `103` ở `pool`). Nếu thương mại hóa, phải lọc tiếp nhóm NC và chỉ giữ **75 ảnh `CC BY 2.0` (52) + `CC BY-SA 2.0` (23)** (`9` ở `dev`, `66` ở `pool`), đồng thời lưu ý điều khoản *ShareAlike (SA)* nếu tái phân phối dữ liệu phái sinh.

**Câu 3: Làm sao chứng minh nhóm không "nhìn lén" nhãn của kho `pool` (data leakage) khi chọn top-20?**  
- *Trả lời:* Có 3 lớp bảo vệ kiểm chứng được bằng code:
  1. Trong `src/run_poc.py`, hàm `select_pool_candidates(records, cache, dev_seed_embs)` **không nhận tham số `inst`** (tức không có `instances_val2017.json`); nhãn `pool` chỉ được nạp trong `evaluate_and_export()` sau khi đã khóa `baseline_k` và `proposed_k`.
  2. Công thức `S_hybrid` (0.50 FPN + 0.25 SAHI + 0.15 Unc + 0.10 Emb) và tham số (`seed=16`, `K=20`, ngưỡng `0.30/0.50/0.92`) được khóa trước trong `submission.json`.
  3. Script `src/audit_data_governance.py` chạy hàm `replay_label_free_ranking()` chỉ đọc `outputs/inference_cache.json` + 9 vector hạt giống `dev_seed_ids` (tuyệt đối không đọc file nhãn) và tái lập khớp **20/20 thứ hạng** với `evidence/selected.csv` (`max |diff| = 0.0`).

**Câu 4: Tại sao đã kiểm tra SHA-256 và dHash rồi mà vẫn cần tính cosine ResNet18 chéo tập?**  
- *Trả lời:* `SHA-256` chỉ bắt ảnh trùng y hệt từng byte; `dHash` (`8×8` gradient) bắt ảnh crop nhẹ/nén lại; nhưng nếu hai khung hình chụp cùng một cảnh từ góc hơi lệch hoặc đổi sáng, `dHash` có thể khác nhau. Embedding ngữ nghĩa từ `ResNet18` giúp kiểm tra trùng cảnh mức ngữ nghĩa trên toàn bộ `5.239` cặp `dev × pool` (cặp cao nhất `coco-000000060102 ↔ coco-000000022935` đạt `0,8680 < 0,92`), chứng minh không có rò rỉ ngữ cảnh gần trùng giữa tập hạt giống `dev` và kho `pool`.

### B. Câu hỏi về Phương pháp & Kết quả Track A (Để phối hợp trả lời chung)

**Câu 5: Vì sao `SSDlite320` lại bỏ sót người nhỏ (`h < 64 px`)?**  
- *Trả lời:* `SSDlite320_MobileNetV3_Large` resize ảnh đầu vào về `320 × 320`. Với ảnh COCO cao ~`480–640 px`, một người cao `< 64 px` chỉ còn `< 32 px` (thậm chí `< 16 px`) ở đầu vào, nên tín hiệu chi tiết bị mất ở các tầng feature map sâu. Trên tập `dev` (`31` ảnh, `86` nhãn `person`), recall là **`75,0%` (`27/36`)** ở `>= 128 px`, tụt còn **`8,3%` (`2/24`)** ở `64–128 px` và **`0,0%` (`0/26`)** ở `< 64 px`.

**Câu 6: Tại sao trong bảng Ablation, `M4_fpn_disagreement` đạt `20/20 (100%)` còn `proposed` đạt `18/20 (90%)`? Có phải phương pháp đề xuất bị thua không?**  
- *Trả lời:* Nhóm báo cáo **trung thực** kết quả này theo đúng tinh thần Slide 54 (điểm không phụ thuộc thắng/thua mọi phép thử mà phụ thuộc giải thích đúng nguyên nhân):
  - Tại `K = 20`, 2 ảnh đẩy vào top-20 của `proposed` là `coco-000000013291` (lỗi hộp con: FPN/SAHI bắt nhầm mảnh cánh tay trong hộp người lớn) và `coco-000000005001` (lỗi **thiếu nhãn gốc COCO**: có đầu người nhỏ thật nhưng COCO chưa gán GT nên tự động tính `verified=false`).
  - Tại `K = 30`, `proposed` đạt **`25/30 (83,3%)`**, vượt `M4` (**`24/30 = 80,0%`**). Hơn nữa khi không dùng teacher nặng FPN (`Ablation_no_FPN`), chỉ dùng chính SSDlite320 qua SAHI + LowConf + EmbSim vẫn đạt **`15/20 (75,0%)`**, gấp 3× ngẫu nhiên (`25%`).

**Câu 7: Con số `p_hypergeom = 8,896 × 10⁻¹³` nghĩa là gì?**  
- *Trả lời:* Trong `169` ảnh `pool` có `35` ảnh thật sự chứa lỗi mục tiêu (`20,71%`). Xác suất để chọn ngẫu nhiên không hoàn lại `20` ảnh mà trúng từ `18` ảnh trở lên theo phân phối siêu bội là `8,896 × 10⁻¹³` (và trong `100` seed ngẫu nhiên `0..99`, trung bình chỉ trúng `4,16 ± 1,79 / 20`, cao nhất `9/20`), chứng minh hiệu quả `18/20` không phải do may mắn.

**Câu 8: Nhóm có khẳng định recall của `SSDlite320` đã tăng sau PoC này chưa?**  
- *Trả lời:* **Chưa (tuân thủ Slide 51).** PoC hiện tại chứng minh hiệu quả **khai thác đúng ảnh chứa lỗi** (`90,0%` vs `25,0%`). Để khẳng định tăng recall mô hình, bước tiếp theo phải lọc hộp con (`IoA / inside_ratio < 0,80`), rà soát gán nhãn bổ sung các ca thiếu nhãn như `coco-000000005001`, fine-tune `SSDlite320` kèm giữ mẫu thông thường và đánh giá trên tập `test` độc lập.

---

## 4. Hướng dẫn Commit & Tạo Pull Request dưới tên Đinh Thành Vinh

Nhánh hiện tại đã được tạo sẵn: **`feat/dinh-thanh-vinh-data-governance`** (nhánh `main` giữ nguyên ở commit gốc `e034aa7` của Phát).

### Bước 1: Cấu hình tác giả Git đúng tên & email GitHub của bạn
```powershell
cd C:\Users\admin\.gemini\antigravity\scratch\K5-L2-Day16-NHOMVINT023-TrackA
git config user.name "Dinh Thanh Vinh"
git config user.email "<email-github-cua-ban>"
```

### Bước 2: Kiểm tra danh sách file thay đổi & commit
```powershell
git status
git add data_manifest.csv src/run_poc.py src/audit_data_governance.py tests/test_data_governance.py evidence/data_governance_audit.json evidence/charts/data_governance_audit.png docs/DEMO_GUIDE_DINH_THANH_VINH.md README.md
git commit -m "feat(data-governance): add independent license/leakage audit, unit tests, and Windows offline demo (Dinh Thanh Vinh)"
```

### Bước 3: Push nhánh & mở Pull Request vào repo nhóm
- Nếu bạn đã được `phattiendo` thêm làm **Collaborator** trên `phattiendo/K5-L2-Day16-NHOMVINT023-TrackA`:
  ```powershell
  git push -u origin feat/dinh-thanh-vinh-data-governance
  ```
  Sau đó mở link GitHub hiện ra để tạo **Pull Request** từ `feat/dinh-thanh-vinh-data-governance` -> `main`.
- Nếu bạn chưa là Collaborator: hãy **Fork** repo `https://github.com/phattiendo/K5-L2-Day16-NHOMVINT023-TrackA` trên GitHub của bạn, rồi push lên fork:
  ```powershell
  git remote add fork https://github.com/<username-github-cua-ban>/K5-L2-Day16-NHOMVINT023-TrackA.git
  git push -u fork feat/dinh-thanh-vinh-data-governance
  ```
  Sau đó bấm **Compare & pull request** để gửi PR vào `phattiendo/K5-L2-Day16-NHOMVINT023-TrackA`.
