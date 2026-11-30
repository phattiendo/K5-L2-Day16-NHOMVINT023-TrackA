# Hướng dẫn Demo & Phản biện (Q&A) — Nguyễn Khánh Tùng (`2A202603144`)

> **Nhóm:** `NHOMVINT023` | **Đề:** Day 16 · Đề A (Khai thác lỗi bỏ sót người nhỏ `h < 64 px`)  
> **Vai trò phụ trách:** Nghiên cứu kỹ thuật (FPN, SAHI, Uncertainty+Diversity `[R03]`), Thiết kế giả thuyết & đối chứng, Thử thách bổ sung Ablation (`M1`–`M4`, 5 phép loại bỏ thành phần), Kiểm định thống kê (`100-seed`, Hypergeometric, Wilson 95% CI, Fisher) & Tính di động của Notebook.

---

## 1. Checklist chạy Live Demo (`< 3 giây`, Linux / macOS / Windows)

Mở terminal tại thư mục gốc repo `K5-L2-Day16-NHOMVINT023-TrackA` và chạy các lệnh sau:

1. **Chạy kiểm định Ablation & thống kê độc lập (không cần GPU/Torch; thêm `--no-plot` nếu máy chưa cài `matplotlib`):**
   ```bash
   python3 src/analyze_ablation_stats.py --no-plot
   # Hoặc kèm vẽ lại biểu đồ 2 panel khi có matplotlib:
   python3 src/analyze_ablation_stats.py
   ```
   - **Ý nghĩa:**
     - Tái lập không dùng nhãn (*zero-GT replay*) toàn bộ **10 phương pháp xếp hạng** (`M1`–`M4`, 5 ablation, `proposed`) + `baseline` (`seed=16`) trực tiếp từ `outputs/inference_cache.json` và 9 ảnh hạt giống `dev`, khớp **20/20 thứ hạng** với `evidence/selected.csv` (`max |diff| = 1e-6`).
     - Kiểm tra toàn bộ **14.196 cặp nội bộ `pool`** (`max cosine = 0,8531 < 0,92`), chứng minh vì sao `diversity_skipped = 0` trên tập ảnh COCO độc lập.
     - Kiểm chứng bảng `evidence/ablation_methods.csv` (`11` phương pháp), `evidence/multi_seed_baseline.csv` (`100` seed `0..99`), khoảng tin cậy Wilson 95%, kiểm định Fisher chính xác và xác suất siêu bội.
   - **Kết quả kỳ vọng:** `[PASS] ABLATION & STATISTICAL ANALYSIS PASSED (0 errors).`

2. **Chạy demo PoC offline (không cần thư mục ảnh Day 10):**
   ```bash
   python3 src/run_poc.py --demo-step
   ```

3. **Kiểm tra toàn vẹn hồ sơ bài nộp:**
   ```bash
   python3 src/validate_submission.py
   ```
   - **Kết quả kỳ vọng:** `[PASS] ALL CHECKS PASSED: manifest=300 (dev=31, pool=169, excluded=100), selected=(20 baseline + 20 proposed), overlays=7`

4. **Chạy bộ unit test Ablation & Thống kê (chạy được thuần bằng thư viện chuẩn Python):**
   ```bash
   python3 -m unittest tests/test_ablation_stats.py -v
   ```
   - **Kết quả kỳ vọng:** `Ran 6 tests ... OK`

---

## 2. Kịch bản trình bày 2 phút (Phần của Nguyễn Khánh Tùng)

> *"Chào thầy/cô và các bạn, em là Nguyễn Khánh Tùng (`2A202603144`), phụ trách phần **Nghiên cứu phương pháp, thiết kế đối chứng, thử thách bổ sung Ablation và kiểm định thống kê** cho nhóm `NHOMVINT023`."*
>
> 1. **Về giả thuyết và thiết kế đối chứng (`Proposed 18/20 = 90%` vs `Baseline 5/20 = 25%`):**
>    - Trên kho `pool` gồm **169 ảnh COCO hợp lệ**, tỷ lệ nền tự nhiên chứa lỗi bỏ sót người nhỏ (`h < 64 px`) là **35/169 (20,71%)**.
>    - Nhóm chốt trước công thức xếp hạng không dùng nhãn trên tập `dev` (`31` ảnh, `9` ảnh hạt giống): kết hợp **FPN teacher disagreement (`0,50`) + SAHI 2×2 (`0,25`) + SSDlite Low-Conf (`0,15`) + ResNet18 Embedding (`0,10`)** cùng **Diversity Guard** (`cos < 0,92`, `dHash > 6`).
>    - Tại ngân sách `K = 20`, phương pháp đề xuất đạt **18/20 (90,0%, Wilson 95% CI `[69,90%, 97,21%]`)**, vượt **+65,0 điểm % (gấp 3,60×)** so với đối chứng ngẫu nhiên `seed=16` (**5/20 = 25,0%, Wilson 95% CI `[11,19%, 46,87%]`**). Hai khoảng tin cậy **không giao nhau** và kiểm định Fisher một phía cho **`p = 3,430 × 10⁻⁵`**.
>
> 2. **Về phân phối đối chứng 100-seed & kiểm định siêu bội:**
>    - Thử lại đối chứng ngẫu nhiên qua **100 seed (`0..99`)**, trung bình chỉ đạt **`4,16 ± 1,79 / 20` (`20,8%`)**, trung vị `4/20`, cao nhất chỉ đạt `9/20` (`p_MC = 0,0000`).
>    - Xác suất siêu bội chính xác để bốc ngẫu nhiên được `>= 18/20` ảnh lỗi từ `35/169` là **`p = 8,896 × 10⁻¹³`** (và với ngưỡng khắt khe `h < 32 px` là `16/20` từ `26/169`, `p = 1,958 × 10⁻¹²`).
>
> 3. **Về thử thách bổ sung Ablation (`M1`–`M4` & 5 phép loại bỏ thành phần):**
>    - Tín hiệu mạnh nhất là bất đồng FPN (`M4 = 20/20`, `AP = 0,9224`); khi bỏ FPN (`Ablation_no_FPN`, chỉ dùng chính SSDlite320 qua SAHI + Low-Conf + Emb), hệ thống vẫn giữ được **15/20 (75,0%, gấp 3× ngẫu nhiên)**.
>    - Script `src/analyze_ablation_stats.py` tự động tái lập toàn bộ 10 phương pháp từ cache không nhãn, tính ma trận tương quan Spearman / Jaccard và kiểm chứng tính di động của notebook `notebooks/day16_trackA_poc.ipynb`.

---

## 3. Bộ câu hỏi phản biện (Q&A) trọng tâm

**Câu 1: Tại sao `M4_fpn_disagreement` một mình đạt `20/20 (100%)` tại `K = 20` còn `proposed` Hybrid chỉ đạt `18/20 (90%)`? Sao không nộp `M4` làm phương pháp chính?**  
- *Trả lời:* Đây chính là kỷ luật chống rò rỉ dữ liệu theo **Slide 51 ("Chốt quy tắc trước khi đo — Không chỉnh kết quả dựa trên nhãn đã mở")**. Nhóm chốt công thức Hybrid trên tập `dev` (nơi `s_hybrid` đạt `AP = 1,000`) trước khi mở nhãn `pool`. Nếu thấy `M4` trên `pool` cao hơn rồi quay lại đổi trọng số thành `1,0 * FPN` thì đó là *test-set overfitting / leakage*. Ngoài ra:
  - Ở ngân sách rộng hơn (`K = 30`), `proposed` đạt **25/30 (83,3%)**, vượt `M4` (**24/30 = 80,0%**).
  - Một trong hai ca trượt của `proposed` tại `K = 20` là `coco-000000005001`, thực chất có người nhỏ phía sau nhưng bị quy ước nhãn COCO gộp vào `iscrowd=1`.

**Câu 2: Tại sao `Ablation_no_Div` có kết quả y hệt `proposed` và `diversity_skipped = 0` trên mọi phương pháp?**  
- *Trả lời:* Vì bộ 169 ảnh COCO val2017 vốn đã là các ảnh Flickr độc lập (`14.196` cặp nội bộ `pool` có `max cosine = 0,8531 < 0,92`, và trong top-20 `proposed` cũng tối đa `0,8531`). Do đó **Diversity Guard không cần kích hoạt** trên kho COCO này. Tuy nhiên, đây là *hàng rào bảo vệ (guardrail)* thiết yếu khi áp dụng sang **luồng video/camera hành trình thực tế** (Slide 14, 24), nơi nhiều khung hình liên tiếp rất dễ có `cosine >= 0,92` hoặc `dHash <= 6` làm lãng phí ngân sách gán nhãn.

**Câu 3: Tại sao `M1_resnet18_emb_sim` chỉ đạt `6/20 (30,0%)` dù được nhắc ở Slide 16?**  
- *Trả lời:* ResNet18 trích xuất embedding cho **toàn bộ bức ảnh**, nên vector bị chi phối bởi bối cảnh lớn (sân cỏ, đường phố, bãi biển) chứ không phản ánh được sự xuất hiện của một người cao `< 64 px` ở góc ảnh. Đây là minh chứng thực nghiệm rõ ràng cho lưu ý ở **Slide 16 ("Ảnh giống nhau về đặc trưng chưa chắc chứa cùng một lỗi của mô hình")**, đồng thời giải thích vì sao `Ablation_no_Emb` vẫn giữ `18/20 (90,0%)`.

**Câu 4: Ý nghĩa của khoảng tin cậy Wilson 95%, kiểm định Fisher và phân phối siêu bội trong `analyze_ablation_stats.py` là gì?**  
- *Trả lời:*
  - Với mẫu nhỏ `K = 20`, dùng **khoảng tin cậy Wilson 95%** chính xác hơn xấp xỉ chuẩn: `Baseline` là **`[11,19%, 46,87%]`**, còn `Proposed` là **`[69,90%, 97,21%]`** — hai khoảng tách rời hoàn toàn.
  - **Kiểm định Fisher chính xác** (bảng 2×2 `[[18, 2], [5, 15]]`) cho `p = 3,430 × 10⁻⁵`, bác bỏ giả thuyết hai tỷ lệ bằng nhau.
  - **Phân phối siêu bội** (rút không hoàn lại `20` ảnh từ `169` ảnh có `35` ca lỗi) khớp sát phân phối thực nghiệm 100-seed (trung bình lý thuyết `4,14` vs thực nghiệm `4,16`) và cho **`p = 8,896 × 10⁻¹³`** ở ngưỡng `18/20`.

**Câu 5: Vì sao ảnh `coco-000000005001` có nhiều người nhỏ phía sau nhưng `n_gt_person` chỉ là `13` và không có nhãn box cho họ?**  
- *Trả lời:* Theo quy ước gán nhãn của **COCO**, các đối tượng nhỏ/dày đặc phía sau thường vượt quá ngưỡng gán từng cá thể (`iscrowd=0`, ảnh này dừng ở 13 box cá thể) và được gộp vào vùng `iscrowd=1` hoặc bỏ qua. Khi tính theo quy tắc tự động `iscrowd=0`, ảnh bị ghi `verified=false`, nhưng việc phát hiện ra ca này là giá trị thực tiễn để gửi rà soát lại nhãn trước khi huấn luyện (Slide 33–34).
