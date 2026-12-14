# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** `2A202603587`
- **Họ và tên:** Bùi Nguyên Dũng
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall sẽ tăng giả tạo vì các frame cùng scene có thể xuất hiện ở cả train và validation, gây rò rỉ dữ liệu. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể không cải thiện thực chất do nhãn AI sai; Precision và F1 ban ngày cũng có nguy cơ giảm. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Các mẫu lặp lại không tạo thêm thông tin độc lập, nên ESS thấp hơn nhiều so với 360 mẫu danh nghĩa. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR dựa trên thống kê log đêm mưa thật sẽ tốt hơn Wide DR vì mô phỏng sát phân phối dữ liệu thực tế. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` sẽ cảnh báo catastrophic forgetting, vì chỉ số này phản ánh cả Precision và Recall ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`):
  - Ban ngày `day_clear` = **0.938889**.
  - Đêm mưa `night_rain` = **0.566667**.
  - `macro_recall` = **0.868056**.
- Recall `v1` khi chia sai theo khung (`leaky_split`):
  - Đêm mưa `night_rain` = **0.909091**.
  - Độ thổi phồng `optimism_gap` = **0.342424**.

**Giải thích:** Kết quả chia sai theo khung cho Recall đêm mưa cao hơn đáng kể vì các khung hình thuộc cùng cảnh video có thể xuất hiện ở cả tập huấn luyện và kiểm định. Mô hình có thể tận dụng những đặc điểm đã gặp thay vì thực sự khái quát hóa sang cảnh mới. Điểm `overall` cũng dễ che khuất vấn đề vì gộp các điều kiện khác nhau thành một con số; nhóm `day_clear` có kết quả tốt có thể làm lu mờ Recall thấp của `night_rain`. Vì vậy cần xem metric theo từng lát dữ liệu và kiểm tra rò rỉ theo `scene_id`, thay vì chỉ nhìn điểm tổng.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---:|---|
| Tổng mẫu `gen_pool` ban đầu | **640 mẫu** | Đây là số mẫu đầu vào trước khi kiểm tra độ tin cậy nhãn. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | **189 lượt loại**: 63 thiếu nhãn, 63 IoU thấp, 63 vật ma; còn **451 mẫu** | Tập kiểm tay có 48 mẫu; `clean_precision_kept` = **1.0 (100%)**, `dirty_rejection_recall` = **1.0**, `residual_noise_rate` = **0.0**. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | **120 mẫu**: 26 rò rỉ validation và 94 mẫu trùng; còn **331 mẫu** | Sau khử trùng lặp và loại rò rỉ, giữ lại 331 mẫu để sử dụng ở bước tiếp theo. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215.274** | So với 852 lượt danh nghĩa, ESS chỉ bằng khoảng **25.27%**. Việc lặp lại mẫu không tạo ra lượng thông tin tương đương các mẫu độc lập mới. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0.211161** (khoảng 21.12%).
- Khoảng cách chuẩn L2 `mean_l2_gap` = **10.375272**.

Đối chiếu Recall đêm mưa (`night_rain`) và ban ngày (`day_clear`) của bốn cấu hình:

| Cấu hình | Recall `night_rain` | Recall `day_clear` | Nhận xét |
|---|---:|---:|---|
| `real_only` | 0.566667 | 0.938889 | Giữ kết quả ban ngày tốt nhưng Recall đêm mưa còn thấp. |
| `raw_sim` | 0.583333 | 0.550000 | Dữ liệu mô phỏng thô không giúp cải thiện đáng kể đêm mưa và làm giảm mạnh Recall ban ngày. |
| `wide_dr` | 0.700000 | 0.933333 | Cải thiện Recall đêm mưa nhưng mức tăng còn hạn chế. |
| `targeted_dr` | **0.950000** | 0.900000 | Cho Recall đêm mưa cao nhất trong bốn cấu hình, đồng thời vẫn duy trì Recall ban ngày ở mức tương đối tốt. |

**Kết luận:** Targeted DR hiệu quả hơn Wide DR trong thí nghiệm này. Việc điều chỉnh mô phỏng theo thống kê rút ra từ log thực giúp mô hình thích nghi tốt hơn với điều kiện đêm mưa, thay vì thêm nhiễu quá rộng và thiếu kiểm soát.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0.30**.
- Các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4.0%`): **0.45, 0.65 và 0.85**. Các tỷ lệ này làm F1 ban ngày giảm quá mức cho phép so với baseline.

- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0.60**.
- FPR ban ngày = **0.05 (5%)**.
- Sai số hiệu chuẩn `ECE` = **0.028473**.

So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):

| Cấu hình | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| `v1` (`α = 0`) | 0.566667 | 0.954802 |
| Trộn bừa chưa lọc (`α = 0.30`) | 0.533333 | 0.690411 |
| `det-v2` đã lọc + Targeted DR tại `α* = 0.30` | **0.950000** | **0.920904** |

**Vì sao không dùng đường chấm trên tập kiểm tra có lẫn ảnh sinh làm thước đo phát hành?**

`corrupted_synth_test_recall` được tính trên tập kiểm tra có lẫn ảnh tổng hợp, không đại diện cho khả năng hoạt động trên dữ liệu thật độc lập. Trong kết quả thí nghiệm, chỉ số này tăng từ **0.693878** tại `α = 0` lên **0.959184** tại `α = 0.85`. Nếu dùng nó làm tiêu chí phát hành, ta có thể chọn tỷ lệ dữ liệu tổng hợp rất cao dù hiệu năng trên tập kiểm định thật, đặc biệt là `day_clear_f1`, đã suy giảm. Tập kiểm tra phát hành cần độc lập và phản ánh phân phối dữ liệu thực tế.

**Bốn lỗi cài sẵn `B1`–`B4`:**

| Lỗi | Vị trí | Hậu quả nếu không sửa |
|---|---|---|
| `B1` | `starter/audit.py` – tính hướng `optimism_gap` | Có thể đảo chiều phép so sánh giữa kết quả chia sai theo khung và chia đúng theo cảnh, khiến đánh giá mức độ lạc quan do rò rỉ bị sai. |
| `B2` | `starter/label_trust.py` – hàm `box_area` | Tính diện tích bounding box sai sẽ làm sai các kiểm tra hình học và ảnh hưởng đến lọc nhãn. |
| `B3` | `starter/sim_adapt.py` – hàm `channel_mean_std` | Thống kê trung bình và độ lệch chuẩn theo kênh không chính xác sẽ làm bước thích nghi mô phỏng không phản ánh đúng dữ liệu thực. |
| `B4` | `starter/mixing.py` – hàm `expected_calibration_error` | Tính ECE sai khiến đánh giá độ tin cậy xác suất không chính xác, từ đó có thể dẫn tới quyết định hiệu chuẩn ngưỡng sai. |

**Kết quả bàn giao:** `candidate_v2.json` ghi nhận model `det-v2-curated-synth`, `selected_alpha = 0.30`, `calibrated_threshold = 0.60`, `ECE = 0.028473`, 331 mẫu tổng hợp đã tuyển chọn và 407 mẫu mô phỏng đã thích nghi. Trên validation của candidate, `night_rain` có Precision = 0.948276, Recall = 0.916667, F1 = 0.932203; `day_clear` có Precision = 0.946108, Recall = 0.877778, F1 = 0.910663.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

**Đối chiếu 5 dự đoán:**

1. **Dự đoán 1 – Đúng.** Chia theo khung làm Recall `night_rain` tăng từ **0.566667** lên **0.909091**, tạo `optimism_gap = 0.342424`. Kết quả cho thấy rò rỉ cảnh có thể làm đánh giá mô hình lạc quan hơn thực tế.
2. **Dự đoán 2 – Đúng.** Khi trộn dữ liệu tổng hợp chưa lọc ở `α = 0.30`, Recall đêm mưa chỉ đạt **0.533333**, thấp hơn baseline **0.566667**; F1 ban ngày giảm từ **0.954802** xuống **0.690411**. Điều này cho thấy nhãn tổng hợp không đáng tin cậy có thể gây hại cho cả nhóm hiếm và nhóm cũ.
3. **Dự đoán 3 – Đúng.** Oversample ×15 tạo 852 lượt danh nghĩa nhưng ESS chỉ đạt **215.274**, tương đương khoảng **25.27%**. Mẫu lặp không thay thế được dữ liệu độc lập mới.
4. **Dự đoán 4 – Đúng.** Targeted DR đạt Recall `night_rain = 0.950000`, cao hơn Wide DR (**0.700000**) và raw simulation (**0.583333**). Recall `day_clear` của Targeted DR là **0.900000**.
5. **Dự đoán 5 – Đúng.** Khi tăng `α` lên 0.85, F1 `day_clear` giảm còn **0.795455**, so với baseline **0.954802**. Đây là dấu hiệu rõ ràng của việc mô hình có thể đánh đổi hiệu năng nhóm cũ để cải thiện nhóm được tăng cường dữ liệu tổng hợp.

**Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28):**

- Kiểm định `det-v2` trên một tập dữ liệu thật độc lập, không trộn ảnh sinh và không dùng dữ liệu đã tham gia huấn luyện hoặc lựa chọn tỷ lệ trộn.
- Chia tập theo `scene_id` để tránh rò rỉ giữa các cảnh video.
- Báo cáo Precision, Recall và F1 riêng cho `day_clear`, `day_occluded`, `night_clear`, `night_rain`, đồng thời theo dõi `macro_recall` và ECE.
- Kiểm tra kỹ Recall đêm mưa, Precision và F1 ban ngày để bảo đảm cải thiện nhóm hiếm không làm suy giảm quá mức nhóm cũ.
- Thử nghiệm trên log thực mới, bao gồm các tình huống rớt tín hiệu và điều kiện thời tiết khác nhau, trước khi quyết định phát hành.
