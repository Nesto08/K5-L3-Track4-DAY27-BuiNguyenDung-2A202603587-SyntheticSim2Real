# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- **Công cụ đã dùng:** ChatGPT (GPT-6).
- **Mục đích sử dụng:** Sử dụng AI để giải thích các khái niệm về data leakage, label trust, effective sample size (ESS), Sim-to-Real và calibration; gợi ý cách triển khai một số hàm xử lý dữ liệu bằng Python/NumPy; hỗ trợ phân tích lỗi trong quá trình chạy test và public evaluator; hướng dẫn sử dụng PowerShell để chạy pipeline, kiểm tra kết quả JSON và tổng hợp số liệu vào báo cáo.

AI được sử dụng như một công cụ hỗ trợ học tập và gỡ lỗi, không thay thế việc chạy chương trình, kiểm tra kết quả hoặc đánh giá tính đúng đắn của bài làm.

## 2. Kiểm chứng độc lập

Tôi đã tự chạy lại các bước kiểm chứng bằng môi trường Python của bài lab:

- `python run.py all`: các checkpoint CP1–CP5 đều đạt.
- `python run.py test`: **25 tests passed**.
- `python evaluate.py`: public evaluation đạt **55/70 điểm**; các tiêu chí lõi đã đạt, phần thử thách mở rộng `R5.open_challenge_release` chưa triển khai.

Một lỗi đáng chú ý xuất hiện trong quá trình gỡ lỗi là hàm `filter_label_trust` ban đầu giả định dữ liệu đầu vào luôn có khóa `gen_pack["label"]`. Tuy nhiên, fixture của public evaluator chỉ cung cấp `prompt_boxes`, `verifier_boxes`, `verifier_scores` và `ghost_count`. Tôi phát hiện sự không khớp này khi chạy evaluator, sau đó điều chỉnh cách xác định tổng số mẫu dựa trên `prompt_boxes`. Chạy lại evaluator cho kết quả các tiêu chí CP2 đạt đầy đủ điểm.

Ngoài ra, tôi đối chiếu trực tiếp các file kết quả trong thư mục `results/`, bao gồm `cp1_audit.json`, `cp2_label_trust.json`, `cp3_curation.json`, `cp4_sim_adapt.json`, `cp5_mixing.json` và `candidate_v2.json`, với các số liệu được ghi trong báo cáo. Ví dụ, kết quả `night_rain` Recall tăng từ **0.566667** ở `real_only` lên **0.950000** ở `targeted_dr`; tỷ lệ trộn được chọn là **0.30** và ngưỡng hiệu chuẩn là **0.60**.
