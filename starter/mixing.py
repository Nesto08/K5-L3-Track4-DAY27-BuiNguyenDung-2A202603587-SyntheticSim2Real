"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)

    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have equal lengths")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if len(y) == 0:
        return 0.0
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Inputs must be finite")

    p = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])

        count = int(np.sum(mask))
        if count:
            accuracy = float(np.mean(y[mask]))
            confidence = float(np.mean(p[mask]))
            ece += (count / len(y)) * abs(accuracy - confidence)

    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    real_X = np.asarray(real_X)
    real_y = np.asarray(real_y).reshape(-1)
    synth_X = np.asarray(synth_X)
    synth_y = np.asarray(synth_y).reshape(-1)

    alpha = float(alpha)
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha must be in [0.0, 0.95]")

    if len(real_X) != len(real_y):
        raise ValueError("real_X and real_y must have equal lengths")
    if len(synth_X) != len(synth_y):
        raise ValueError("synth_X and synth_y must have equal lengths")
    if real_X.ndim != 2 or synth_X.ndim != 2:
        raise ValueError("Feature arrays must be 2D")
    if real_X.shape[1] != synth_X.shape[1]:
        raise ValueError("Real and synthetic feature dimensions must match")

    budget = len(real_y)

    if alpha <= 0.0 or len(synth_y) == 0:
        return (
            real_X.copy(),
            real_y.copy(),
            np.ones(budget, dtype=float),
        )

    mixed_X = np.concatenate([real_X, synth_X], axis=0)
    mixed_y = np.concatenate([real_y, synth_y], axis=0)

    real_weight = (
        (1.0 - alpha) * budget / len(real_y)
        if len(real_y) else 0.0
    )
    synth_weight = alpha * budget / len(synth_y)

    weights = np.concatenate([
        np.full(len(real_y), real_weight, dtype=float),
        np.full(len(synth_y), synth_weight, dtype=float),
    ])

    return mixed_X, mixed_y, weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")

    rows = sorted(sweep_rows, key=lambda row: float(row["alpha"]))
    baseline = rows[0]

    base_recall = float(baseline["day_clear_recall"])
    base_f1 = float(
        baseline.get("day_clear_f1", base_recall)
    )
    min_allowed_f1 = base_f1 - float(max_day_drop)
    min_allowed_recall = base_recall - float(max_day_drop)

    eligible = []
    rejected = []

    for row in rows:
        alpha = float(row["alpha"])
        recall = float(row["day_clear_recall"])
        f1 = float(row.get("day_clear_f1", recall))

        guard_ok = f1 + 1e-12 >= min_allowed_f1
        recall_ok = recall + 1e-12 >= min_allowed_recall

        if guard_ok and recall_ok:
            eligible.append(row)
        else:
            rejected.append(alpha)

    if not eligible:
        raise ValueError("No mix ratio satisfies the day-clear guardrails")

    # Maximize night-rain recall; ties within 1e-9 prefer smaller alpha.
    selected = eligible[0]
    for row in eligible[1:]:
        current_recall = float(row["night_rain_recall"])
        best_recall = float(selected["night_rain_recall"])

        if current_recall > best_recall + 1e-9:
            selected = row
        elif abs(current_recall - best_recall) <= 1e-9:
            if float(row["alpha"]) < float(selected["alpha"]):
                selected = row

    selected_recall = float(selected["day_clear_recall"])
    selected_f1 = float(
        selected.get("day_clear_f1", selected_recall)
    )

    return {
        "selected_alpha": float(selected["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": min_allowed_f1,
        "selected_night_rain_recall": float(
            selected["night_rain_recall"]
        ),
        "selected_day_clear_f1": selected_f1,
        "selected_day_clear_recall": selected_recall,
        "eligible_alphas": sorted(
            float(row["alpha"]) for row in eligible
        ),
        "rejected_alphas": sorted(rejected),
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    slices = np.asarray(slice_ids).reshape(-1)

    if not (len(y) == len(p) == len(slices)):
        raise ValueError("Input arrays must have equal lengths")
    if not np.all(np.isfinite(p)):
        raise ValueError("y_prob must contain finite values")
    if not 0.0 <= max_day_fpr <= 1.0:
        raise ValueError("max_day_fpr must be in [0, 1]")

    day_mask = slices == 0
    night_mask = slices == 3

    thresholds = np.round(np.linspace(0.15, 0.85, 15), 2)
    candidates = []

    for threshold in thresholds:
        pred = p >= threshold

        day_true = y[day_mask].astype(bool)
        day_pred = pred[day_mask]
        negatives = int(np.sum(~day_true))
        false_positives = int(np.sum(day_pred & (~day_true)))
        day_fpr = (
            false_positives / negatives if negatives else 0.0
        )

        night_true = y[night_mask].astype(bool)
        night_pred = pred[night_mask]

        tp = int(np.sum(night_pred & night_true))
        fp = int(np.sum(night_pred & (~night_true)))
        fn = int(np.sum((~night_pred) & night_true))

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )

        candidates.append({
            "threshold": float(threshold),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(recall),
            "day_clear_fpr": float(day_fpr),
        })

    eligible = [
        row for row in candidates
        if row["day_clear_fpr"] <= max_day_fpr + 1e-12
    ]

    if eligible:
        pool = eligible
    else:
        # If no threshold meets the constraint, minimize day-clear FPR.
        min_fpr = min(row["day_clear_fpr"] for row in candidates)
        pool = [
            row for row in candidates
            if row["day_clear_fpr"] <= min_fpr + 1e-12
        ]

    best = pool[0]
    for row in pool[1:]:
        if row["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
            best = row
        elif abs(
            row["night_rain_f1"] - best["night_rain_f1"]
        ) <= 1e-9:
            if abs(row["threshold"] - 0.50) < abs(
                best["threshold"] - 0.50
            ):
                best = row

    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    raise NotImplementedError("TODO CP5: build_v2_recipe")
