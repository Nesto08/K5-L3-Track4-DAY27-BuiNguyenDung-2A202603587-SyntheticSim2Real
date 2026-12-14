"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if X.shape[0] == 0:
        return (
            np.zeros(X.shape[1], dtype=float),
            np.ones(X.shape[1], dtype=float),
        )

    mean = np.mean(X, axis=0)
    std = np.maximum(np.std(X, axis=0), 1e-6)
    return mean, std


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    sim_embs = np.asarray(sim_embs, dtype=float)
    sim_labels = np.asarray(sim_labels).reshape(-1)

    if sim_embs.ndim != 2:
        raise ValueError("sim_embs must be a 2D array")
    if len(sim_embs) != len(sim_labels):
        raise ValueError("sim_embs and sim_labels must have equal lengths")

    total = len(sim_embs)

    # Check nonfinite values before checking the outlier threshold.
    finite_mask = np.all(np.isfinite(sim_embs), axis=1)
    dropped_nonfinite = int(np.sum(~finite_mask))

    finite_indices = np.flatnonzero(finite_mask)
    finite_embs = sim_embs[finite_indices]

    if len(finite_embs):
        outlier_mask = np.any(np.abs(finite_embs) > max_abs, axis=1)
    else:
        outlier_mask = np.zeros(0, dtype=bool)

    dropped_outlier = int(np.sum(outlier_mask))
    kept_finite_indices = finite_indices[~outlier_mask]

    clean_embs = sim_embs[kept_finite_indices]
    clean_labels = sim_labels[kept_finite_indices]

    stats = {
        "total": int(total),
        "dropped_nonfinite": dropped_nonfinite,
        "dropped_outlier": dropped_outlier,
        "kept": int(len(clean_embs)),
    }
    return clean_embs, clean_labels, stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    sim_embs = np.asarray(sim_embs, dtype=float)
    real_unlabeled_embs = np.asarray(real_unlabeled_embs, dtype=float)

    if sim_embs.ndim != 2 or real_unlabeled_embs.ndim != 2:
        raise ValueError("Both embedding arrays must be 2D")
    if sim_embs.shape[1] != real_unlabeled_embs.shape[1]:
        raise ValueError("Sim and real embeddings must have equal feature dimensions")
    if not np.all(np.isfinite(sim_embs)):
        raise ValueError("sim_embs must contain only finite values")
    if not np.all(np.isfinite(real_unlabeled_embs)):
        raise ValueError("real_unlabeled_embs must contain only finite values")

    sim_mean, sim_std = channel_mean_std(sim_embs)

    if real_unlabeled_embs.size:
        dropout_p = float(
            np.mean(np.abs(real_unlabeled_embs) <= zero_tol)
        )
    else:
        dropout_p = 0.0

    real_active_mean = np.zeros(sim_embs.shape[1], dtype=float)
    real_active_std = np.ones(sim_embs.shape[1], dtype=float)

    for j in range(real_unlabeled_embs.shape[1]):
        active = real_unlabeled_embs[
            np.abs(real_unlabeled_embs[:, j]) > zero_tol, j
        ]

        if len(active) > 0:
            real_active_mean[j] = float(np.mean(active))
            real_active_std[j] = max(float(np.std(active)), 1e-6)

    mean_l2_gap = float(
        np.linalg.norm(real_active_mean - sim_mean)
    )

    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    S = np.asarray(sim_embs, dtype=float)

    if S.ndim != 2:
        raise ValueError("sim_embs must be a 2D array")
    if not np.all(np.isfinite(S)):
        raise ValueError("sim_embs must contain only finite values")

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(
        gap_stats["real_active_mean"], dtype=float
    )
    real_active_std = np.asarray(
        gap_stats["real_active_std"], dtype=float
    )
    dropout_p = float(gap_stats["dropout_p"])

    D = S.shape[1]
    for name, values in (
        ("sim_mean", sim_mean),
        ("sim_std", sim_std),
        ("real_active_mean", real_active_mean),
        ("real_active_std", real_active_std),
    ):
        if values.shape != (D,):
            raise ValueError(f"{name} must have shape ({D},)")

    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError("dropout_p must be between 0 and 1")
    if jitter_range < 0:
        raise ValueError("jitter_range must be non-negative")

    rng = np.random.default_rng(seed)

    Z = (S - sim_mean) / np.maximum(sim_std, 1e-6)

    scale = rng.uniform(
        1.0 - jitter_range,
        1.0 + jitter_range,
        size=S.shape,
    )
    shift = (
        rng.normal(0.0, jitter_range, size=S.shape)
        * real_active_std
    )

    X = (
        Z * (real_active_std * scale)
        + real_active_mean
        + shift
    )

    drop_mask = rng.random(S.shape) < dropout_p
    X[drop_mask] = 0.0

    return X.astype(float, copy=False)
