"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D arrays")
    if A.shape[1] != B.shape[1]:
        raise ValueError("A and B must have the same feature dimension")

    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)

    return (A / norm_a) @ (B / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    candidate_mask = np.asarray(candidate_mask, dtype=bool).reshape(-1)
    val_embs = np.asarray(val_embs, dtype=float)

    if embs.ndim != 2 or val_embs.ndim != 2:
        raise ValueError("embs and val_embs must be 2D arrays")
    if len(candidate_mask) != len(embs):
        raise ValueError("candidate_mask length must match embs")
    if embs.shape[1] != val_embs.shape[1]:
        raise ValueError("Embedding dimensions must match")

    candidates = np.flatnonzero(candidate_mask)
    final_keep = np.zeros(len(embs), dtype=bool)

    dropped_val_leak = 0
    dropped_duplicate = 0
    kept_indices = []

    # First remove samples leaking into the real validation set.
    if len(candidates) > 0 and len(val_embs) > 0:
        similarities = cosine_sim_matrix(embs[candidates], val_embs)
        leaked = np.max(similarities, axis=1) >= leak_thresh
        dropped_val_leak = int(np.sum(leaked))
        candidates = candidates[~leaked]

    # Then perform greedy deduplication in ascending index order.
    for idx in candidates:
        if kept_indices:
            previous = embs[np.asarray(kept_indices, dtype=int)]
            similarities = cosine_sim_matrix(
                embs[idx:idx + 1], previous
            ).reshape(-1)

            if np.any(similarities >= dup_thresh):
                dropped_duplicate += 1
                continue

        kept_indices.append(int(idx))
        final_keep[idx] = True

    stats = {
        "candidates_in": int(np.sum(candidate_mask)),
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    weights = np.asarray(weights, dtype=float).reshape(-1)

    if np.any(~np.isfinite(weights)):
        raise ValueError("weights must be finite")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")

    total = float(np.sum(weights))
    squared_total = float(np.sum(weights ** 2))

    if len(weights) == 0 or total <= 0.0 or squared_total <= 0.0:
        return 0.0

    return float(total ** 2 / squared_total)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels).reshape(-1)
    v1_probs = np.asarray(v1_probs, dtype=float).reshape(-1)
    keep_mask = np.asarray(keep_mask, dtype=bool).reshape(-1)

    if not (len(labels) == len(v1_probs) == len(keep_mask)):
        raise ValueError("Input arrays must have equal lengths")
    if not np.all(np.isfinite(v1_probs)):
        raise ValueError("v1_probs must be finite")
    if np.any((v1_probs < 0.0) | (v1_probs > 1.0)):
        raise ValueError("v1_probs must be in [0, 1]")

    selected_mask = np.zeros(len(labels), dtype=bool)
    budget_k = max(0, int(budget_k))
    candidates = np.flatnonzero(keep_mask)

    if budget_k == 0 or len(candidates) == 0:
        return selected_mask

    if len(candidates) <= budget_k:
        selected_mask[candidates] = True
        return selected_mask

    uncertainty = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    pos = [int(i) for i in candidates if labels[i] == 1]
    neg = [int(i) for i in candidates if labels[i] == 0]

    pos.sort(key=lambda i: (-uncertainty[i], i))
    neg.sort(key=lambda i: (-uncertainty[i], i))

    ratio = float(np.clip(min_class_ratio, 0.0, 1.0))
    q = int(np.floor(budget_k * ratio))

    chosen = []
    chosen_set = set()

    # Satisfy the minimum quota for each class first.
    for group in (pos, neg):
        for idx in group[:q]:
            if len(chosen) < budget_k and idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)

    # Fill the remaining budget by descending uncertainty.
    remaining = [
        int(i) for i in candidates if int(i) not in chosen_set
    ]
    remaining.sort(key=lambda i: (-uncertainty[i], i))

    slots = budget_k - len(chosen)
    chosen.extend(remaining[:slots])

    selected_mask[np.asarray(chosen, dtype=int)] = True
    return selected_mask
