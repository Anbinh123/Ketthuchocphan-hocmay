"""Cài đặt thuật toán Apriori thuần Python từ đầu (Yêu cầu đề tài #2).

Tối ưu bằng mã hóa số nguyên cho sản phẩm và bảng băm chỉ mục theo phần tử đầu (bucket by first item),
vẫn giữ nguyên bản chất duyệt ngang theo tầng (level-wise) của Apriori:
  1. Quét tạo L_1
  2. Sinh tập ứng viên C_k = Join(L_{k-1}, L_{k-1}) kèm cắt tỉa Apriori (downward closure)
  3. Quét lại giao dịch để đếm support của C_k và lọc L_k
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import pandas as pd


def _generate_candidates(prev_freq: list[tuple[int, ...]], k: int) -> list[tuple[int, ...]]:
    """Sinh tập ứng viên C_k (đã sắp xếp) từ L_{k-1} kèm cắt tỉa Apriori."""
    prev_set = set(prev_freq)
    candidates: list[tuple[int, ...]] = []
    n = len(prev_freq)
    prev_sorted = sorted(prev_freq)

    for i in range(n):
        a = prev_sorted[i]
        for j in range(i + 1, n):
            b = prev_sorted[j]
            # Join step: cùng (k-2) phần tử đầu
            if a[: k - 2] != b[: k - 2]:
                break
            cand = a + (b[-1],)
            # Pruning step: mọi tập con kích thước (k-1) phải thuộc L_{k-1}
            is_valid = True
            for skip in range(k):
                sub = cand[:skip] + cand[skip + 1 :]
                if sub not in prev_set:
                    is_valid = False
                    break
            if is_valid:
                candidates.append(cand)
    return candidates


def apriori_scratch(
    transactions: list[set[str]],
    min_support: float = 0.02,
    max_len: int = 4,
) -> pd.DataFrame:
    """Khai phá tập phổ biến bằng thuật toán Apriori cài đặt thuần Python.

    Tham số:
        transactions: Danh sách các giỏ hàng (mỗi giỏ là một set tên sản phẩm).
        min_support: Ngưỡng support tối thiểu trong (0, 1].
        max_len: Độ dài tối đa của tập phổ biến.

    Trả về:
        DataFrame có 2 cột ['support', 'itemsets'] tương thích với mlxtend.
    """
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    min_count = min_support * n_tx

    # Bước 1: Quét tạo L_1
    item_counts: Counter[str] = Counter()
    for tx in transactions:
        item_counts.update(tx)

    freq_items = sorted(item for item, cnt in item_counts.items() if cnt >= min_count)
    if not freq_items:
        return pd.DataFrame(columns=["support", "itemsets"])

    item_to_id = {item: idx for idx, item in enumerate(freq_items)}
    id_to_item = freq_items

    all_frequent: list[tuple[float, frozenset[str]]] = [
        (item_counts[item] / n_tx, frozenset([item])) for item in freq_items
    ]
    current_freq: list[tuple[int, ...]] = [(idx,) for idx in range(len(freq_items))]

    # Nén giao dịch chỉ giữ lại item phổ biến L_1 dưới dạng tập ID int đã sắp xếp
    tx_encoded: list[tuple[int, ...]] = []
    for tx in transactions:
        ids = sorted(item_to_id[it] for it in tx if it in item_to_id)
        if len(ids) >= 2:
            tx_encoded.append(tuple(ids))

    # Bước 2..max_len: Level-wise Join -> Prune -> Count
    k = 2
    while current_freq and k <= max_len:
        candidates = _generate_candidates(current_freq, k)
        if not candidates:
            break

        # Lọc các item xuất hiện trong tập ứng viên C_k để thu gọn giao dịch
        active_items = {item for c in candidates for item in c}
        cand_counts: dict[tuple[int, ...], int] = {c: 0 for c in candidates}
        # Chỉ mục bucket theo phần tử đầu tiên để chỉ kiểm tra ứng viên khả dĩ
        buckets: dict[int, list[tuple[int, ...]]] = defaultdict(list)
        for c in candidates:
            buckets[c[0]].append(c)

        cand_set = set(candidates)
        for tx in tx_encoded:
            if len(tx) < k:
                continue
            filtered = [x for x in tx if x in active_items]
            m = len(filtered)
            if m < k:
                continue
            if k == 2:
                for a, b in combinations(filtered, 2):
                    pair = (a, b)
                    if pair in cand_set:
                        cand_counts[pair] += 1
            else:
                fset = set(filtered)
                for idx in range(m - k + 1):
                    first = filtered[idx]
                    bkt = buckets.get(first)
                    if not bkt:
                        continue
                    for c in bkt:
                        # Đã biết c[0] == first, chỉ cần kiểm tra các phần tử còn lại
                        if fset.issuperset(c[1:]):
                            cand_counts[c] += 1

        next_freq: list[tuple[int, ...]] = []
        for c, cnt in cand_counts.items():
            if cnt >= min_count:
                next_freq.append(c)
                all_frequent.append((cnt / n_tx, frozenset(id_to_item[i] for i in c)))

        current_freq = next_freq
        k += 1

    return pd.DataFrame(all_frequent, columns=["support", "itemsets"]).sort_values(
        "support", ascending=False, ignore_index=True
    )
