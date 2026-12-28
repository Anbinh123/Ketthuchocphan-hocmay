"""Cài đặt thuật toán ECLAT (vertical TID-bitset) để mở rộng so sánh ở KT3."""

from __future__ import annotations

import pandas as pd


def eclat_scratch(
    transactions: list[set[str]],
    min_support: float = 0.02,
    max_len: int = 4,
) -> pd.DataFrame:
    """Khai phá tập phổ biến bằng thuật toán ECLAT sử dụng biểu diễn dọc TID-bitset.

    Mỗi sản phẩm lưu một số nguyên Python (bitset) biểu diễn tập các giao dịch chứa nó;
    phép giao hai tập chỉ là một phép bitwise AND (`&`), rất nhanh và tiết kiệm bộ nhớ.
    """
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    min_count = min_support * n_tx

    # Xây dựng bảng dọc item -> bitset các chỉ số giao dịch
    tid_map: dict[str, int] = {}
    for tid, tx in enumerate(transactions):
        bit = 1 << tid
        for item in tx:
            tid_map[item] = tid_map.get(item, 0) | bit

    # Lọc các item đạt min_support
    freq_items: list[tuple[str, int, int]] = []
    for item, bitset in tid_map.items():
        cnt = bitset.bit_count()
        if cnt >= min_count:
            freq_items.append((item, bitset, cnt))

    # Sắp xếp tăng dần theo tần suất giúp cây DFS cân bằng hơn
    freq_items.sort(key=lambda x: x[2])

    results: list[tuple[float, frozenset[str]]] = []

    def dfs(prefix: frozenset[str], items: list[tuple[str, int, int]]) -> None:
        for i in range(len(items)):
            item, bitset, cnt = items[i]
            new_set = prefix | {item}
            results.append((cnt / n_tx, new_set))

            if len(new_set) >= max_len:
                continue

            suffix: list[tuple[str, int, int]] = []
            for j in range(i + 1, len(items)):
                other_item, other_bitset, _ = items[j]
                inter = bitset & other_bitset
                inter_cnt = inter.bit_count()
                if inter_cnt >= min_count:
                    suffix.append((other_item, inter, inter_cnt))

            if suffix:
                dfs(new_set, suffix)

    dfs(frozenset(), freq_items)

    return pd.DataFrame(results, columns=["support", "itemsets"]).sort_values(
        "support", ascending=False, ignore_index=True
    )
