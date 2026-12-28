"""Sinh luật kết hợp, tính Support/Confidence/Lift/Conviction và đánh giá trên tập Test."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd


def generate_rules(
    freq_itemsets: pd.DataFrame,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Sinh luật kết hợp A -> B từ bảng tập phổ biến (cột 'support', 'itemsets')."""
    if freq_itemsets.empty:
        return pd.DataFrame(
            columns=[
                "antecedents", "consequents", "antecedent_support",
                "consequent_support", "support", "confidence",
                "lift", "leverage", "conviction",
            ]
        )

    sup_map: dict[frozenset[str], float] = {
        frozenset(row.itemsets): float(row.support)
        for row in freq_itemsets.itertuples(index=False)
    }

    rows: list[dict] = []
    for itemset, sup_ab in sup_map.items():
        if len(itemset) < 2:
            continue
        items = tuple(sorted(itemset))
        for r in range(1, len(items)):
            for ant_tuple in combinations(items, r):
                ant = frozenset(ant_tuple)
                con = itemset - ant
                sup_a = sup_map.get(ant)
                sup_b = sup_map.get(con)
                if not sup_a or not sup_b:
                    continue

                confidence = sup_ab / sup_a
                if confidence < min_confidence:
                    continue

                lift = confidence / sup_b
                if lift < min_lift:
                    continue

                leverage = sup_ab - sup_a * sup_b
                if np.isclose(confidence, 1.0):
                    conviction = float("inf")
                else:
                    conviction = (1.0 - sup_b) / (1.0 - confidence)

                rows.append({
                    "antecedents": ant,
                    "consequents": con,
                    "antecedent_support": sup_a,
                    "consequent_support": sup_b,
                    "support": sup_ab,
                    "confidence": confidence,
                    "lift": lift,
                    "leverage": leverage,
                    "conviction": conviction,
                })

    if not rows:
        return pd.DataFrame(
            columns=[
                "antecedents", "consequents", "antecedent_support",
                "consequent_support", "support", "confidence",
                "lift", "leverage", "conviction",
            ]
        )

    df_rules = pd.DataFrame(rows).sort_values(
        ["lift", "confidence", "support"], ascending=False, ignore_index=True
    )
    return df_rules


def format_rules_for_export(rules: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    """Chuyển frozenset thành chuỗi đọc dễ dàng để xuất CSV/báo cáo."""
    df = rules.head(top_n).copy() if top_n else rules.copy()
    if df.empty:
        return df
    df["antecedents"] = df["antecedents"].map(lambda s: ", ".join(sorted(s)))
    df["consequents"] = df["consequents"].map(lambda s: ", ".join(sorted(s)))
    return df


def evaluate_rules_on_test(
    rules: pd.DataFrame,
    test_transactions: list[set[str]],
) -> pd.DataFrame:
    """Đánh giá khả năng tổng quát hóa của các luật học từ Train trên tập Test chưa thấy."""
    if rules.empty or not test_transactions:
        return pd.DataFrame()

    n_test = len(test_transactions)
    # Xây dựng bitset cho tập Test để tra cứu nhanh
    tid_map: dict[str, int] = {}
    for tid, tx in enumerate(test_transactions):
        bit = 1 << tid
        for item in tx:
            tid_map[item] = tid_map.get(item, 0) | bit

    all_ones = (1 << n_test) - 1

    def get_bitset(itemset: frozenset[str]) -> int:
        bs = all_ones
        for it in itemset:
            bs &= tid_map.get(it, 0)
            if bs == 0:
                return 0
        return bs

    eval_rows: list[dict] = []
    for row in rules.itertuples(index=False):
        bs_a = get_bitset(row.antecedents)
        bs_b = get_bitset(row.consequents)
        bs_ab = bs_a & bs_b

        cnt_a = bs_a.bit_count()
        cnt_b = bs_b.bit_count()
        cnt_ab = bs_ab.bit_count()

        test_sup = cnt_ab / n_test
        test_conf = (cnt_ab / cnt_a) if cnt_a > 0 else 0.0
        test_sup_b = cnt_b / n_test
        test_lift = (test_conf / test_sup_b) if test_sup_b > 0 else 0.0

        eval_rows.append({
            "antecedents": ", ".join(sorted(row.antecedents)),
            "consequents": ", ".join(sorted(row.consequents)),
            "train_support": row.support,
            "test_support": test_sup,
            "train_confidence": row.confidence,
            "test_confidence": test_conf,
            "train_lift": row.lift,
            "test_lift": test_lift,
            "lift_diff": abs(row.lift - test_lift),
            "generalized_lift_gt_1": bool(test_lift > 1.0 and cnt_ab >= 2),
        })

    return pd.DataFrame(eval_rows)
