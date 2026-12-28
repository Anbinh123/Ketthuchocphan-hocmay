"""KT2: Mô hình cơ sở, benchmark Apriori vs FP-Growth (thời gian & bộ nhớ), CV và phân tích lỗi."""

from __future__ import annotations

import time
import tracemalloc
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from mlxtend.frequent_patterns import fpgrowth, apriori as mlxtend_apriori

from src.apriori_scratch import apriori_scratch
from src.eclat_scratch import eclat_scratch
from src.association_rules import generate_rules
from src.preprocessing import build_basket_matrix


def _measure_call(fn, *args, **kwargs):
    """Đo thời gian thực thi (giây) và bộ nhớ đỉnh (MB) bằng tracemalloc."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / (1024.0 * 1024.0)


def run_popularity_baseline(
    train_transactions: list[set[str]],
    top_k: int = 10,
) -> pd.DataFrame:
    """Mô hình cơ sở (Baseline): gợi ý dựa trên tần suất độc lập của cặp sản phẩm phổ biến nhất.

    Không sử dụng Lift hay cắt tỉa luật; chỉ giả định ghép ngẫu nhiên giữa các mặt hàng bán chạy.
    """
    n_tx = len(train_transactions)
    item_counts: dict[str, int] = {}
    for tx in train_transactions:
        for it in tx:
            item_counts[it] = item_counts.get(it, 0) + 1

    top_items = [k for k, _ in sorted(item_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]]

    rows = []
    for i in range(len(top_items)):
        for j in range(len(top_items)):
            if i == j:
                continue
            a, b = top_items[i], top_items[j]
            sup_a = item_counts[a] / n_tx
            sup_b = item_counts[b] / n_tx
            cnt_ab = sum(1 for tx in train_transactions if a in tx and b in tx)
            sup_ab = cnt_ab / n_tx
            conf = sup_ab / sup_a if sup_a > 0 else 0.0
            lift = conf / sup_b if sup_b > 0 else 0.0
            conv = ((1 - sup_b) / (1 - conf)) if conf < 1 else float("inf")
            rows.append({
                "antecedents": frozenset([a]),
                "consequents": frozenset([b]),
                "support": sup_ab,
                "confidence": conf,
                "lift": lift,
                "conviction": conv,
            })

    return pd.DataFrame(rows).sort_values("support", ascending=False, ignore_index=True)


def benchmark_algorithms(
    train_transactions: list[set[str]],
    basket_matrix: pd.DataFrame,
    support_levels: list[float],
    max_len: int = 3,
) -> pd.DataFrame:
    """So sánh thời gian chạy và bộ nhớ đỉnh của Apriori (tự cài), FP-Growth (mlxtend) và ECLAT."""
    records = []
    for sup in support_levels:
        # 1. Apriori tự cài đặt (Python thuần)
        fi_ap, t_ap, mem_ap = _measure_call(
            apriori_scratch, train_transactions, min_support=sup, max_len=max_len
        )
        records.append({
            "Algorithm": "Apriori (Python scratch)",
            "min_support": sup,
            "n_itemsets": len(fi_ap),
            "time_sec": t_ap,
            "peak_mem_mb": mem_ap,
        })

        # 2. FP-Growth (mlxtend)
        fi_fp, t_fp, mem_fp = _measure_call(
            fpgrowth, basket_matrix, min_support=sup, use_colnames=True, max_len=max_len
        )
        records.append({
            "Algorithm": "FP-Growth (mlxtend)",
            "min_support": sup,
            "n_itemsets": len(fi_fp),
            "time_sec": t_fp,
            "peak_mem_mb": mem_fp,
        })

        # 3. ECLAT tự cài đặt (TID-bitset)
        fi_ec, t_ec, mem_ec = _measure_call(
            eclat_scratch, train_transactions, min_support=sup, max_len=max_len
        )
        records.append({
            "Algorithm": "ECLAT (TID-bitset)",
            "min_support": sup,
            "n_itemsets": len(fi_ec),
            "time_sec": t_ec,
            "peak_mem_mb": mem_ec,
        })

        # 4. Apriori (mlxtend) để đối chứng tính đúng đắn
        fi_ap_lib, t_ap_lib, mem_ap_lib = _measure_call(
            mlxtend_apriori, basket_matrix, min_support=sup, use_colnames=True, max_len=max_len
        )
        records.append({
            "Algorithm": "Apriori (mlxtend)",
            "min_support": sup,
            "n_itemsets": len(fi_ap_lib),
            "time_sec": t_ap_lib,
            "peak_mem_mb": mem_ap_lib,
        })

    return pd.DataFrame(records)


def cross_validate_rules(
    df_train: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.3,
    min_lift: float = 1.2,
    n_splits: int = 5,
    random_state: int = 42,
    max_len: int = 3,
    allowed_items: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Kiểm định chéo K-Fold theo hóa đơn trên tập Train để đo độ ổn định của luật."""
    invoices = df_train["InvoiceNo"].unique()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_rows = []
    fold_rule_sets: list[set[tuple[frozenset[str], frozenset[str]]]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(invoices), start=1):
        tr_invs = set(invoices[tr_idx])
        val_invs = set(invoices[val_idx])

        sub_tr = df_train[df_train["InvoiceNo"].isin(tr_invs)]
        sub_val = df_train[df_train["InvoiceNo"].isin(val_invs)]

        basket_tr = build_basket_matrix(sub_tr, allowed_items=allowed_items)
        fi_tr = fpgrowth(basket_tr, min_support=min_support, use_colnames=True, max_len=max_len)
        rules_tr = generate_rules(fi_tr, min_confidence=min_confidence, min_lift=min_lift)

        rule_keys = set(zip(rules_tr["antecedents"], rules_tr["consequents"])) if not rules_tr.empty else set()
        fold_rule_sets.append(rule_keys)

        # Kiểm tra độ giữ vững của luật trên validation fold
        if not rules_tr.empty:
            val_tx = [set(items) for items in sub_val.groupby("InvoiceNo")["Description"].unique()]
            n_val = len(val_tx)
            # Tính nhanh support/lift trung bình trên fold val
            tid_map: dict[str, int] = {}
            for tid, tx in enumerate(val_tx):
                bit = 1 << tid
                for it in tx:
                    tid_map[it] = tid_map.get(it, 0) | bit
            all_ones = (1 << n_val) - 1

            def bs(s: frozenset[str]) -> int:
                b = all_ones
                for it in s:
                    b &= tid_map.get(it, 0)
                    if b == 0:
                        return 0
                return b

            val_lifts = []
            retained = 0
            for r in rules_tr.itertuples(index=False):
                ba, bb = bs(r.antecedents), bs(r.consequents)
                cab = (ba & bb).bit_count()
                ca, cb = ba.bit_count(), bb.bit_count()
                if ca > 0 and cb > 0:
                    v_conf = cab / ca
                    v_lift = v_conf / (cb / n_val)
                    val_lifts.append(v_lift)
                    if v_lift > 1.0 and cab >= 2:
                        retained += 1
            mean_val_lift = float(np.mean(val_lifts)) if val_lifts else 0.0
            retention = retained / len(rules_tr)
            mean_tr_lift = float(rules_tr["lift"].mean())
            mean_tr_conf = float(rules_tr["confidence"].mean())
        else:
            mean_val_lift = 0.0
            retention = 0.0
            mean_tr_lift = 0.0
            mean_tr_conf = 0.0

        fold_rows.append({
            "fold": fold_idx,
            "n_rules": len(rules_tr),
            "train_mean_conf": mean_tr_conf,
            "train_mean_lift": mean_tr_lift,
            "val_mean_lift": mean_val_lift,
            "lift_gap": mean_tr_lift - mean_val_lift,
            "val_retention_rate": retention,
        })

    # Tính độ tương đồng Jaccard trung bình giữa các cặp fold
    jaccards = []
    for i in range(len(fold_rule_sets)):
        for j in range(i + 1, len(fold_rule_sets)):
            u = fold_rule_sets[i] | fold_rule_sets[j]
            inter = fold_rule_sets[i] & fold_rule_sets[j]
            if u:
                jaccards.append(len(inter) / len(u))

    df_cv = pd.DataFrame(fold_rows)
    summary = {
        "n_splits": n_splits,
        "mean_n_rules": float(df_cv["n_rules"].mean()),
        "std_n_rules": float(df_cv["n_rules"].std()),
        "mean_train_lift": float(df_cv["train_mean_lift"].mean()),
        "std_train_lift": float(df_cv["train_mean_lift"].std()),
        "mean_val_lift": float(df_cv["val_mean_lift"].mean()),
        "std_val_lift": float(df_cv["val_mean_lift"].std()),
        "mean_retention": float(df_cv["val_retention_rate"].mean()),
        "std_retention": float(df_cv["val_retention_rate"].std()),
        "mean_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
    }
    return df_cv, summary


def analyze_weak_rules(rules_all: pd.DataFrame) -> pd.DataFrame:
    """Phân tích lỗi/luật nhiễu: luật có confidence cao nhưng lift <= 1.1 hoặc conviction thấp."""
    if rules_all.empty:
        return pd.DataFrame()
    df = rules_all.copy()
    df["rule_type"] = np.where(
        df["lift"] < 1.0,
        "Tương quan âm (Lift < 1)",
        np.where(
            (df["lift"] < 1.2) & (df["confidence"] >= 0.3),
            "Nhiễu/phổ biến giả (Lift thấp dù Conf cao)",
            np.where(df["lift"] >= 3.0, "Luật mạnh (Lift >= 3)", "Luật hữu ích (1.2 <= Lift < 3)"),
        ),
    )
    summary = (
        df.groupby("rule_type")
        .agg(
            so_luat=("lift", "count"),
            support_tb=("support", "mean"),
            confidence_tb=("confidence", "mean"),
            lift_tb=("lift", "mean"),
            consequent_sup_tb=("consequent_support", "mean"),
        )
        .reset_index()
        .sort_values("so_luat", ascending=False)
    )
    return summary
