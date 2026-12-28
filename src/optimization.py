"""KT3: Nghiên cứu cải tiến (ablation), tìm kiếm siêu tham số trên CV và đánh giá tổng quát hóa trên Test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

from src.preprocessing import clean_online_retail, split_transactions_by_time, build_transactions, build_basket_matrix
from src.association_rules import generate_rules, evaluate_rules_on_test
from src.modeling import cross_validate_rules


def tune_hyperparameters_cv(
    df_train: pd.DataFrame,
    support_grid: list[float],
    conf_grid: list[float],
    min_lift: float = 1.2,
    allowed_items: set[str] | None = None,
    max_len: int = 3,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Tìm kiếm lưới (Grid Search) siêu tham số min_support & min_confidence trên K-Fold Train (KHÔNG chạm Test)."""
    rows = []
    for sup in support_grid:
        for conf in conf_grid:
            _, summary = cross_validate_rules(
                df_train=df_train,
                min_support=sup,
                min_confidence=conf,
                min_lift=min_lift,
                n_splits=n_splits,
                random_state=random_state,
                max_len=max_len,
                allowed_items=allowed_items,
            )
            # Điểm tổng hợp cân bằng: độ giữ vững × trung bình Lift (với điều kiện có >= 15 luật)
            penalty = 1.0 if summary["mean_n_rules"] >= 15 else summary["mean_n_rules"] / 15.0
            score = summary["mean_retention"] * summary["mean_val_lift"] * penalty
            rows.append({
                "min_support": sup,
                "min_confidence": conf,
                "mean_n_rules": summary["mean_n_rules"],
                "mean_train_lift": summary["mean_train_lift"],
                "mean_val_lift": summary["mean_val_lift"],
                "std_val_lift": summary["std_val_lift"],
                "mean_retention": summary["mean_retention"],
                "mean_jaccard": summary["mean_jaccard"],
                "composite_score": score,
            })
    return pd.DataFrame(rows).sort_values("composite_score", ascending=False, ignore_index=True)


def run_ablation_study(
    df_raw: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.3,
    min_lift: float = 1.2,
    max_len: int = 3,
) -> pd.DataFrame:
    """So sánh ablation cùng điều kiện (cùng cách chia thời gian 80/20, cùng chỉ số)."""
    configs = [
        ("A. Chỉ lọc hủy & <=0 (giữ mã phí ship)", None, False, 2),
        ("B. Loại thêm mã phi sản phẩm (POST, DOT, M...)", None, True, 2),
        ("C. Phân khúc riêng thị trường United Kingdom", "United Kingdom", True, 2),
        ("D. Phân khúc riêng thị trường France", "France", True, 2),
        ("E. Phân khúc riêng thị trường Germany", "Germany", True, 2),
    ]

    rows = []
    for label, country, drop_np, min_bs in configs:
        df_c, _ = clean_online_retail(
            df_raw,
            country_filter=country,
            min_basket_size=min_bs,
            drop_non_products=drop_np,
        )
        df_tr, df_te = split_transactions_by_time(df_c, train_ratio=0.8)
        top_items = set(df_tr["Description"].value_counts().head(250).index)
        basket_tr = build_basket_matrix(df_tr, allowed_items=top_items)
        fi = fpgrowth(basket_tr, min_support=min_support, use_colnames=True, max_len=max_len)
        rules = generate_rules(fi, min_confidence=min_confidence, min_lift=min_lift)
        test_tx = build_transactions(df_te)
        eval_df = evaluate_rules_on_test(rules, test_tx)

        if not rules.empty and not eval_df.empty:
            n_rules = len(rules)
            train_lift_mean = float(rules["lift"].mean())
            test_lift_mean = float(eval_df["test_lift"].mean())
            retention = float(eval_df["generalized_lift_gt_1"].mean())
            avg_conf = float(rules["confidence"].mean())
            # Đếm luật dính mã phi sản phẩm để chứng minh hiệu quả làm sạch
            non_prod_hits = int(
                eval_df["antecedents"].str.contains("POSTAGE|MANUAL|DOTCOM", case=False, na=False).sum()
                + eval_df["consequents"].str.contains("POSTAGE|MANUAL|DOTCOM", case=False, na=False).sum()
            )
        else:
            n_rules = 0
            train_lift_mean = 0.0
            test_lift_mean = 0.0
            retention = 0.0
            avg_conf = 0.0
            non_prod_hits = 0

        rows.append({
            "Cau_Hinh": label,
            "So_Hoa_Don_Train": int(df_tr["InvoiceNo"].nunique()),
            "So_Hoa_Don_Test": int(df_te["InvoiceNo"].nunique()),
            "So_Luat": n_rules,
            "Confidence_Train_TB": avg_conf,
            "Lift_Train_TB": train_lift_mean,
            "Lift_Test_TB": test_lift_mean,
            "Ty_Le_Tong_Quat_Test": retention,
            "Luat_Chua_Phi_Ship": non_prod_hits,
        })

    return pd.DataFrame(rows)
