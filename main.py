"""Điểm chạy duy nhất tái lập toàn bộ quy trình KT1 -> KT2 -> KT3 -> KT4.

Chạy:
    python main.py
"""

from __future__ import annotations

import random
from pathlib import Path
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

from src.data_loader import load_raw_data, build_data_dictionary, audit_data_quality
from src.preprocessing import (
    clean_online_retail,
    split_transactions_by_time,
    build_transactions,
    build_basket_matrix,
)
from src.eda import run_eda
from src.association_rules import generate_rules, format_rules_for_export, evaluate_rules_on_test
from src.modeling import (
    run_popularity_baseline,
    benchmark_algorithms,
    cross_validate_rules,
    analyze_weak_rules,
)
from src.optimization import tune_hyperparameters_cv, run_ablation_study
from src.visualization import (
    plot_benchmark,
    plot_rules_scatter,
    plot_association_network,
    plot_tuning_heatmap,
    plot_train_vs_test_lift,
    plot_ablation_comparison,
)

SEED = 42
TOP_N_ITEMS = 250  # Giới hạn 250 sản phẩm phổ biến nhất từ tập Train để benchmark Apriori thuần Python ổn định và tránh thưa hóa cực đoan


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    set_seed(SEED)
    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    reports_dir = Path("outputs/reports")
    for d in (tables_dir, figures_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHAN TICH GIO HANG - ONLINE RETAIL (UCI) | SEED =", SEED)
    print("=" * 72)

    # ------------------------------------------------------------------
    # KT1: Tai du lieu, kiem toan chat luong, EDA, tien xu ly, chia tap
    # ------------------------------------------------------------------
    print("\n[KT1] Dang tai du lieu Online Retail...")
    df_raw = load_raw_data("data/raw")
    print(f"      -> Da tai {len(df_raw):,} dong, {df_raw.shape[1]} cot.")

    data_dict = build_data_dictionary()
    data_dict.to_csv(tables_dir / "kt1_data_dictionary.csv", index=False)

    audit_df = audit_data_quality(df_raw)
    audit_df.to_csv(tables_dir / "kt1_data_quality_audit.csv", index=False)

    # Lam sach toan bo de EDA & split (chua loc theo quoc gia de so sanh)
    df_clean_all, clean_summary_all = clean_online_retail(
        df_raw, country_filter=None, min_basket_size=2, drop_non_products=True
    )
    clean_summary_all.to_csv(tables_dir / "kt1_cleaning_before_after.csv", index=False)

    print("[KT1] Dang chay EDA & sinh bieu do...")
    eda_stats = run_eda(df_clean_all, figures_dir=figures_dir, tables_dir=tables_dir)
    print(f"      -> Sau lam sach: {eda_stats['n_rows']:,} dong | {eda_stats['n_invoices']:,} hoa don | {eda_stats['n_items']:,} san pham.")

    # Tap chinh: thi truong United Kingdom (chiem ~90% du lieu, hanh vi dong nhat)
    df_uk, uk_summary = clean_online_retail(
        df_raw, country_filter="United Kingdom", min_basket_size=2, drop_non_products=True
    )
    uk_summary.to_csv(tables_dir / "kt1_cleaning_uk.csv", index=False)

    # Chia Train/Test theo thoi gian hoa don (80% som -> Train, 20% muon -> Test)
    df_train, df_test = split_transactions_by_time(df_uk, train_ratio=0.8)
    # CHI chon top_n san pham tren tap TRAIN (khong dung Test -> tranh ro ri du lieu)
    top_items_train = set(df_train["Description"].value_counts().head(TOP_N_ITEMS).index)

    train_tx_full = build_transactions(df_train)
    train_tx = [tx & top_items_train for tx in train_tx_full]
    train_tx = [tx for tx in train_tx if len(tx) >= 1]
    test_tx = build_transactions(df_test)

    basket_train = build_basket_matrix(df_train, allowed_items=top_items_train)
    print(
        f"[KT1] Chia theo thoi gian (UK): Train = {df_train['InvoiceNo'].nunique():,} hoa don "
        f"| Test = {df_test['InvoiceNo'].nunique():,} hoa don | Ma tran Train = {basket_train.shape}"
    )

    # ------------------------------------------------------------------
    # KT2: Baseline, Benchmark Apriori vs FP-Growth vs ECLAT, CV, Error analysis
    # ------------------------------------------------------------------
    print("\n[KT2] Dang chay Baseline (Popularity pairing)...")
    baseline_rules = run_popularity_baseline(train_tx, top_k=10)
    baseline_export = format_rules_for_export(baseline_rules, top_n=20)
    baseline_export.to_csv(tables_dir / "kt2_baseline_rules.csv", index=False)
    print(f"      -> Baseline Lift TB = {baseline_rules['lift'].mean():.3f} | Confidence TB = {baseline_rules['confidence'].mean():.3f}")

    print("[KT2] Dang benchmark Apriori (scratch), Apriori (mlxtend), FP-Growth, ECLAT...", flush=True)
    support_levels = [0.05, 0.04, 0.03, 0.025, 0.02]
    df_bench = benchmark_algorithms(train_tx, basket_train, support_levels=support_levels, max_len=3)
    df_bench.to_csv(tables_dir / "kt2_algorithm_benchmark.csv", index=False)
    plot_benchmark(df_bench, out_dir=figures_dir)

    # Kiem tra tinh dung dan: so sanh so tap pho bien giua Apriori tu cai va FP-Growth o min_support=0.03
    check_sup = 0.03
    sub_check = df_bench[df_bench["min_support"] == check_sup].set_index("Algorithm")["n_itemsets"]
    print(f"      -> Kiem tra n_itemsets o min_support={check_sup}: {sub_check.to_dict()}")

    # Kiem dinh cheo K-Fold 5 tren Train (cau hinh khoi dau)
    init_sup, init_conf, init_lift = 0.02, 0.30, 1.2
    print(f"[KT2] Dang chay 5-Fold CV tren Train (sup={init_sup}, conf={init_conf}, lift={init_lift})...")
    df_cv_init, cv_init_summary = cross_validate_rules(
        df_train,
        min_support=init_sup,
        min_confidence=init_conf,
        min_lift=init_lift,
        n_splits=5,
        random_state=SEED,
        max_len=3,
        allowed_items=top_items_train,
    )
    df_cv_init.to_csv(tables_dir / "kt2_cv_initial_results.csv", index=False)

    # Sinh luat tren toan bo tap Train de phan tich loi / luat nhieu
    fi_init = fpgrowth(basket_train, min_support=init_sup, use_colnames=True, max_len=3)
    rules_all_no_lift = generate_rules(fi_init, min_confidence=0.2, min_lift=0.0)
    weak_summary = analyze_weak_rules(rules_all_no_lift)
    weak_summary.to_csv(tables_dir / "kt2_error_weak_rules_analysis.csv", index=False)

    # ------------------------------------------------------------------
    # KT3: Ablation, Grid Search sieu tham so (chi tren Train CV), Test cuoi
    # ------------------------------------------------------------------
    print("\n[KT3] Dang chay Ablation study...")
    df_ablation = run_ablation_study(
        df_raw, min_support=0.02, min_confidence=0.30, min_lift=1.2, max_len=3
    )
    df_ablation.to_csv(tables_dir / "kt3_ablation_study.csv", index=False)
    plot_ablation_comparison(df_ablation, out_dir=figures_dir)

    print("[KT3] Dang chay Grid Search sieu tham so (min_support x min_confidence) tren 5-Fold Train CV...")
    support_grid = [0.015, 0.02, 0.025, 0.03]
    conf_grid = [0.25, 0.35, 0.45, 0.55]
    df_tune = tune_hyperparameters_cv(
        df_train,
        support_grid=support_grid,
        conf_grid=conf_grid,
        min_lift=1.2,
        allowed_items=top_items_train,
        max_len=3,
        n_splits=5,
        random_state=SEED,
    )
    df_tune.to_csv(tables_dir / "kt3_hyperparameter_tuning_cv.csv", index=False)
    plot_tuning_heatmap(df_tune, out_dir=figures_dir)

    best_cfg = df_tune.iloc[0]
    best_sup = float(best_cfg["min_support"])
    best_conf = float(best_cfg["min_confidence"])
    print(
        f"      -> Cau hinh toi uu (tu Train CV): min_support={best_sup}, min_confidence={best_conf} "
        f"| Val Lift={best_cfg['mean_val_lift']:.3f} | Retention={best_cfg['mean_retention']*100:.1f}%"
    )

    # Huan luyen mo hinh cuoi tren toan bo Train & danh gia 1 lan tren Test giu lai
    fi_final = fpgrowth(basket_train, min_support=best_sup, use_colnames=True, max_len=3)
    rules_final = generate_rules(fi_final, min_confidence=best_conf, min_lift=1.2)
    format_rules_for_export(rules_final).to_csv(tables_dir / "kt4_final_rules_full.csv", index=False)
    format_rules_for_export(rules_final, top_n=25).to_csv(tables_dir / "kt4_final_top25_rules.csv", index=False)

    eval_test = evaluate_rules_on_test(rules_final, test_tx)
    eval_test.to_csv(tables_dir / "kt3_final_test_evaluation.csv", index=False)

    # Bieu do luat, mang luoi luat ket hop, Train vs Test
    plot_rules_scatter(rules_final, out_dir=figures_dir)
    plot_association_network(rules_final, top_n=35, out_dir=figures_dir)
    plot_train_vs_test_lift(eval_test, out_dir=figures_dir)

    # Tao bang so sanh tong hop Baseline vs Mo hinh dau (KT2) vs Mo hinh toi uu (KT3)
    eval_init = evaluate_rules_on_test(generate_rules(fi_init, min_confidence=init_conf, min_lift=init_lift), test_tx)
    comparison = pd.DataFrame([
        {
            "Mo_Hinh": "Baseline (Ghép cặp top-10 phổ biến)",
            "min_support": np.nan,
            "min_confidence": np.nan,
            "So_Luat": len(baseline_rules),
            "Confidence_Train_TB": float(baseline_rules["confidence"].mean()),
            "Lift_Train_TB": float(baseline_rules["lift"].mean()),
            "Lift_Test_TB": np.nan,
            "Ty_Le_Tong_Quat_Test": np.nan,
        },
        {
            "Mo_Hinh": "KT2 - FP-Growth (cấu hình ban đầu)",
            "min_support": init_sup,
            "min_confidence": init_conf,
            "So_Luat": len(eval_init),
            "Confidence_Train_TB": float(eval_init["train_confidence"].mean()) if not eval_init.empty else 0.0,
            "Lift_Train_TB": float(eval_init["train_lift"].mean()) if not eval_init.empty else 0.0,
            "Lift_Test_TB": float(eval_init["test_lift"].mean()) if not eval_init.empty else 0.0,
            "Ty_Le_Tong_Quat_Test": float(eval_init["generalized_lift_gt_1"].mean()) if not eval_init.empty else 0.0,
        },
        {
            "Mo_Hinh": "KT3 - FP-Growth (tối ưu trên Train CV)",
            "min_support": best_sup,
            "min_confidence": best_conf,
            "So_Luat": len(eval_test),
            "Confidence_Train_TB": float(eval_test["train_confidence"].mean()) if not eval_test.empty else 0.0,
            "Lift_Train_TB": float(eval_test["train_lift"].mean()) if not eval_test.empty else 0.0,
            "Lift_Test_TB": float(eval_test["test_lift"].mean()) if not eval_test.empty else 0.0,
            "Ty_Le_Tong_Quat_Test": float(eval_test["generalized_lift_gt_1"].mean()) if not eval_test.empty else 0.0,
        },
    ])
    comparison.to_csv(tables_dir / "kt4_final_comparison.csv", index=False)

    print("\n" + "=" * 72)
    print("HOAN TAT TOAN BO QUY TRINH!")
    print(f" - So luat cuoi cung: {len(rules_final)}")
    if not eval_test.empty:
        print(f" - Lift TB (Train): {eval_test['train_lift'].mean():.3f} | Lift TB (Test): {eval_test['test_lift'].mean():.3f}")
        print(f" - Ty le luat giu Test Lift > 1: {eval_test['generalized_lift_gt_1'].mean()*100:.1f}%")
    print(f" - Bang CSV: {tables_dir.resolve()}")
    print(f" - Bieu do PNG: {figures_dir.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
