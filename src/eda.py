"""Khảo sát thống kê và vẽ biểu đồ EDA (KT1 - Tiêu chí 4, 5)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def run_eda(
    df_clean: pd.DataFrame,
    figures_dir: str | Path = "outputs/figures",
    tables_dir: str | Path = "outputs/tables",
) -> dict:
    """Thực hiện thống kê mô tả và sinh bộ biểu đồ EDA."""
    setup_matplotlib_style()
    fig_dir = Path(figures_dir)
    tab_dir = Path(tables_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Thống kê mô tả cho các cột số
    num_cols = ["Quantity", "UnitPrice", "TotalPrice"]
    desc_stats = df_clean[num_cols].describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc_stats.to_csv(tab_dir / "kt1_descriptive_stats.csv")

    # 2. Thống kê theo giỏ hàng (InvoiceNo)
    basket_stats = df_clean.groupby("InvoiceNo").agg(
        n_items=("Description", "nunique"),
        total_qty=("Quantity", "sum"),
        total_revenue=("TotalPrice", "sum"),
        avg_price=("UnitPrice", "mean"),
        hour=("Hour", "first"),
        day_of_week=("DayOfWeek", "first"),
    )
    basket_desc = basket_stats.describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T
    basket_desc.to_csv(tab_dir / "kt1_basket_stats.csv")

    # Biểu đồ 1: Top 15 sản phẩm xuất hiện nhiều nhất trong các giỏ hàng
    item_invoice_counts = (
        df_clean.groupby("Description")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
    )
    top15 = item_invoice_counts.head(15).sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top15.index, top15.values, color="#2563eb")
    ax.set_title("Top 15 sản phẩm xuất hiện phổ biến nhất theo số hóa đơn")
    ax.set_xlabel("Số hóa đơn chứa sản phẩm")
    ax.set_ylabel("Tên sản phẩm")
    for bar, val in zip(bars, top15.values):
        ax.text(val + top15.max() * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)
    fig.savefig(fig_dir / "eda_top15_products.png")
    plt.close(fig)

    # Biểu đồ 2: Phân bố kích thước giỏ hàng (cắt hiển thị tại 95th percentile cho dễ nhìn)
    p95 = int(np.percentile(basket_stats["n_items"], 95))
    clipped = basket_stats["n_items"].clip(upper=p95)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(clipped, bins=min(40, p95), color="#0ea5e9", edgecolor="white", alpha=0.9)
    ax.axvline(basket_stats["n_items"].median(), color="#ef4444", linestyle="--", label=f"Trung vị = {basket_stats['n_items'].median():.0f} SP")
    ax.axvline(basket_stats["n_items"].mean(), color="#f59e0b", linestyle="-.", label=f"Trung bình = {basket_stats['n_items'].mean():.1f} SP")
    ax.set_title(f"Phân bố số sản phẩm khác nhau mỗi giỏ hàng (cắt ngưỡng P95 = {p95} SP)")
    ax.set_xlabel("Số sản phẩm khác nhau trong một hóa đơn")
    ax.set_ylabel("Số lượng hóa đơn")
    ax.legend()
    fig.savefig(fig_dir / "eda_basket_size_dist.png")
    plt.close(fig)

    # Biểu đồ 3: Top 10 quốc gia theo số hóa đơn
    top_countries = (
        df_clean.groupby("Country")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top_countries.index, top_countries.values, color="#10b981")
    ax.set_title("Top 10 quốc gia theo số lượng hóa đơn (sau làm sạch)")
    ax.set_xlabel("Số hóa đơn")
    ax.set_ylabel("Quốc gia")
    for bar, val in zip(bars, top_countries.values):
        ax.text(val + top_countries.max() * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)
    fig.savefig(fig_dir / "eda_top_countries.png")
    plt.close(fig)

    # Biểu đồ 4: Xu hướng số hóa đơn và doanh thu theo tháng
    monthly = df_clean.groupby("InvoiceMonth").agg(
        n_invoices=("InvoiceNo", "nunique"),
        revenue=("TotalPrice", "sum"),
    ).sort_index()
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(monthly))
    ax1.bar(x, monthly["n_invoices"], color="#6366f1", alpha=0.8, label="Số hóa đơn")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly.index, rotation=45, ha="right")
    ax1.set_ylabel("Số hóa đơn", color="#4f46e5")
    ax1.set_xlabel("Tháng")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, monthly["revenue"] / 1000.0, color="#ef4444", marker="o", linewidth=2, label="Doanh thu (nghìn GBP)")
    ax2.set_ylabel("Doanh thu (nghìn GBP)", color="#dc2626")
    ax1.set_title("Xu hướng số lượng hóa đơn và doanh thu theo tháng (12/2010 – 12/2011)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.savefig(fig_dir / "eda_monthly_trend.png")
    plt.close(fig)

    # Biểu đồ 5: Ma trận tương quan giữa các đặc trưng cấp hóa đơn
    corr_df = basket_stats[["n_items", "total_qty", "total_revenue", "avg_price", "hour", "day_of_week"]].corr()
    corr_df.to_csv(tab_dir / "kt1_invoice_correlation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    labels = ["Số SP", "Tổng SL", "Doanh thu", "Giá TB", "Giờ mua", "Thứ"]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_df.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if abs(val) < 0.6 else "white", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Hệ số tương quan Pearson")
    ax.set_title("Tương quan giữa các đặc trưng cấp hóa đơn")
    ax.grid(False)
    fig.savefig(fig_dir / "eda_correlation_heatmap.png")
    plt.close(fig)

    # Biểu đồ 6: Bản đồ nhiệt số hóa đơn theo Thứ trong tuần × Giờ
    pivot_hd = (
        df_clean.groupby(["DayOfWeek", "Hour"])["InvoiceNo"]
        .nunique()
        .unstack(fill_value=0)
    )
    day_names = {0: "T2", 1: "T3", 2: "T4", 3: "T5", 4: "T6", 5: "T7", 6: "CN"}
    pivot_hd.index = [day_names.get(d, str(d)) for d in pivot_hd.index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(pivot_hd.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(pivot_hd.columns)))
    ax.set_xticklabels(pivot_hd.columns)
    ax.set_yticks(range(len(pivot_hd.index)))
    ax.set_yticklabels(pivot_hd.index)
    ax.set_xlabel("Giờ trong ngày")
    ax.set_ylabel("Thứ trong tuần")
    ax.set_title("Phân bố số hóa đơn theo Thứ trong tuần và Giờ giao dịch")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Số hóa đơn")
    fig.savefig(fig_dir / "eda_hour_day_heatmap.png")
    plt.close(fig)

    return {
        "n_rows": len(df_clean),
        "n_invoices": int(df_clean["InvoiceNo"].nunique()),
        "n_items": int(df_clean["Description"].nunique()),
        "avg_basket_size": float(basket_stats["n_items"].mean()),
        "median_basket_size": float(basket_stats["n_items"].median()),
        "top_item": str(item_invoice_counts.index[0]),
        "top_item_invoices": int(item_invoice_counts.iloc[0]),
        "top_item_support": float(item_invoice_counts.iloc[0] / df_clean["InvoiceNo"].nunique()),
        "date_min": str(df_clean["InvoiceDate"].min()),
        "date_max": str(df_clean["InvoiceDate"].max()),
        "corr_items_revenue": float(corr_df.loc["n_items", "total_revenue"]),
    }
