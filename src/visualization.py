"""Trực quan hóa kết quả mô hình, benchmark, mạng luật kết hợp (Yêu cầu đề tài #3, #4)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_benchmark(df_bench: pd.DataFrame, out_dir: str | Path = "outputs/figures") -> None:
    """Vẽ biểu đồ so sánh thời gian chạy và bộ nhớ đỉnh theo ngưỡng min_support."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    colors = {
        "Apriori (Python scratch)": "#ef4444",
        "Apriori (mlxtend)": "#f59e0b",
        "FP-Growth (mlxtend)": "#2563eb",
        "ECLAT (TID-bitset)": "#10b981",
    }
    markers = {
        "Apriori (Python scratch)": "o",
        "Apriori (mlxtend)": "s",
        "FP-Growth (mlxtend)": "^",
        "ECLAT (TID-bitset)": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for algo, grp in df_bench.groupby("Algorithm"):
        grp = grp.sort_values("min_support")
        axes[0].plot(
            grp["min_support"] * 100, grp["time_sec"],
            marker=markers.get(algo, "o"), linewidth=2, label=algo, color=colors.get(algo)
        )
        axes[1].plot(
            grp["min_support"] * 100, grp["peak_mem_mb"],
            marker=markers.get(algo, "o"), linewidth=2, label=algo, color=colors.get(algo)
        )

    axes[0].set_title("So sánh thời gian chạy theo ngưỡng min_support")
    axes[0].set_xlabel("Ngưỡng min_support (%)")
    axes[0].set_ylabel("Thời gian thực thi (giây)")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)

    axes[1].set_title("So sánh bộ nhớ đỉnh (peak memory) theo min_support")
    axes[1].set_xlabel("Ngưỡng min_support (%)")
    axes[1].set_ylabel("Bộ nhớ đỉnh (MB)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "benchmark_time_memory.png")
    plt.close(fig)


def plot_rules_scatter(rules: pd.DataFrame, out_dir: str | Path = "outputs/figures") -> None:
    """Biểu đồ phân tán Support vs Confidence, màu theo Lift."""
    out = Path(out_dir)
    if rules.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        rules["support"] * 100,
        rules["confidence"] * 100,
        c=rules["lift"],
        s=np.clip(rules["lift"] * 22, 20, 260),
        cmap="viridis",
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Chỉ số Lift")
    ax.set_title("Phân bố luật kết hợp: Support vs Confidence (màu & kích thước theo Lift)")
    ax.set_xlabel("Support (%)")
    ax.set_ylabel("Confidence (%)")
    fig.savefig(out / "rules_support_confidence_lift.png")
    plt.close(fig)


def plot_association_network(
    rules: pd.DataFrame,
    top_n: int = 35,
    out_dir: str | Path = "outputs/figures",
) -> None:
    """Trực quan hóa mạng luật kết hợp (directed graph) bằng NetworkX."""
    out = Path(out_dir)
    if rules.empty:
        return

    top_rules = rules.head(top_n)
    G = nx.DiGraph()

    for r in top_rules.itertuples(index=False):
        ant = ", ".join(sorted(r.antecedents))
        con = ", ".join(sorted(r.consequents))
        # Rút gọn nhãn node nếu quá dài
        ant_lbl = ant[:28] + "..." if len(ant) > 31 else ant
        con_lbl = con[:28] + "..." if len(con) > 31 else con
        G.add_edge(ant_lbl, con_lbl, weight=float(r.lift), confidence=float(r.confidence))

    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, k=1.45, iterations=80, seed=42)

    degrees = dict(G.degree())
    node_sizes = [600 + degrees[n] * 260 for n in G.nodes()]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1.0
    widths = [1.0 + 3.5 * (w / max_w) for w in edge_weights]

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=node_sizes,
        node_color="#dbeafe", edgecolors="#1d4ed8", linewidths=1.5
    )
    edges = nx.draw_networkx_edges(
        G, pos, ax=ax, arrows=True, arrowsize=14,
        edge_color=edge_weights, edge_cmap=plt.cm.plasma,
        width=widths, connectionstyle="arc3,rad=0.1", alpha=0.85,
        min_source_margin=15, min_target_margin=15,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7.5, font_weight="bold")

    sm = plt.cm.ScalarMappable(
        cmap=plt.cm.plasma,
        norm=plt.Normalize(vmin=min(edge_weights), vmax=max(edge_weights)),
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
    cbar.set_label("Chỉ số Lift của luật")

    ax.set_title(f"Mạng lưới luật kết hợp (Top {len(top_rules)} luật có Lift cao nhất)")
    ax.axis("off")
    fig.savefig(out / "association_rules_network.png")
    plt.close(fig)


def plot_tuning_heatmap(df_tune: pd.DataFrame, out_dir: str | Path = "outputs/figures") -> None:
    """Biểu đồ nhiệt kết quả Grid Search siêu tham số trên K-Fold Train."""
    out = Path(out_dir)
    if df_tune.empty:
        return

    pivot_lift = df_tune.pivot(index="min_support", columns="min_confidence", values="mean_val_lift")
    pivot_rules = df_tune.pivot(index="min_support", columns="min_confidence", values="mean_n_rules")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, piv, title, fmt, cmap in [
        (axes[0], pivot_lift, "Lift trung bình trên Validation Fold", ".2f", "YlGnBu"),
        (axes[1], pivot_rules, "Số lượng luật trung bình trên CV", ".0f", "OrRd"),
    ]:
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{s*100:.1f}%" for s in piv.index])
        ax.set_xlabel("min_confidence")
        ax.set_ylabel("min_support")
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                val = piv.values[i, j]
                ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=8.5, color="black")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.tight_layout()
    fig.savefig(out / "kt3_tuning_heatmap.png")
    plt.close(fig)


def plot_train_vs_test_lift(eval_df: pd.DataFrame, out_dir: str | Path = "outputs/figures") -> None:
    """So sánh chỉ số Lift trên tập Train vs Test chưa thấy (KT3 - Tổng quát hóa)."""
    out = Path(out_dir)
    if eval_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ok = eval_df["generalized_lift_gt_1"]
    ax.scatter(
        eval_df.loc[ok, "train_lift"], eval_df.loc[ok, "test_lift"],
        color="#10b981", alpha=0.75, label=f"Tổng quát hóa tốt (Test Lift > 1): {ok.sum()} luật"
    )
    if (~ok).any():
        ax.scatter(
            eval_df.loc[~ok, "train_lift"], eval_df.loc[~ok, "test_lift"],
            color="#ef4444", alpha=0.75, label=f"Suy giảm trên Test: {(~ok).sum()} luật"
        )
    max_val = max(eval_df["train_lift"].max(), eval_df["test_lift"].max()) * 1.05
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="Đường lý tưởng (Train = Test)")
    ax.axhline(1.0, color="#64748b", linestyle=":", label="Ngưỡng độc lập (Lift = 1.0)")
    ax.set_xlabel("Lift trên tập Train")
    ax.set_ylabel("Lift trên tập Test (20% tương lai)")
    ax.set_title("Đánh giá khả năng tổng quát hóa: Lift trên Train vs Test")
    ax.legend(fontsize=8.5)
    fig.savefig(out / "kt3_train_vs_test_lift.png")
    plt.close(fig)


def plot_ablation_comparison(df_ablation: pd.DataFrame, out_dir: str | Path = "outputs/figures") -> None:
    """Biểu đồ so sánh các cấu hình ablation (KT3)."""
    out = Path(out_dir)
    if df_ablation.empty:
        return

    short_labels = [s.split(".")[0] + "." for s in df_ablation["Cau_Hinh"]]
    x = np.arange(len(short_labels))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].bar(x - 0.18, df_ablation["Lift_Train_TB"], width=0.35, color="#3b82f6", label="Lift TB (Train)")
    axes[0].bar(x + 0.18, df_ablation["Lift_Test_TB"], width=0.35, color="#10b981", label="Lift TB (Test)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Chỉ số Lift trung bình")
    axes[0].set_title("So sánh Lift trung bình giữa các cấu hình (Ablation)")
    axes[0].legend()

    axes[1].bar(x, df_ablation["Ty_Le_Tong_Quat_Test"] * 100, color="#6366f1", width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels)
    axes[1].set_ylabel("Tỷ lệ luật giữ Test Lift > 1 (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Tỷ lệ luật tổng quát hóa trên tập Test theo cấu hình")
    for i, val in enumerate(df_ablation["Ty_Le_Tong_Quat_Test"] * 100):
        axes[1].text(i, val + 2, f"{val:.1f}%", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out / "kt3_ablation_comparison.png")
    plt.close(fig)
