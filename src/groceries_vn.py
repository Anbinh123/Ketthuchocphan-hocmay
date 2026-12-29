"""Phân tích giỏ hàng thực phẩm hằng ngày cho người Việt (Groceries – 9.835 hóa đơn).

Ánh xạ 1-1 toàn bộ sản phẩm sang tiếng Việt thân thuộc (khớp báo cáo Nhóm 23 – ICTU),
thực hiện Hold-out 80/20 (random_state=42), chỉ fit TransactionEncoder trên Train,
benchmark thời gian & bộ nhớ đỉnh cho Apriori (Python), ECLAT (TID-bitset) và FP-Growth (mlxtend),
và xuất dữ liệu JSON/CSV cho web demo siêu thị Việt.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.model_selection import train_test_split

from src.apriori_scratch import apriori_scratch
from src.eclat_scratch import eclat_scratch
from src.association_rules import generate_rules, evaluate_rules_on_test

SEED = 42

# Từ điển Việt hóa sản phẩm quen thuộc với người Việt (khớp báo cáo Nhóm 23 – ICTU)
VN_NAMES: dict[str, str] = {
    "whole milk": "Sữa tươi nguyên kem",
    "other vegetables": "Rau xanh các loại",
    "rolls/buns": "Bánh mì / Bánh cuộn",
    "soda": "Nước ngọt có ga",
    "yogurt": "Sữa chua",
    "bottled water": "Nước suối đóng chai",
    "root vegetables": "Rau củ (củ quả)",
    "tropical fruit": "Trái cây nhiệt đới",
    "shopping bags": "Túi mua hàng",
    "sausage": "Xúc xích",
    "pastry": "Bánh ngọt",
    "citrus fruit": "Trái cây có múi (cam, chanh)",
    "bottled beer": "Bia đóng chai",
    "newspapers": "Báo giấy",
    "canned beer": "Bia lon",
    "pip fruit": "Trái cây ăn quả (táo, lê)",
    "fruit/vegetable juice": "Nước ép trái cây & rau củ",
    "whipped/sour cream": "Kem tươi / Kem chua",
    "brown bread": "Bánh mì nguyên cám",
    "domestic eggs": "Trứng gà ta",
    "frankfurter": "Xúc xích hun khói",
    "margarine": "Bơ thực vật",
    "coffee": "Cà phê",
    "pork": "Thịt heo (thịt lợn)",
    "butter": "Bơ lạt",
    "curd": "Sữa chua đặc / Phô mai tươi",
    "beef": "Thịt bò",
    "napkins": "Giấy ăn / Khăn giấy",
    "chocolate": "Sô-cô-la",
    "frozen vegetables": "Rau củ đông lạnh",
    "chicken": "Thịt gà",
    "white bread": "Bánh mì trắng",
    "cream cheese": "Phô mai kem",
    "waffles": "Bánh quế",
    "salty snack": "Bim bim / Đồ ăn vặt mặn",
    "long life bakery product": "Bánh đóng gói bảo quản lâu",
    "dessert": "Món tráng miệng",
    "sugar": "Đường trắng",
    "uht-milk": "Sữa tiệt trùng (hộp)",
    "berries": "Quả mọng (dâu, việt quất)",
    "hamburger meat": "Thịt xay",
    "frozen meals": "Đồ ăn chế biến sẵn đông lạnh",
    "hygiene articles": "Đồ dùng vệ sinh cá nhân",
    "onions": "Hành tây / Hành củ",
    "specialty chocolate": "Sô-cô-la cao cấp",
    "candy": "Kẹo ngọt",
    "misc. beverages": "Đồ uống khác",
    "frozen fish": "Cá đông lạnh",
    "oil": "Dầu ăn",
    "butter milk": "Sữa bơ lên men",
    "specialty bar": "Thanh ngũ cốc / Năng lượng",
    "pickled vegetables": "Rau củ muối chua",
    "beverages": "Đồ uống tổng hợp",
    "ham": "Thịt nguội (giăm bông)",
    "meat": "Thịt tươi các loại",
    "ice cream": "Kem lạnh",
    "hard cheese": "Phô mai cứng",
    "sliced cheese": "Phô mai lát",
    "cat food": "Thức ăn cho mèo",
    "grapes": "Nho tươi",
    "chewing gum": "Kẹo cao su",
    "detergent": "Bột giặt / Nước giặt",
    "red/blush wine": "Rượu vang đỏ",
    "white wine": "Rượu vang trắng",
    "baking powder": "Bột nở làm bánh",
    "dishes": "Chén đĩa gia dụng",
    "flour": "Bột mì",
    "pot plants": "Cây cảnh để bàn",
    "soft cheese": "Phô mai mềm",
    "processed cheese": "Phô mai chế biến",
    "herbs": "Rau thơm / Gia vị tươi",
    "pasta": "Mì Ý / Mì sợi",
    "canned fish": "Cá hộp",
    "seasonal products": "Sản phẩm theo mùa",
    "cake bar": "Bánh bông lan thanh",
    "packaged fruit/vegetables": "Rau củ / trái cây đóng gói",
    "mustard": "Mù tạt",
    "frozen potato products": "Khoai tây đông lạnh",
    "condensed milk": "Sữa đặc có đường",
    "spread cheese": "Phô mai phết bánh mì",
    "liquor": "Rượu mạnh",
    "pet care": "Đồ chăm sóc thú cưng",
    "dog food": "Thức ăn cho chó",
    "rice": "Gạo tẻ",
    "salt": "Muối ăn",
    "tea": "Trà túi lọc / Trà khô",
    "instant food products": "Mì ăn liền / Thực phẩm ăn liền",
    "cling film/bags": "Màng bọc thực phẩm / Túi zip",
    "kitchen towels": "Giấy lau bếp",
    "toilet cleaner": "Nước tẩy rửa nhà vệ sinh",
    "dish cleaner": "Nước rửa chén",
    "female sanitary products": "Đồ vệ sinh phụ nữ",
    "male cosmetics": "Mỹ phẩm nam",
    "dental care": "Chăm sóc răng miệng (kem đánh răng)",
    "soap": "Xà phòng tắm",
    "skin care": "Chăm sóc da",
    "hair spray": "Xịt tóc",
    "spices": "Gia vị nấu ăn",
    "soups": "Súp đóng hộp / gói",
    "sauces": "Nước sốt / Tương",
    "vinegar": "Giấm ăn",
    "mayonnaise": "Sốt mayonnaise",
    "jam": "Mứt trái cây",
    "honey": "Mật ong",
    "cereal": "Ngũ cốc ăn sáng",
    "popcorn": "Bỏng ngô",
    "nuts/prunes": "Hạt dinh dưỡng / Mận khô",
    "sweet spreads": "Bơ / Kem phết ngọt",
    "light bulbs": "Bóng đèn",
    "candles": "Nến thơm",
    "flower (seeds)": "Hạt giống hoa",
    "roll products": "Cuộn giấy vệ sinh",
    "house keeping products": "Đồ dùng dọn nhà",
    "cleaner": "Nước lau sàn / tẩy rửa",
    "softener": "Nước xả vải",
    "cookware": "Xoong nồi / Đồ nấu bếp",
    "kitchen utensil": "Dụng cụ nhà bếp",
    "abrasive cleaner": "Kem tẩy đa năng",
    "bathroom cleaner": "Nước rửa nhà tắm",
    "frozen dessert": "Món tráng miệng đông lạnh",
    "sparkling wine": "Rượu vang sủi",
    "prosecco": "Rượu sủi nhẹ",
    "brandy": "Rượu Brandy",
    "whisky": "Rượu Whisky",
    "rum": "Rượu Rum",
    "liquor (appetizer)": "Rượu khai vị",
    "cocoa drinks": "Thức uống ca cao",
    "instant coffee": "Cà phê hòa tan",
    "semi-finished bread": "Bánh mì nướng dở",
    "specialty bread": "Bánh mì đặc biệt",
    "zwieback": "Bánh quy nướng giòn",
    "specialty vegetables": "Rau đặc sản",
    "organic sausage": "Xúc xích hữu cơ",
    "turkey": "Thịt gà tây",
    "liver loaf": "Pa-tê gan",
    "curd cheese": "Phô mai tươi",
    "frozen chicken": "Gà đông lạnh",
    "canned vegetables": "Rau củ đóng hộp",
    "canned fruit": "Trái cây đóng hộp",
    "dried fruit": "Trái cây sấy khô",
    "potato products": "Sản phẩm từ khoai tây",
    "salad dressing": "Sốt trộn salad",
    "ketchup": "Tương cà",
    "syrup": "Si-rô",
    "fish": "Cá tươi",
    "artif. sweetener": "Đường ăn kiêng",
    "pudding powder": "Bột làm bánh pudding",
    "snack products": "Đồ ăn vặt",
    "nut snack": "Hạt ăn vặt",
    "tidbits": "Món khai vị nhỏ",
    "cream": "Kem béo",
    "specialty fat": "Chất béo nấu ăn",
    "chocolate marshmallow": "Kẹo dẻo phủ sô-cô-la",
    "organic products": "Sản phẩm hữu cơ",
    "baby food": "Thực phẩm cho bé",
    "baby cosmetics": "Đồ chăm sóc cho bé",
    "rubbing alcohol": "Cồn sát khuẩn",
    "decalcifier": "Chất tẩy cặn",
    "bags": "Túi xách / Túi đựng",
    "photo/film": "Phim / Rửa ảnh",
    "sound storage medium": "Thiết bị lưu trữ âm thanh",
    "preservation products": "Đồ bảo quản thực phẩm",
    "ready soups": "Canh / Súp ăn liền",
    "make up remover": "Nước tẩy trang",
    "finished products": "Thành phẩm ăn liền",
    "specialty cheese": "Phô mai đặc sản",
    "flower soil/fertilizer": "Đất / Phân bón cây",
    "frozen fruits": "Trái cây đông lạnh",
    "liqueur": "Rượu mùi",
    "tea": "Trà",
}

# Phân nhóm ngành hàng siêu thị Việt (icon + màu)
def get_category(raw_name: str) -> tuple[str, str]:
    n = raw_name.lower()
    if any(k in n for k in ["milk", "yogurt", "cream", "butter", "cheese", "curd", "margarine", "eggs"]):
        return "Sữa, trứng & bơ", "🥛"
    if any(k in n for k in ["vegetable", "fruit", "berries", "onions", "grapes", "herbs", "salad"]):
        return "Rau củ & trái cây tươi", "🥬"
    if any(k in n for k in ["meat", "pork", "beef", "chicken", "sausage", "frankfurter", "ham", "fish", "turkey", "liver"]):
        return "Thịt, cá & đồ nguội", "🥩"
    if any(k in n for k in ["bread", "rolls", "pastry", "waffle", "cake", "bakery", "zwieback", "dessert", "pasta", "rice", "flour", "cereal", "instant"]):
        return "Bánh mì, ngũ cốc & đồ khô", "🥖"
    if any(k in n for k in ["water", "soda", "juice", "beer", "wine", "coffee", "tea", "beverage", "cocoa", "liquor", "whisky", "rum", "brandy", "prosecco"]):
        return "Nước giải khát & đồ uống", "🥤"
    if any(k in n for k in ["chocolate", "candy", "snack", "popcorn", "gum", "ice cream", "sweet", "jam", "honey", "nut", "sugar", "spices", "oil", "salt", "sauce", "vinegar", "ketchup", "mayonnaise", "mustard"]):
        return "Gia vị & đồ ăn vặt", "🍿"
    return "Gia dụng & tiện ích", "🧺"


def vn_label(raw_name: str) -> str:
    return VN_NAMES.get(raw_name.lower().strip(), raw_name.title())


def load_groceries(path: str | Path = "data/raw/groceries.csv") -> list[list[str]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    baskets: list[list[str]] = []
    for line in lines:
        if not line.strip():
            continue
        # Loại trùng sản phẩm trong cùng một hóa đơn bằng dict.fromkeys (giữ thứ tự ổn định)
        items = list(dict.fromkeys(x.strip() for x in line.split(",") if x.strip()))
        if items:
            baskets.append(items)
    return baskets


def _measure(fn, *args, **kwargs):
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, round(elapsed, 4), round(peak / (1024.0 * 1024.0), 3)


def build_vn_groceries_outputs(out_dir: str | Path = "outputs/groceries_vn") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_baskets = load_groceries()
    n_total = len(raw_baskets)
    all_counts = Counter(it for b in raw_baskets for it in b)
    n_items = len(all_counts)
    sizes = [len(b) for b in raw_baskets]
    single_count = sum(1 for s in sizes if s < 2)

    # Lọc bỏ giỏ chỉ có 1 món (khớp báo cáo mục 3.3–3.4)
    valid_baskets = [b for b in raw_baskets if len(b) >= 2]

    # Chia Hold-out 80/20 (random_state = 42)
    train_baskets, test_baskets = train_test_split(
        valid_baskets, test_size=0.20, random_state=SEED
    )

    # Chỉ fit TransactionEncoder trên tập Train (tránh rò rỉ dữ liệu)
    te = TransactionEncoder()
    df_train = pd.DataFrame(
        te.fit(train_baskets).transform(train_baskets),
        columns=te.columns_,
    )
    train_sets = [set(b) for b in train_baskets]
    test_sets = [set(b) for b in test_baskets]

    # Benchmark thực tế Apriori (Python), ECLAT (TID-bitset), FP-Growth (mlxtend)
    support_levels = [0.05, 0.02, 0.01, 0.008, 0.005]
    bench_rows = []
    for sup in support_levels:
        fi_ap, t_ap, m_ap = _measure(apriori_scratch, train_sets, min_support=sup, max_len=3)
        fi_ec, t_ec, m_ec = _measure(eclat_scratch, train_sets, min_support=sup, max_len=3)
        fi_fp, t_fp, m_fp = _measure(fpgrowth, df_train, min_support=sup, use_colnames=True, max_len=3)
        bench_rows.append({
            "min_support": sup,
            "n_itemsets": int(len(fi_fp)),
            "apriori_time_s": t_ap,
            "apriori_mem_mb": m_ap,
            "apriori_itemsets": int(len(fi_ap)),
            "eclat_time_s": t_ec,
            "eclat_mem_mb": m_ec,
            "eclat_itemsets": int(len(fi_ec)),
            "fpgrowth_time_s": t_fp,
            "fpgrowth_mem_mb": m_fp,
            "fpgrowth_itemsets": int(len(fi_fp)),
        })

    # Khai phá tập luật chính trên Train bằng FP-Growth
    # Xuất cả bộ rộng (min_lift=1.2, min_conf=0.18) để demo gợi ý phong phú,
    # và gắn cờ đánh dấu bộ chuẩn báo cáo (min_conf=0.25, min_lift=1.30 / 1.50).
    fi_main = fpgrowth(df_train, min_support=0.008, use_colnames=True, max_len=3)
    rules_df = generate_rules(fi_main, min_confidence=0.18, min_lift=1.20)
    eval_df = evaluate_rules_on_test(rules_df, test_sets)

    # Chuyển đổi sang JSON thân thiện với giao diện tiếng Việt
    rules_json = []
    for i in range(len(rules_df)):
        r = rules_df.iloc[i]
        e = eval_df.iloc[i]
        ant_raw = sorted(r["antecedents"])
        con_raw = sorted(r["consequents"])
        ant_vn = [vn_label(x) for x in ant_raw]
        con_vn = [vn_label(x) for x in con_raw]
        conf = float(r["confidence"])
        lift = float(r["lift"])
        conv = float(r["conviction"]) if np.isfinite(r["conviction"]) else 99.0
        rules_json.append({
            "ant_raw": ant_raw,
            "con_raw": con_raw,
            "ant_vn": ant_vn,
            "con_vn": con_vn,
            "ant_text": ", ".join(ant_vn),
            "con_text": ", ".join(con_vn),
            "support": round(float(r["support"]), 5),
            "confidence": round(conf, 4),
            "lift": round(lift, 4),
            "conviction": round(conv, 4),
            "test_support": round(float(e["test_support"]), 5),
            "test_confidence": round(float(e["test_confidence"]), 4),
            "test_lift": round(float(e["test_lift"]), 4),
            "generalized": bool(e["generalized_lift_gt_1"]),
            "in_report_base": bool(conf >= 0.25 and lift >= 1.30),
            "in_report_opt": bool(conf >= 0.25 and lift >= 1.50),
        })

    # Danh sách sản phẩm tiếng Việt kèm danh mục siêu thị & tần suất thực tế
    products_json = []
    rule_freq: Counter[str] = Counter()
    for r in rules_json:
        for it in r["ant_raw"] + r["con_raw"]:
            rule_freq[it] += 1

    for raw_name, cnt in all_counts.most_common():
        cat, icon = get_category(raw_name)
        products_json.append({
            "raw": raw_name,
            "name": vn_label(raw_name),
            "category": cat,
            "icon": icon,
            "count": int(cnt),
            "support": round(cnt / n_total, 4),
            "rule_count": int(rule_freq.get(raw_name, 0)),
        })

    # Thống kê tổng hợp
    report_base = [r for r in rules_json if r["in_report_base"]]
    report_opt = [r for r in rules_json if r["in_report_opt"]]
    stats = {
        "total_baskets": n_total,
        "unique_items": n_items,
        "single_item_baskets": single_count,
        "valid_baskets": len(valid_baskets),
        "train_baskets": len(train_baskets),
        "test_baskets": len(test_baskets),
        "avg_basket_size": round(float(np.mean(sizes)), 2),
        "std_basket_size": round(float(np.std(sizes)), 2),
        "median_basket_size": float(np.median(sizes)),
        "max_basket_size": int(np.max(sizes)),
        "sparsity_pct": round((1 - sum(sizes) / (n_total * n_items)) * 100, 2),
        "total_rules_demo": len(rules_json),
        "rules_conf25_lift130": len(report_base),
        "rules_conf25_lift150": len(report_opt),
        "base_avg_conf": round(float(np.mean([r["confidence"] for r in report_base])), 4) if report_base else 0.0,
        "base_avg_lift": round(float(np.mean([r["lift"] for r in report_base])), 3) if report_base else 0.0,
        "opt_avg_conf": round(float(np.mean([r["confidence"] for r in report_opt])), 4) if report_opt else 0.0,
        "opt_avg_lift": round(float(np.mean([r["lift"] for r in report_opt])), 3) if report_opt else 0.0,
        "opt_test_avg_lift": round(float(np.mean([r["test_lift"] for r in report_opt])), 3) if report_opt else 0.0,
        "opt_test_avg_conf": round(float(np.mean([r["test_confidence"] for r in report_opt])), 4) if report_opt else 0.0,
        "opt_retention": round(float(np.mean([r["generalized"] for r in report_opt])), 4) if report_opt else 0.0,
    }

    # Ma trận đồng xuất hiện Top 8 thực phẩm (cho trực quan hóa trên web)
    top8 = [raw for raw, _ in all_counts.most_common(8)]
    cooc = []
    for a in top8:
        row_vals = []
        for b in top8:
            cnt = sum(1 for tx in raw_baskets if a in tx and b in tx)
            row_vals.append(round(cnt / n_total * 100, 2))
        cooc.append({"item": vn_label(a), "values": row_vals})

    payload = {
        "stats": stats,
        "products": products_json,
        "rules": rules_json,
        "benchmark": bench_rows,
        "top8_labels": [vn_label(x) for x in top8],
        "cooccurrence": cooc,
    }

    (out / "groceries_vn_data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(bench_rows).to_csv(out / "groceries_benchmark_real.csv", index=False)
    pd.DataFrame([
        {
            "Ve_Trai": r["ant_text"],
            "Ve_Phai": r["con_text"],
            "Support": r["support"],
            "Confidence": r["confidence"],
            "Lift_Train": r["lift"],
            "Lift_Test": r["test_lift"],
            "Conviction": r["conviction"],
            "Dat_Chuan_Lift_1_50": r["in_report_opt"],
        }
        for r in rules_json
    ]).to_csv(out / "groceries_rules_vn.csv", index=False)

    return payload


if __name__ == "__main__":
    data = build_vn_groceries_outputs()
    print("STATS:", json.dumps(data["stats"], ensure_ascii=False, indent=2))
    print("\nBENCHMARK REAL:")
    print(pd.DataFrame(data["benchmark"]).to_string(index=False))
