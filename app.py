"""Web server demo tương tác cho Dự án Phân tích Giỏ hàng (Đề tài 23).

Sử dụng hoàn toàn thư viện chuẩn của Python (không cần cài thêm Flask/FastAPI).
Chạy:
    python app.py
Sau đó mở trình duyệt tại: http://localhost:8000
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"


def _read_csv_rows(filename: str) -> list[dict]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(val: str | float | None, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _split_items(text: str) -> list[str]:
    return [part.strip() for part in str(text).split(",") if part.strip()]


class DemoDataStore:
    """Nạp dữ liệu CSV thực nghiệm một lần khi khởi động để phản hồi API tức thì."""

    def __init__(self) -> None:
        self.rules_raw = _read_csv_rows("kt4_final_rules_full.csv")
        self.test_eval_raw = _read_csv_rows("kt3_final_test_evaluation.csv")
        self.comparison = _read_csv_rows("kt4_final_comparison.csv")
        self.benchmark = _read_csv_rows("kt2_algorithm_benchmark.csv")
        self.ablation = _read_csv_rows("kt3_ablation_study.csv")
        self.cleaning = _read_csv_rows("kt1_cleaning_before_after.csv")
        self.quality_audit = _read_csv_rows("kt1_data_quality_audit.csv")

        # Ghép thông tin Test Lift vào từng luật để hiển thị trực quan
        test_map: dict[tuple[str, str], dict] = {}
        for row in self.test_eval_raw:
            key = (row.get("antecedents", "").strip(), row.get("consequents", "").strip())
            test_map[key] = row

        self.rules: list[dict] = []
        product_counts: dict[str, int] = {}
        for row in self.rules_raw:
            ant_str = row.get("antecedents", "").strip()
            con_str = row.get("consequents", "").strip()
            ant_list = _split_items(ant_str)
            con_list = _split_items(con_str)
            for item in ant_list + con_list:
                product_counts[item] = product_counts.get(item, 0) + 1

            tinfo = test_map.get((ant_str, con_str), {})
            self.rules.append({
                "antecedents": ant_list,
                "consequents": con_list,
                "antecedents_text": ant_str,
                "consequents_text": con_str,
                "support": round(_to_float(row.get("support")), 5),
                "confidence": round(_to_float(row.get("confidence")), 5),
                "lift": round(_to_float(row.get("lift")), 4),
                "leverage": round(_to_float(row.get("leverage")), 5),
                "conviction": round(_to_float(row.get("conviction")), 4),
                "test_lift": round(_to_float(tinfo.get("test_lift")), 4) if tinfo else None,
                "test_confidence": round(_to_float(tinfo.get("test_confidence")), 5) if tinfo else None,
                "generalized": str(tinfo.get("generalized_lift_gt_1", "")).lower() == "true" if tinfo else None,
            })

        self.products = [
            {"name": name, "rule_count": cnt}
            for name, cnt in sorted(product_counts.items(), key=lambda x: (-x[1], x[0]))
        ]
        self.quick_picks = [
            "PINK REGENCY TEACUP AND SAUCER",
            "GARDENERS KNEELING PAD CUP OF TEA",
            "SCANDINAVIAN PAISLEY PICNIC BAG",
            "SMALL MARSHMALLOWS PINK BOWL",
            "FELTCRAFT CUSHION BUTTERFLY",
            "WOODLAND CHARLOTTE BAG",
            "JUMBO BAG RED RETROSPOT",
            "TOILET METAL SIGN",
        ]
        # Giữ các sản phẩm gợi ý nhanh có thật trong tập luật
        valid_names = {p["name"] for p in self.products}
        self.quick_picks = [p for p in self.quick_picks if p in valid_names]

        # Thống kê tổng quan
        n_rules = len(self.rules)
        lifts = [r["lift"] for r in self.rules]
        confs = [r["confidence"] for r in self.rules]
        test_lifts = [r["test_lift"] for r in self.rules if r["test_lift"] is not None]
        gen_flags = [r["generalized"] for r in self.rules if r["generalized"] is not None]

        self.kpis = {
            "raw_rows": 541909,
            "clean_rows": 520998,
            "total_invoices": 18273,
            "uk_train_invoices": 13204,
            "uk_test_invoices": 3302,
            "n_rules": n_rules,
            "n_products_in_rules": len(self.products),
            "avg_lift_train": round(sum(lifts) / n_rules, 3) if n_rules else 0.0,
            "avg_lift_test": round(sum(test_lifts) / len(test_lifts), 3) if test_lifts else 0.0,
            "avg_conf_train": round(sum(confs) / n_rules, 4) if n_rules else 0.0,
            "retention_rate": round(sum(1 for g in gen_flags if g) / len(gen_flags), 4) if gen_flags else 0.0,
            "max_lift": round(max(lifts), 2) if lifts else 0.0,
        }

        self.figures = [
            {
                "file": "association_rules_network.png",
                "title": "Mạng lưới luật kết hợp (Top 35 luật Lift cao nhất)",
                "group": "Luật kết hợp",
                "note": "Thể hiện các cụm sản phẩm gắn kết mạnh như túi Charlotte, bộ tách trà Regency, gối Feltcraft và túi picnic Paisley.",
            },
            {
                "file": "benchmark_time_memory.png",
                "title": "So sánh thời gian chạy và bộ nhớ (Apriori vs FP-Growth vs ECLAT)",
                "group": "Hiệu năng",
                "note": "ECLAT (TID-bitset) nhanh và tiết kiệm bộ nhớ nhất; Apriori (mlxtend) bùng nổ bộ nhớ lên ~1,1 GB ở min_support = 2%.",
            },
            {
                "file": "rules_support_confidence_lift.png",
                "title": "Phân bố Support vs Confidence (màu theo Lift)",
                "group": "Luật kết hợp",
                "note": "Các luật chất lượng cao có Lift > 14 thường có Support vừa phải (~1,5–3%) nhưng Confidence rất cao (>60%).",
            },
            {
                "file": "kt3_train_vs_test_lift.png",
                "title": "Khả năng tổng quát hóa: Lift trên Train vs Test (20% tương lai)",
                "group": "Tối ưu hóa",
                "note": "98,2% luật giữ nguyên tương quan dương (Test Lift > 1) trên tập đơn hàng tương lai chưa từng thấy.",
            },
            {
                "file": "kt3_tuning_heatmap.png",
                "title": "Grid Search siêu tham số trên 5-Fold Train CV",
                "group": "Tối ưu hóa",
                "note": "Chọn cấu hình tối ưu min_support = 1,5% và min_confidence = 55% hoàn toàn trên tập Train CV (không chạm Test).",
            },
            {
                "file": "kt3_ablation_comparison.png",
                "title": "Nghiên cứu Ablation: Làm sạch mã phí ship & phân khúc quốc gia",
                "group": "Tối ưu hóa",
                "note": "Loại mã phi sản phẩm xóa sạch 14 luật giả; thị trường nhỏ (France/Germany) quá khớp nặng so với UK.",
            },
            {
                "file": "eda_top15_products.png",
                "title": "Top 15 sản phẩm xuất hiện phổ biến nhất",
                "group": "EDA",
                "note": "Các mặt hàng quà tặng/trang trí nhà cửa chiếm ưu thế về tần suất hóa đơn.",
            },
            {
                "file": "eda_basket_size_dist.png",
                "title": "Phân bố số sản phẩm khác nhau mỗi giỏ hàng",
                "group": "EDA",
                "note": "Phân bố lệch phải mạnh; cần nhị phân hóa và loại giỏ 1 sản phẩm khi khai phá luật.",
            },
            {
                "file": "eda_top_countries.png",
                "title": "Top 10 quốc gia theo số hóa đơn",
                "group": "EDA",
                "note": "United Kingdom chiếm >91% dữ liệu giao dịch, đảm bảo cỡ mẫu đủ lớn để tránh quá khớp.",
            },
            {
                "file": "eda_monthly_trend.png",
                "title": "Xu hướng hóa đơn và doanh thu theo tháng",
                "group": "EDA",
                "note": "Nhu cầu tăng vọt vào quý IV (tháng 9–11/2011), phản ánh tính mùa vụ rõ rệt.",
            },
            {
                "file": "eda_hour_day_heatmap.png",
                "title": "Phân bố hóa đơn theo Thứ trong tuần × Giờ",
                "group": "EDA",
                "note": "Giao dịch tập trung vào khung giờ hành chính 10h–15h từ Thứ 2 đến Thứ 6.",
            },
            {
                "file": "eda_correlation_heatmap.png",
                "title": "Tương quan giữa các đặc trưng cấp hóa đơn",
                "group": "EDA",
                "note": "Số sản phẩm khác nhau có tương quan dương với tổng doanh thu, củng cố giá trị gợi ý mua kèm.",
            },
        ]

    def recommend(self, cart_items: list[str], min_lift: float = 1.2, min_conf: float = 0.0, top_k: int = 12) -> list[dict]:
        cart_set = {it.strip().upper() for it in cart_items if it.strip()}
        if not cart_set:
            return []

        candidates: dict[str, dict] = {}
        for rule in self.rules:
            if rule["lift"] < min_lift or rule["confidence"] < min_conf:
                continue
            ant_set = {it.upper() for it in rule["antecedents"]}
            # Luật kích hoạt khi toàn bộ vế trái nằm trong giỏ hàng
            if not ant_set.issubset(cart_set):
                continue

            for target in rule["consequents"]:
                if target.upper() in cart_set:
                    continue
                existing = candidates.get(target)
                # Giữ luật có Lift cao nhất (tie-break theo Confidence) giải thích cho sản phẩm gợi ý
                score_tuple = (rule["lift"], rule["confidence"], rule["support"])
                if existing is None or score_tuple > (existing["lift"], existing["confidence"], existing["support"]):
                    candidates[target] = {
                        "product": target,
                        "triggered_by": rule["antecedents"],
                        "support": rule["support"],
                        "confidence": rule["confidence"],
                        "lift": rule["lift"],
                        "conviction": rule["conviction"],
                        "test_lift": rule["test_lift"],
                        "generalized": rule["generalized"],
                        "matched_rules": (existing["matched_rules"] + 1) if existing else 1,
                    }
                else:
                    existing["matched_rules"] += 1

        ranked = sorted(
            candidates.values(),
            key=lambda x: (-x["lift"], -x["confidence"], -x["support"]),
        )
        return ranked[:top_k]


STORE = DemoDataStore()


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Giữ log gọn gàng

    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        params = parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return

        if route == "/api/summary":
            self._send_json({
                "kpis": STORE.kpis,
                "products": STORE.products,
                "quick_picks": STORE.quick_picks,
                "rules": STORE.rules,
                "comparison": STORE.comparison,
                "benchmark": STORE.benchmark,
                "ablation": STORE.ablation,
                "cleaning": STORE.cleaning,
                "quality_audit": STORE.quality_audit,
                "figures": STORE.figures,
            })
            return

        if route == "/api/recommend":
            raw_items = params.get("items", [""])[0]
            cart_items = [x.strip() for x in raw_items.split("|") if x.strip()]
            min_lift = _to_float(params.get("min_lift", ["1.2"])[0], 1.2)
            min_conf = _to_float(params.get("min_conf", ["0.0"])[0], 0.0)
            recs = STORE.recommend(cart_items, min_lift=min_lift, min_conf=min_conf)
            self._send_json({
                "cart": cart_items,
                "count": len(recs),
                "recommendations": recs,
            })
            return

        if route.startswith("/figures/"):
            filename = Path(route).name  # Ngăn path traversal
            self._send_file(FIGURES_DIR / filename)
            return

        self.send_error(404, "Not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Web demo Phân tích giỏ hàng (Online Retail)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng chạy server (mặc định: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    args = parser.parse_args()

    url = f"http://localhost:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    print("=" * 64)
    print("WEB DEMO PHAN TICH GIO HANG - ONLINE RETAIL (DE TAI 23)")
    print(f"Mo trinh duyet tai: {url}")
    print("Nhan Ctrl+C de dung server.")
    print("=" * 64, flush=True)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
