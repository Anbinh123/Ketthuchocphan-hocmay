"""Web server demo Siêu thị Việt – Phân tích giỏ hàng thực phẩm hằng ngày (Nhóm 23 - ICTU).

Dữ liệu thực nghiệm: Groceries (9.835 hóa đơn, 169 mặt hàng Việt hóa),
Hold-out 80/20 (random_state=42), chỉ fit TransactionEncoder trên Train.
Sử dụng thư viện chuẩn Python (không cần cài thêm Flask/FastAPI/Streamlit).

Chạy:
    python app_vn.py
Mở trình duyệt tại: http://localhost:8001
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web_vn"
DATA_FILE = ROOT_DIR / "outputs" / "groceries_vn" / "groceries_vn_data.json"


def _load_data() -> dict:
    if not DATA_FILE.exists():
        # Tự động chạy pipeline nếu chưa có file JSON
        from src.groceries_vn import build_vn_groceries_outputs
        return build_vn_groceries_outputs()
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


STORE = _load_data()


def _recommend(cart_raw: list[str], min_lift: float = 1.2, min_conf: float = 0.18, top_k: int = 12) -> list[dict]:
    cart_set = {x.strip().lower() for x in cart_raw if x.strip()}
    if not cart_set:
        return []

    prod_map = {p["raw"].lower(): p for p in STORE["products"]}
    candidates: dict[str, dict] = {}

    for rule in STORE["rules"]:
        if rule["lift"] < min_lift or rule["confidence"] < min_conf:
            continue
        ant_set = {x.lower() for x in rule["ant_raw"]}
        if not ant_set.issubset(cart_set):
            continue

        for target_raw, target_vn in zip(rule["con_raw"], rule["con_vn"]):
            key = target_raw.lower()
            if key in cart_set:
                continue
            pinfo = prod_map.get(key, {})
            score = (rule["lift"], rule["confidence"], rule["support"])
            existing = candidates.get(key)
            if existing is None or score > (existing["lift"], existing["confidence"], existing["support"]):
                candidates[key] = {
                    "raw": target_raw,
                    "name": target_vn,
                    "icon": pinfo.get("icon", "🛒"),
                    "category": pinfo.get("category", "Khác"),
                    "triggered_by": rule["ant_vn"],
                    "support": rule["support"],
                    "confidence": rule["confidence"],
                    "lift": rule["lift"],
                    "conviction": rule["conviction"],
                    "test_lift": rule["test_lift"],
                    "test_confidence": rule["test_confidence"],
                    "generalized": rule["generalized"],
                    "matched_rules": (existing["matched_rules"] + 1) if existing else 1,
                }
            else:
                existing["matched_rules"] += 1

    return sorted(
        candidates.values(),
        key=lambda x: (-x["lift"], -x["confidence"], -x["support"]),
    )[:top_k]


def _to_float(val: str | None, default: float) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


class VnDemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        params = parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return

        if route == "/api/data":
            self._send_json(STORE)
            return

        if route == "/api/recommend":
            raw_items = params.get("items", [""])[0]
            cart_raw = [x.strip() for x in raw_items.split("|") if x.strip()]
            min_lift = _to_float(params.get("min_lift", ["1.2"])[0], 1.2)
            min_conf = _to_float(params.get("min_conf", ["0.18"])[0], 0.18)
            recs = _recommend(cart_raw, min_lift=min_lift, min_conf=min_conf)
            self._send_json({"cart": cart_raw, "count": len(recs), "recommendations": recs})
            return

        self.send_error(404, "Not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Web Demo Siêu thị Việt - Phân tích giỏ hàng")
    parser.add_argument("--port", type=int, default=8001, help="Cổng chạy server (mặc định: 8001)")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    args = parser.parse_args()

    url = f"http://localhost:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), VnDemoHandler)
    print("=" * 68)
    print("WEB DEMO SIEU THI VIET - PHAN TICH GIO HANG (NHOM 23 - ICTU)")
    print(f"Mo trinh duyet tai: {url}")
    print("Nhan Ctrl+C de dung server.")
    print("=" * 68, flush=True)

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
