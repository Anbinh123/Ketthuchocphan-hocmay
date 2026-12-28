"""Tải dữ liệu gốc và kiểm toán chất lượng dữ liệu (KT1 - Tiêu chí 3, 6)."""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

# Các mã StockCode không phải là sản phẩm bán lẻ thông thường
NON_PRODUCT_CODES = {
    "POST", "D", "DOT", "M", "BANK CHARGES", "PADS", "C2", "CRUK",
    "AMAZONFEE", "S", "ADJUST", "ADJUST2", "B", "GIFT_0001_10",
    "GIFT_0001_20", "GIFT_0001_30", "GIFT_0001_40", "GIFT_0001_50",
    "DCGS0003", "DCGS0004", "DCGS0055", "DCGS0057", "DCGS0066P",
    "DCGS0067", "DCGS0068", "DCGS0069", "DCGS0070", "DCGS0071",
    "DCGS0072", "DCGS0073", "DCGS0074", "DCGS0076", "DCGSSBOY",
    "DCGSSGIRL",
}

DATA_DICTIONARY = [
    ("InvoiceNo", "object (string)", "Mã hóa đơn 6 chữ số; tiền tố 'C' biểu thị hóa đơn bị hủy/trả hàng."),
    ("StockCode", "object (string)", "Mã định danh duy nhất cho từng mặt hàng/sản phẩm."),
    ("Description", "object (string)", "Tên mô tả sản phẩm (có thể bị thiếu hoặc viết hoa/thường lẫn lộn)."),
    ("Quantity", "int64", "Số lượng sản phẩm trong mỗi dòng giao dịch (âm nếu là trả/hủy hàng)."),
    ("InvoiceDate", "datetime64", "Ngày và giờ phát sinh giao dịch (từ 01/12/2010 đến 09/12/2011)."),
    ("UnitPrice", "float64", "Đơn giá của một sản phẩm (đơn vị: bảng Anh - GBP)."),
    ("CustomerID", "float64", "Mã định danh khách hàng 5 chữ số (có khoảng 24.9% giá trị bị thiếu)."),
    ("Country", "object (string)", "Tên quốc gia nơi khách hàng đặt hàng."),
]


def load_raw_data(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Ưu tiên đọc file CSV (tốc độ nhanh), nếu chưa có sẽ đọc file XLSX."""
    data_path = Path(data_dir)
    csv_path = data_path / "Online_Retail.csv"
    xlsx_path = data_path / "Online_Retail.xlsx"

    if csv_path.exists():
        df = pd.read_csv(
            csv_path,
            dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
            parse_dates=["InvoiceDate"],
        )
    elif xlsx_path.exists():
        df = pd.read_excel(xlsx_path, engine="openpyxl")
        df["InvoiceNo"] = df["InvoiceNo"].astype(str)
        df["StockCode"] = df["StockCode"].astype(str)
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
        # Cache sang CSV để các lần chạy sau nhanh hơn nhiều
        df.to_csv(csv_path, index=False)
    else:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Online Retail trong '{data_path.resolve()}'. "
            "Vui lòng tải Online_Retail.xlsx hoặc Online_Retail.csv vào data/raw/."
        )
    return df


def is_non_product_code(code: str) -> bool:
    """Kiểm tra StockCode có phải là phí vận chuyển/chiết khấu/mã điều chỉnh hay không."""
    c = str(code).strip().upper()
    if c in NON_PRODUCT_CODES:
        return True
    # Mã không chứa bất kỳ chữ số nào (ví dụ: 'POST', 'DOT', 'M', 'BANK CHARGES')
    if not re.search(r"\d", c):
        return True
    # Mã bắt đầu bằng 'BANK', 'TEST', 'GIFT_'
    if c.startswith(("BANK", "TEST", "GIFT_")):
        return True
    return False


def build_data_dictionary() -> pd.DataFrame:
    """Trả về bảng từ điển dữ liệu."""
    return pd.DataFrame(DATA_DICTIONARY, columns=["Ten_Cot", "Kieu_Du_Lieu", "Y_Nghia"])


def audit_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Định lượng các vấn đề chất lượng dữ liệu trong tập gốc."""
    n_rows = len(df)
    invoice_str = df["InvoiceNo"].astype(str).str.strip()
    stock_str = df["StockCode"].astype(str).str.strip()

    n_dup = int(df.duplicated().sum())
    n_missing_desc = int(df["Description"].isna().sum() | (df["Description"].fillna("").str.strip() == "").sum())
    n_missing_cust = int(df["CustomerID"].isna().sum())
    n_cancelled = int(invoice_str.str.startswith("C").sum())
    n_qty_nonpos = int((df["Quantity"] <= 0).sum())
    n_price_nonpos = int((df["UnitPrice"] <= 0).sum())
    n_non_prod = int(stock_str.map(is_non_product_code).sum())

    # Ngoại lai theo IQR cho Quantity (>0) và UnitPrice (>0)
    pos_qty = df.loc[df["Quantity"] > 0, "Quantity"]
    q1_q, q3_q = pos_qty.quantile(0.25), pos_qty.quantile(0.75)
    iqr_q = q3_q - q1_q
    n_qty_outlier = int((pos_qty > q3_q + 1.5 * iqr_q).sum())

    pos_price = df.loc[df["UnitPrice"] > 0, "UnitPrice"]
    q1_p, q3_p = pos_price.quantile(0.25), pos_price.quantile(0.75)
    iqr_p = q3_p - q1_p
    n_price_outlier = int((pos_price > q3_p + 1.5 * iqr_p).sum())

    # Mất cân bằng quốc gia (UK vs phần còn lại)
    uk_rows = int((df["Country"] == "United Kingdom").sum())
    non_uk_rows = n_rows - uk_rows

    # Kiểm tra trùng lặp sản phẩm trong cùng một hóa đơn
    n_dup_item_in_inv = int(df.duplicated(subset=["InvoiceNo", "Description"]).sum())

    issues = [
        ("Bản ghi trùng lặp hoàn toàn", n_dup, f"{n_dup/n_rows*100:.2f}%", "Làm lệch tần suất xuất hiện sản phẩm"),
        ("Thiếu tên sản phẩm (Description)", n_missing_desc, f"{n_missing_desc/n_rows*100:.2f}%", "Không thể đưa vào giỏ hàng/luật kết hợp"),
        ("Thiếu mã khách hàng (CustomerID)", n_missing_cust, f"{n_missing_cust/n_rows*100:.2f}%", "Vẫn phân tích được theo hóa đơn (InvoiceNo)"),
        ("Hóa đơn bị hủy (tiền tố 'C')", n_cancelled, f"{n_cancelled/n_rows*100:.2f}%", "Không phản ánh hành vi mua thực tế"),
        ("Số lượng <= 0 (Quantity <= 0)", n_qty_nonpos, f"{n_qty_nonpos/n_rows*100:.2f}%", "Trả hàng hoặc ghi nhận lỗi kho"),
        ("Đơn giá <= 0 (UnitPrice <= 0)", n_price_nonpos, f"{n_price_nonpos/n_rows*100:.2f}%", "Hàng tặng/điều chỉnh kế toán/lỗi nhập"),
        ("Mã không phải sản phẩm (POST, DOT, M...)", n_non_prod, f"{n_non_prod/n_rows*100:.2f}%", "Gây nhiễu luật kết hợp giả (phí ship)"),
        ("Ngoại lai Quantity (IQR trên >0)", n_qty_outlier, f"{n_qty_outlier/len(pos_qty)*100:.2f}%", "Đơn sỉ cực lớn (>27 sp/dòng)"),
        ("Ngoại lai UnitPrice (IQR trên >0)", n_price_outlier, f"{n_price_outlier/len(pos_price)*100:.2f}%", "Phí/sản phẩm giá rất cao"),
        ("Lặp dòng cùng SP trong 1 hóa đơn", n_dup_item_in_inv, f"{n_dup_item_in_inv/n_rows*100:.2f}%", "Cần nhị phân hóa (presence 0/1) khi tạo giỏ"),
        ("Mất cân bằng thị trường (UK)", uk_rows, f"{uk_rows/n_rows*100:.2f}%", f"Ngoài UK chỉ có {non_uk_rows:,} dòng ({non_uk_rows/n_rows*100:.2f}%)"),
    ]
    return pd.DataFrame(issues, columns=["Van_De", "So_Luong", "Ty_Le", "Tac_Dong_Den_Mo_Hinh"])
