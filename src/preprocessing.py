"""Tiền xử lý dữ liệu, so sánh trước-sau và chia tập theo thời gian (KT1 - Tiêu chí 7, 8)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.data_loader import is_non_product_code


def clean_online_retail(
    df_raw: pd.DataFrame,
    country_filter: str | None = None,
    min_basket_size: int = 2,
    drop_non_products: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Làm sạch dữ liệu Online Retail theo từng bước rõ ràng.

    Trả về:
        - df_clean: DataFrame sau khi làm sạch
        - summary_df: Bảng thống kê trước/sau từng bước xử lý
    """
    steps: list[dict] = []

    def record(step_name: str, data: pd.DataFrame, reason: str) -> None:
        steps.append({
            "Buoc_Xu_Ly": step_name,
            "So_Dong": len(data),
            "So_Hoa_Don": data["InvoiceNo"].nunique(),
            "So_San_Pham": data["Description"].nunique(dropna=True),
            "Ly_Do": reason,
        })

    df = df_raw.copy()
    record("0. Dữ liệu gốc", df, "Chưa xử lý")

    # 1. Xóa dòng trùng lặp hoàn toàn
    df = df.drop_duplicates()
    record("1. Xóa bản ghi trùng", df, "Tránh nhân đôi tần suất sản phẩm trong giỏ")

    # 2. Chuẩn hóa kiểu chuỗi & xóa khoảng trắng thừa
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()
    df["Country"] = df["Country"].astype(str).str.strip()

    # 3. Loại bỏ thiếu Description
    bad_desc = df["Description"].isin(["", "NAN", "NONE", "NULL"]) | df["Description"].str.startswith("?")
    df = df[~bad_desc]
    record("2. Xóa thiếu/lỗi Description", df, "Loại bỏ NaN và ghi chú lỗi bắt đầu bằng '?'")

    # 4. Loại bỏ hóa đơn hủy (tiền tố 'C')
    df = df[~df["InvoiceNo"].str.startswith("C")]
    record("3. Xóa hóa đơn hủy ('C')", df, "Chỉ giữ giao dịch mua thành công")

    # 5. Loại bỏ Quantity <= 0 và UnitPrice <= 0
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    record("4. Giữ Quantity>0 & UnitPrice>0", df, "Loại bỏ trả hàng, hàng tặng, điều chỉnh kho")

    # 6. Loại bỏ mã không phải sản phẩm (POST, DOT, M, BANK CHARGES...)
    if drop_non_products:
        mask_prod = ~df["StockCode"].map(is_non_product_code)
        df = df[mask_prod]
        record("5. Loại mã phi sản phẩm", df, "Tránh luật giả liên quan đến phí vận chuyển/chiết khấu")

    # 7. Lọc theo quốc gia (nếu có)
    if country_filter is not None:
        df = df[df["Country"] == country_filter]
        record(f"6. Lọc quốc gia = {country_filter}", df, "Phân tích hành vi đồng nhất theo thị trường")

    # 8. Giữ hóa đơn có >= min_basket_size sản phẩm khác nhau
    if min_basket_size > 1:
        basket_sizes = df.groupby("InvoiceNo")["Description"].nunique()
        valid_invoices = basket_sizes[basket_sizes >= min_basket_size].index
        df = df[df["InvoiceNo"].isin(valid_invoices)]
        record(
            f"7. Giữ giỏ >= {min_basket_size} SP",
            df,
            "Giỏ 1 sản phẩm không thể sinh luật kết hợp A -> B",
        )

    # Thêm đặc trưng thời gian & tổng tiền dòng
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_of_week
    df["Hour"] = df["InvoiceDate"].dt.hour

    return df, pd.DataFrame(steps)


def build_transactions(df: pd.DataFrame) -> list[set[str]]:
    """Chuyển DataFrame giao dịch thành danh sách các tập sản phẩm (mỗi hóa đơn 1 set)."""
    grouped = df.groupby("InvoiceNo")["Description"].unique()
    return [set(items) for items in grouped]


def split_transactions_by_time(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập huấn luyện/kiểm tra theo thứ tự thời gian hóa đơn (không rò rỉ dữ liệu).

    Các hóa đơn sớm hơn (80%) vào tập Train; các hóa đơn muộn hơn (20%) vào tập Test.
    """
    inv_dates = (
        df.groupby("InvoiceNo")["InvoiceDate"]
        .min()
        .sort_values(kind="mergesort")
    )
    cutoff_idx = int(len(inv_dates) * train_ratio)
    train_invs = set(inv_dates.index[:cutoff_idx])
    test_invs = set(inv_dates.index[cutoff_idx:])

    df_train = df[df["InvoiceNo"].isin(train_invs)].copy()
    df_test = df[df["InvoiceNo"].isin(test_invs)].copy()
    return df_train, df_test


def build_basket_matrix(
    df: pd.DataFrame,
    top_n_items: int | None = None,
    allowed_items: set[str] | None = None,
) -> pd.DataFrame:
    """Tạo ma trận nhị phân (InvoiceNo x Description) dạng bool dùng cho mlxtend."""
    data = df
    if allowed_items is not None:
        data = data[data["Description"].isin(allowed_items)]
    elif top_n_items is not None:
        top_items = data["Description"].value_counts().head(top_n_items).index
        data = data[data["Description"].isin(top_items)]

    # Dùng crosstab nhị phân hóa nhanh và tiết kiệm bộ nhớ
    basket = (
        data.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
    )
    return basket > 0
