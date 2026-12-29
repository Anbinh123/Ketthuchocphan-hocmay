# Phân tích giỏ hàng và phát hiện sản phẩm thường được mua kèm (Online Retail)

Dự án học phần **Học máy – HK1, năm học 2026–2027** (Đề tài số 23).

## Thành viên nhóm
| Mã SV | Họ và tên | Ngày sinh |
| :--- | :--- | :--- |
| `DTC235200734` | Trần Văn Thực | 24/01/2005 |
| `DTC235200066` | Nguyễn Đức An Bình | 23/09/2005 |

## Cấu trúc dự án
```text
.
├── data/
│   └── raw/                      # Đặt Online_Retail.xlsx hoặc Online_Retail.csv tại đây
├── src/
│   ├── data_loader.py            # Tải dữ liệu, từ điển dữ liệu, kiểm toán chất lượng (KT1)
│   ├── preprocessing.py          # Làm sạch, so sánh trước–sau, chia Train/Test theo thời gian (KT1)
│   ├── eda.py                    # Thống kê mô tả & 6 biểu đồ EDA (KT1)
│   ├── apriori_scratch.py        # Cài đặt thuật toán Apriori thuần Python từ đầu (KT2)
│   ├── eclat_scratch.py          # Cài đặt thuật toán ECLAT (TID-bitset) mở rộng (KT3)
│   ├── association_rules.py      # Sinh luật & tính Support/Confidence/Lift/Conviction + Test eval
│   ├── modeling.py               # Baseline, benchmark thời gian/bộ nhớ, 5-Fold CV, phân tích lỗi (KT2)
│   ├── optimization.py           # Ablation study & Grid Search siêu tham số trên Train CV (KT3)
│   └── visualization.py          # Biểu đồ benchmark, mạng lưới luật kết hợp, heatmap, Train vs Test
├── outputs/
│   ├── figures/                  # Biểu đồ PNG độ phân giải cao
│   ├── tables/                   # Bảng kết quả CSV
│   └── reports/
│       └── report_summary.md     # Báo cáo tổng hợp đầy đủ KT1–KT4
├── main.py                       # Điểm chạy duy nhất tái lập toàn bộ quy trình (seed=42)
├── app.py                        # Web demo bộ Online Retail (cổng 8000)
├── app_vn.py                     # Web demo Siêu thị Việt - Groceries Việt hóa (cổng 8001)
├── web/
│   └── index.html                # Giao diện web demo Online Retail
├── web_vn/
│   └── index.html                # Giao diện web demo Siêu thị Việt (169 sản phẩm hằng ngày)
├── requirements.txt              # Danh sách thư viện Python
├── CONTRIBUTION_LOG.md           # Bảng phân công & nhật ký đóng góp
└── Tiêu chí chấm.txt             # Bộ tiêu chí đánh giá của học phần
```

## Hướng dẫn cài đặt và chạy lại

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Dữ liệu đầu vào:**
   Tải file `Online Retail.xlsx` từ **UCI Machine Learning Repository** (mã `00352`):
   `https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx`
   và lưu thành `data/raw/Online_Retail.xlsx` *(lần chạy đầu sẽ tự cache sang `data/raw/Online_Retail.csv` để các lần sau nhanh hơn)*.
3. **Chạy toàn bộ quy trình (tái lập kết quả):**
   ```bash
   python main.py
   ```
4. **Chạy web demo tương tác (Online Retail):**
   ```bash
   python app.py
   ```
   Mở trình duyệt tại `http://localhost:8000`.
5. **Chạy web demo Siêu thị Việt (Groceries – 169 sản phẩm Việt hóa, khớp báo cáo ICTU):**
   ```bash
   python app_vn.py
   ```
   Mở trình duyệt tại `http://localhost:8001` (tự động mở trình duyệt, không cần cài thêm thư viện web).

## Tóm tắt kết quả chính (`seed = 42`)

- **Dữ liệu:** `541.909` dòng gốc → `520.998` dòng sạch (`18.273` hóa đơn, `3.987` sản phẩm). Chia theo thời gian thị trường UK: `13.204` hóa đơn Train / `3.302` hóa đơn Test.
- **Kiểm chứng đúng đắn thuật toán (`min_support = 0,03`):** Cả 4 cài đặt (`Apriori scratch`, `Apriori mlxtend`, `FP-Growth`, `ECLAT`) đều trả về **đúng `217` tập phổ biến**.
- **Hiệu năng ở `min_support = 0,02` (`434` tập phổ biến):**
  - `ECLAT (TID-bitset)`: **0,44 s** / **0,59 MB**
  - `FP-Growth (mlxtend)`: **4,74 s** / **33,46 MB**
  - `Apriori (Python scratch)`: **5,14 s** / **7,51 MB**
  - `Apriori (mlxtend)`: **3,23 s** / **1.098,75 MB**
- **So sánh mô hình:**

| Mô hình | Số luật | Confidence TB (Train) | Lift TB (Train) | Lift TB (Test) | Tổng quát Test (`Lift > 1`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (Ghép cặp Top-10) | 90 | 0,185 | 1,814 | — | — |
| KT2 – FP-Growth (`0,02 / 0,30`) | 335 | 0,492 | 7,878 | 11,336 | 99,7% |
| KT3 – FP-Growth tối ưu (`0,015 / 0,55`) | **271** | **0,654** | **9,522** | **13,587** | **98,2%** |

Xem chi tiết phân tích, biểu đồ và nhận xét tại [report_summary.md](outputs/reports/report_summary.md).
