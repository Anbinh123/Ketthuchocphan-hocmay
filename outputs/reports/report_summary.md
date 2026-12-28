# BÁO CÁO DỰ ÁN HỌC MÁY – ĐỀ TÀI 23

**Đề tài:** Phân tích giỏ hàng và phát hiện các sản phẩm thường được mua kèm  
**Học phần:** Học máy – Học kỳ 1, năm học 2026–2027  
**Nhóm thực hiện:**
- **Trần Văn Thực** – `DTC235200734` (24/01/2005)
- **Nguyễn Đức An Bình** – `DTC235200066` (23/09/2005)

---

## I. BÀI KIỂM TRA 1 – XÁC ĐỊNH BÀI TOÁN, KHẢO SÁT VÀ TIỀN XỬ LÝ

### 1. Phát biểu bài toán học máy
- **Loại bài toán:** Học không giám sát – **Khai phá tập phổ biến & Luật kết hợp (Association Rule Mining)** ứng dụng cho phân tích giỏ hàng (Market Basket Analysis).
- **Đơn vị mẫu:** Một hóa đơn mua hàng (`InvoiceNo`), tương ứng với một tập hợp (set) các sản phẩm khác nhau xuất hiện trong cùng một giỏ.
- **Đầu vào:** Ma trận nhị phân `InvoiceNo × Description` (giá trị `True/False` biểu thị sự hiện diện của sản phẩm trong hóa đơn).
- **Đầu ra:** Tập các luật kết hợp dạng `A → B` (với `A, B` là hai tập sản phẩm rời nhau) kèm các độ đo **Support, Confidence, Lift, Leverage, Conviction**.

### 2. Mục tiêu và tiêu chí thành công

| Mục tiêu thực tế | Mục tiêu học máy | Chỉ số chính | Kết quả tham chiếu / Mục tiêu |
| :--- | :--- | :--- | :--- |
| Gợi ý mua kèm & sắp xếp sản phẩm bán lẻ | Phát hiện các cặp/nhóm sản phẩm có tương quan dương mạnh | `Lift`, `Confidence`, `Support`, `Conviction` | Vượt Baseline (`Lift > 1,81`); ưu tiên `Lift ≥ 1,2` |
| Đảm bảo luật ổn định khi áp dụng cho đơn hàng mới | Đánh giá độ tổng quát hóa theo thời gian & K-Fold CV | `Test Lift`, `Retention rate` (`Test Lift > 1`) | Giữ vững > 80% luật trên tập tương lai 20% |
| Hiệu năng khai phá trên dữ liệu giao dịch lớn | So sánh thuật toán Apriori, FP-Growth và ECLAT | Thời gian chạy (giây), bộ nhớ đỉnh (MB) | Chính xác khớp 100% số tập phổ biến |

### 3. Nguồn và mô tả dữ liệu
- **Nguồn:** Bộ dữ liệu **Online Retail** từ kho dữ liệu **UCI Machine Learning Repository** (`https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx`), ghi nhận giao dịch của một nhà bán lẻ quà tặng trực tuyến tại Anh từ **01/12/2010 đến 09/12/2011**.
- **Kích thước gốc:** `541.909` dòng × `8` cột (`25.900` hóa đơn, `4.223` mô tả sản phẩm).
- **Từ điển dữ liệu:** Đầy đủ tại [kt1_data_dictionary.csv](file:///D:/Học%20Máy/outputs/tables/kt1_data_dictionary.csv).

### 4. Khảo sát thống kê và phân bố dữ liệu (EDA)
Các biểu đồ EDA được lưu trong `outputs/figures/`:
- **Top 15 sản phẩm phổ biến** (`eda_top15_products.png`): Nhóm hàng quà tặng/trang trí gia đình (`WHITE HANGING HEART T-LIGHT HOLDER`, `JUMBO BAG RED RETROSPOT`, `REGENCY CAKESTAND 3 TIER`...) dẫn đầu về tần suất xuất hiện theo hóa đơn.
- **Phân bố kích thước giỏ hàng** (`eda_basket_size_dist.png`): Phân bố lệch phải rất mạnh; phần lớn giỏ hàng có số sản phẩm vừa phải trong khi một số đơn sỉ chứa hàng trăm mã hàng.
- **Top 10 quốc gia** (`eda_top_countries.png`): **United Kingdom** chiếm ưu thế tuyệt đối (>91% số dòng dữ liệu), kế đến là Germany, France, EIRE...
- **Xu hướng theo tháng** (`eda_monthly_trend.png`): Số hóa đơn và doanh thu tăng mạnh vào quý IV (tháng 9–11/2011), phản ánh tính mùa vụ cao dịp mua sắm cuối năm.
- **Phân bố Thứ × Giờ** (`eda_hour_day_heatmap.png`): Giao dịch tập trung vào khung giờ hành chính (10h–15h) từ Thứ 2 đến Thứ 6, giảm mạnh cuối tuần (không có dữ liệu Thứ 7).
- **Tương quan đặc trưng cấp hóa đơn** (`eda_correlation_heatmap.png`): Số lượng sản phẩm khác nhau (`n_items`) có tương quan thuận với tổng số lượng và tổng doanh thu hóa đơn, là cơ sở ưu tiên các luật mua kèm trên giỏ ≥ 2 sản phẩm.

### 5. Phát hiện vấn đề chất lượng dữ liệu
Trích từ [kt1_data_quality_audit.csv](file:///D:/Học%20Máy/outputs/tables/kt1_data_quality_audit.csv) (trên `541.909` dòng gốc):

| Vấn đề chất lượng dữ liệu | Số lượng | Tỷ lệ | Tác động |
| :--- | ---: | ---: | :--- |
| Bản ghi trùng lặp hoàn toàn | 5.268 | 0,97% | Làm lệch tần suất xuất hiện sản phẩm |
| Thiếu tên sản phẩm (`Description`) | 1.454 | 0,27% | Không thể đưa vào luật kết hợp |
| Thiếu mã khách hàng (`CustomerID`) | 135.080 | 24,93% | Vẫn khai phá được theo `InvoiceNo` nên không cần xóa |
| Hóa đơn bị hủy (tiền tố `'C'`) | 9.288 | 1,71% | Không phản ánh hành vi mua thực tế |
| Số lượng `<= 0` | 10.624 | 1,96% | Trả hàng hoặc lỗi ghi nhận kho |
| Đơn giá `<= 0` | 2.517 | 0,46% | Hàng tặng / điều chỉnh kế toán |
| Mã phi sản phẩm (`POST`, `DOT`, `M`...) | 2.995 | 0,55% | Gây luật giả liên quan đến phí vận chuyển |
| Ngoại lai `Quantity` (IQR trên `> 0`) | 56.635 | 10,66% | Đơn sỉ lớn; nhị phân hóa `0/1` giúp loại ảnh hưởng |
| Ngoại lai `UnitPrice` (IQR trên `> 0`) | 39.625 | 7,35% | Ảnh hưởng doanh thu, không làm lệch luật `0/1` |
| Lặp dòng cùng SP trong 1 hóa đơn | 10.869 | 2,01% | Cần gộp `InvoiceNo × Description` và nhị phân hóa |
| Mất cân bằng thị trường (UK) | 495.478 | 91,43% | Ngoài UK chỉ có 46.431 dòng (8,57%) |

### 6. Xử lý dữ liệu trước – sau & Chia tập chống rò rỉ
Trích từ [kt1_cleaning_before_after.csv](file:///D:/Học%20Máy/outputs/tables/kt1_cleaning_before_after.csv):

| Bước xử lý | Số dòng | Số hóa đơn | Số sản phẩm |
| :--- | ---: | ---: | ---: |
| 0. Dữ liệu gốc | 541.909 | 25.900 | 4.223 |
| 1. Xóa bản ghi trùng | 536.641 | 25.900 | 4.223 |
| 2. Xóa thiếu/lỗi `Description` | 536.574 | 25.833 | 4.181 |
| 3. Xóa hóa đơn hủy (`'C'`) | 527.323 | 21.997 | 4.165 |
| 4. Giữ `Quantity > 0` & `UnitPrice > 0` | 524.878 | 19.960 | 4.015 |
| 5. Loại mã phi sản phẩm | 522.504 | 19.773 | 3.994 |
| 7. Giữ giỏ ≥ 2 sản phẩm | 520.998 | 18.273 | 3.987 |

- **Chia tập Train/Test theo thời gian (UK):** Sắp xếp hóa đơn theo `InvoiceDate` sớm → muộn:
  - **Train (80% sớm hơn):** `13.204` hóa đơn (`12.332 × 250` sau khi chọn Top-250 sản phẩm **chỉ từ tập Train**).
  - **Test (20% tương lai):** `3.302` hóa đơn (giữ nguyên, không chạm vào trong suốt quá trình chọn đặc trưng và tinh chỉnh siêu tham số).

---

## II. BÀI KIỂM TRA 2 – XÂY DỰNG, HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH

### 1. Lựa chọn thuật toán & Kiểm chứng đúng đắn
- **Mô hình cơ sở (Baseline):** Ghép cặp giữa Top-10 sản phẩm bán chạy nhất không lọc Lift → `90` cặp, `Confidence TB = 0,185`, `Lift TB = 1,814`.
- **Apriori thuần Python** (`src/apriori_scratch.py`): Cài đặt từ đầu với chiến lược duyệt ngang level-wise (`Join` + cắt tỉa `downward closure`), tối ưu bằng mã hóa số nguyên & bucket chỉ mục theo phần tử đầu.
- **FP-Growth** (`mlxtend`): Sử dụng cây FP-Tree nén giao dịch, chỉ cần 2 lần quét dữ liệu.
- **Kiểm chứng tính đúng đắn:** Ở `min_support = 0,03`, cả 4 cài đặt (`Apriori scratch`, `Apriori mlxtend`, `FP-Growth`, `ECLAT`) đều tìm ra **chính xác `217` tập phổ biến**.

### 2. So sánh thời gian chạy và bộ nhớ (Benchmark)
Trích từ [kt2_algorithm_benchmark.csv](file:///D:/Học%20Máy/outputs/tables/kt2_algorithm_benchmark.csv) (biểu đồ: `outputs/figures/benchmark_time_memory.png`):

| Ngưỡng `min_support` | Số tập phổ biến | Apriori (scratch) | Apriori (`mlxtend`) | FP-Growth (`mlxtend`) | ECLAT (TID-bitset) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0,050` | 56 | 0,97 s / 1,06 MB | 0,16 s / 52,52 MB | 1,59 s / 7,52 MB | **0,30 s / 0,43 MB** |
| `0,040` | 103 | 1,46 s / 1,04 MB | 0,52 s / 167,88 MB | 2,40 s / 14,51 MB | **0,35 s / 0,46 MB** |
| `0,030` | 217 | 3,06 s / 3,66 MB | 1,50 s / 556,15 MB | 3,93 s / 25,31 MB | **0,35 s / 0,50 MB** |
| `0,025` | 333 | 4,45 s / 7,46 MB | 3,07 s / 1.081,20 MB | 4,34 s / 33,21 MB | **0,45 s / 0,55 MB** |
| `0,020` | 434 | 5,14 s / 7,51 MB | 3,23 s / 1.098,75 MB | 4,74 s / 33,46 MB | **0,44 s / 0,59 MB** |

**Nhận xét:**
- `Apriori (mlxtend)` chạy nhanh nhờ NumPy vector hóa nhưng **bùng nổ bộ nhớ** lên tới **~1,10 GB** ở `min_support = 0,02` do tạo ma trận ứng viên lớn.
- `FP-Growth (mlxtend)` giữ bộ nhớ rất ổn định (**~33 MB**) so với Apriori thư viện.
- `Apriori (Python scratch)` tuy dùng Python thuần nhưng chỉ tốn **7,51 MB** nhờ lưu ID số nguyên và cắt tỉa chặt.
- `ECLAT (TID-bitset)` (mở rộng KT3) vượt trội nhất cả về tốc độ (**0,44 s**, nhanh gấp ~11 lần Apriori scratch) lẫn bộ nhớ (**0,59 MB**).

### 3. Kiểm định chéo 5-Fold & Phân tích lỗi
- Trên cấu hình khởi đầu (`min_support=0,02, min_confidence=0,30, min_lift=1,2`), 5-Fold CV trên Train ([kt2_cv_initial_results.csv](file:///D:/Học%20Máy/outputs/tables/kt2_cv_initial_results.csv)) cho kết quả ổn định: số luật `285–346`, `val_mean_lift = 7,98–9,00`, tỷ lệ giữ `val_lift > 1` đạt **100%** ở cả 5 fold.
- Phân tích lỗi ([kt2_error_weak_rules_analysis.csv](file:///D:/Học%20Máy/outputs/tables/kt2_error_weak_rules_analysis.csv)): Khi không lọc chặt Lift, xuất hiện `27` luật có `1,2 ≤ Lift < 3` với đặc điểm chung là `consequent_support` cao (`0,127` so với `0,065` ở nhóm luật mạnh) — chứng tỏ dùng riêng `Confidence` dễ dẫn đến gợi ý thiên vị về hàng phổ biến sẵn.

---

## III. BÀI KIỂM TRA 3 – TỐI ƯU HÓA, CẢI TIẾN VÀ SO SÁNH

### 1. Nghiên cứu Ablation (cùng cách chia 80/20 theo thời gian)
Trích từ [kt3_ablation_study.csv](file:///D:/Học%20Máy/outputs/tables/kt3_ablation_study.csv) (biểu đồ: `outputs/figures/kt3_ablation_comparison.png`):

| Cấu hình | Hóa đơn Train/Test | Số luật | Lift Train TB | Lift Test TB | Tổng quát Test | Luật dính phí ship |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| A. Giữ mã phí ship (`POST`, `DOT`, `M`...) | 14.655 / 3.664 | 276 | 7,62 | 11,54 | 99,6% | **14** |
| B. Loại mã phi sản phẩm | 14.618 / 3.655 | 280 | 7,74 | 11,51 | 99,6% | **0** |
| C. Chỉ thị trường **United Kingdom** | 13.204 / 3.302 | 335 | **7,88** | 11,34 | **99,7%** | **0** |
| D. Chỉ thị trường France | 292 / 74 | 4.069 | 6,07 | 3,84 | 18,1% | 0 |
| E. Chỉ thị trường Germany | 340 / 86 | 1.470 | 7,87 | 7,13 | 11,6% | 0 |

**Nhận xét quan trọng:**
1. Loại bỏ mã phi sản phẩm xóa sạch **14 luật giả** liên quan đến phí vận chuyển/manual.
2. Thị trường nhỏ như France/Germany gặp **quá khớp nghiêm trọng** do số lượng hóa đơn quá ít (tỷ lệ tổng quát hóa chỉ 18,1% và 11,6%). Phân khúc riêng UK là lựa chọn đúng đắn.

### 2. Tinh chỉnh siêu tham số trên 5-Fold Train CV (không dùng Test)
- Lưới tìm kiếm: `min_support ∈ {0,015; 0,020; 0,025; 0,030}` × `min_confidence ∈ {0,25; 0,35; 0,45; 0,55}` (biểu đồ: `outputs/figures/kt3_tuning_heatmap.png`).
- Cấu hình tối ưu chọn từ Train CV: **`min_support = 0,015`**, **`min_confidence = 0,55`** (`Val Lift = 10,239`, `Retention = 100,0%`).

### 3. So sánh cuối cùng (Baseline → KT2 → KT3)
Trích từ [kt4_final_comparison.csv](file:///D:/Học%20Máy/outputs/tables/kt4_final_comparison.csv):

| Mô hình | Số luật | Confidence Train TB | Lift Train TB | Lift Test TB | Tỷ lệ tổng quát Test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (Ghép cặp Top-10) | 90 | 0,185 | 1,814 | — | — |
| KT2 – FP-Growth (`sup=0,02, conf=0,30`) | 335 | 0,492 | 7,878 | 11,336 | 99,7% |
| **KT3 – FP-Growth tối ưu (`sup=0,015, conf=0,55`)** | **271** | **0,654** | **9,522** | **13,587** | **98,2%** |

Mô hình tối ưu nâng **Confidence TB gấp 3,5×** (`0,185 → 0,654`) và **Lift TB gấp 5,2×** (`1,814 → 9,522`) so với Baseline, đồng thời đạt `Lift Test TB = 13,587` với `98,2%` luật giữ nguyên tương quan dương trên dữ liệu tương lai (`outputs/figures/kt3_train_vs_test_lift.png`).

---

## IV. TRỰC QUAN HÓA MẠNG LUẬT & ỨNG DỤNG KINH DOANH

Từ mạng lưới luật kết hợp (`outputs/figures/association_rules_network.png`) và bảng Top-25 ([kt4_final_top25_rules.csv](file:///D:/Học%20Máy/outputs/tables/kt4_final_top25_rules.csv)), nổi bật 5 cụm sản phẩm gắn kết mạnh:
1. **Túi picnic Paisley** (`SCANDINAVIAN` ↔ `PINK VINTAGE`): `Lift = 23,62`, `Confidence = 64,7%–69,5%`.
2. **Bát kẹo trang trí** (`SMALL MARSHMALLOWS PINK BOWL` ↔ `SMALL DOLLY MIX DESIGN ORANGE BOWL`): `Lift = 23,44`, `Confidence = 67,5%–78,3%`.
3. **Gối Feltcraft** (`BUTTERFLY`, `RABBIT`, `OWL`): `Lift = 19,37–21,71`.
4. **Dòng túi Charlotte Bag** (`WOODLAND`, `STRAWBERRY`, `SUKI DESIGN`, `RED RETROSPOT`, `PINK POLKADOT`): `Lift = 14,6–15,5`, tạo thành cụm tam giác/tứ giác mạnh.
5. **Bộ tách trà Regency Teacup & Saucer** (`PINK`, `GREEN`, `ROSES`): `Lift = 14,54`, `Confidence = 68,6%–71,8%`.

**Đề xuất ứng dụng:**
- **Bán kèm (Cross-selling / "Frequently Bought Together"):** Hiển thị gợi ý tự động sản phẩm cùng bộ màu/chủ đề ở trang sản phẩm và bước thanh toán.
- **Tạo combo giảm giá nhẹ (Bundle):** Đóng gói theo cụm `Regency Teacup` (3 màu) hoặc `Charlotte Bag` để tăng giá trị đơn hàng trung bình (AOV).
- **Sắp xếp kệ hàng / kho (Cross-merchandising & Slotting):** Bố trí các sản phẩm có `Lift > 14` gần nhau trong kho/trên kệ để rút ngắn thời gian lấy hàng và kích thích mua thêm.

---

## V. HẠN CHẾ, HƯỚNG PHÁT TRIỂN & CÔNG BỐ SỬ DỤNG AI

### Hạn chế & hướng phát triển
- Dữ liệu chứa nhiều khách hàng bán buôn (`Quantity` lớn) và tập trung tại UK (~91%), chưa tách riêng khách hàng bán lẻ cá nhân (`B2C`) và bán sỉ (`B2B`).
- Tập giới hạn Top-250 sản phẩm phổ biến trên Train giúp benchmark Apriori thuần Python công bằng nhưng bỏ lỡ các sản phẩm ngách (long-tail).
- **Hướng phát triển:** Phân tách giỏ B2C/B2B theo `CustomerID`, áp dụng **Sequence Mining (PrefixSpan)** theo thời gian và xây dựng API gợi ý đơn giản.

### Minh bạch sử dụng công cụ AI tạo sinh
Theo mục V.5 trong `Tiêu chí chấm.txt`, nhóm khai báo rõ: đã sử dụng trợ lý AI để hỗ trợ xây dựng khung mã nguồn Python (`src/`, `main.py`), định dạng biểu đồ và tổng hợp báo cáo markdown. Toàn bộ số liệu thực nghiệm do chương trình `python main.py` tự động sinh từ bộ dữ liệu gốc Online Retail (UCI); các thành viên trong nhóm chịu trách nhiệm kiểm tra, chạy lại và giải thích toàn bộ thuật toán, mã nguồn và kết quả khi vấn đáp.
