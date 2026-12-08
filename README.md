# Loan Approval Prediction

Dự án dự đoán khả năng duyệt hồ sơ vay vốn (Loan Approval) sử dụng mô hình Random Forest với thư viện `scikit-learn` với quy trình chuẩn: tiền xử lý bằng `Pipeline`, tối ưu siêu tham số bằng `GridSearchCV` và đánh giá mô hình qua `Confusion Matrix`, `Classification Report`, `ROC Curve`.

## 1. Dữ liệu (Dataset)
- Lấy dataset từ Kaggle (`ninzaami/loan-predication`)
- Khám phá dataset:

| Cột | Mô tả |
| --- | --- |
| `Gender` | Nam/Nữ |
| `Married` | Đã kết hôn chưa |
| `Dependents` | Số người phụ thuộc |
| `Education` | Trình độ học vấn |
| `Self_Employed` | Tự kinh doanh? |
| `ApplicantIncome` | Thu nhập ứng viên |
| `CoapplicantIncome` | Thu nhập người đồng vay |
| `LoanAmount` | Số tiền vay |
| `Loan_Amount_Term` | Thời hạn vay |
| `Credit_History` | Có lịch sử tín dụng không |
| `Property_Area` | Thành thị/Nông thôn |
| `Loan_Status` | ✅ Có được duyệt hay không (Nhãn mục tiêu - Target) |

## 2. Tiền xử lý & Mô hình (Preprocessing & Pipeline)
- **Xác định `X`, `y` và chia tập Train/Test trước:**
  - `y` là `Loan_Status`: khoản vay có được phê duyệt hay không.
  - `X` là các thông tin của hồ sơ vay (người đi vay, khoản vay).
  - Sau khi tách `X`, `y` thì chia tập train/test trước khi biến đổi để tránh rò rỉ dữ liệu (data leakage).
- **Tiền xử lý (Preprocessing):**
  - **Cột đặc trưng (`X` - Features):**
    - **Cột số (`num_cols`):** Điền giá trị thiếu (missing values) bằng `SimpleImputer(strategy="median")`, sau đó chuẩn hóa thang đo bằng `StandardScaler()`.
    - **Cột phân loại (`cat_cols`):** Điền giá trị thiếu bằng `SimpleImputer(strategy="most_frequent")` (giá trị xuất hiện nhiều nhất), sau đó mã hóa thành dạng số bằng `OneHotEncoder(handle_unknown="ignore")`.
  - **Cột mục tiêu (`y` - Target):** Mã hóa sang dạng số (`0`/`1`) bằng `LabelEncoder`.

## 3. Đánh giá kết quả
- **Lựa chọn và Huấn luyện mô hình** 
Mô hình sử dụng là random forrest
Được hyperparameter tuning để tìm tham số tốt nhất
- **Siêu tham số tối ưu (`GridSearchCV`):** `max_depth=5`, `n_estimators=200` (F1-score trên tập CV đạt `0.8453`).
Sau đó được huấn luyện

- **Đánh giá**
đánh giá kết quả bằng `Confusion Matrix`, `Classification Report` và biểu đồ `ROC Curve`.

- **Kết quả trên tập Test (123 mẫu):**
  - **Accuracy:** `0.84` (84%)
  - ![ROC Curve](images/roc_curve.png) 
  - **Nhóm Duyệt (`1` - 85 mẫu):** `Precision = 0.86`, `Recall = 0.92`, `F1-score = 0.89` — mô hình nhận diện rất tốt các hồ sơ đủ điều kiện vay.
  - **Nhóm Từ chối (`0` - 38 mẫu):** `Precision = 0.78`, `Recall = 0.66`, `F1-score = 0.71` — cải thiện rõ rệt so với trước, giảm đáng kể tình trạng duyệt nhầm hồ sơ xấu.
- **Nhận xét:** Mô hình đạt độ chính xác tổng thể tốt (`84%`) và cân bằng hơn hẳn giữa hai lớp (`macro avg F1 = 0.80`). Vẫn còn một phần hồ sơ từ chối bị sót (`Recall = 0.66`), nhưng hiệu năng hiện tại đã ổn định và đáng tin cậy hơn cho bài toán phân loại.

