import kagglehub
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt

# Download latest version
path = kagglehub.dataset_download(
    "ninzaami/loan-predication",
        output_dir="../datasets/loan-approval"
    )

print("Path to dataset files:", path)

# Tìm tất cả file .csv trong thư mục path (find all .csv files)
csv_files = list(Path(path).glob("*.csv"))

# Đọc file đầu tiên tìm được (read the first file)
df = pd.read_csv(csv_files[0])

pd.set_option('display.max_columns', None) # Hiện hết cột khi in

print(df.head())
print(df.info())

# 1. Tách X, y (giả sử cột mục tiêu là 'Loan_Status')
X = df.drop(columns=["Loan_Status", "Loan_ID"])  # Bỏ cột ID nếu có
y = LabelEncoder().fit_transform(df["Loan_Status"])

# Chia tập train/test (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Tự động phân loại cột số và cột chữ
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns

# 3. Tạo Pipeline riêng cho từng loại cột
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 4. Gộp lại bằng ColumnTransformer
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# 5. Ghép preprocessor với mô hình (Model) thành 1 Pipeline hoàn chỉnh
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42))
])

# Huấn luyện & tìm siêu tham số tốt nhất (Hyperparameter Tuning)
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
}

grid = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)

print("Tham số tốt nhất (Best params):", grid.best_params_)
print("Điểm F1 tốt nhất (CV score):", round(grid.best_score_, 4))

# Đánh giá (Evaluate) trên tập test bằng mô hình tốt nhất
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["Thực tế: Từ chối (0)", "Thực tế: Duyệt (1)"],
    columns=["Dự đoán: Từ chối (0)", "Dự đoán: Duyệt (1)"]
)   
print("Ma trận nhầm lẫn (Confusion Matrix):")
print(cm_df)

# Precision, Recall, F1-score, averaging
print("\nBáo cáo phân loại (Classification Report):")  
print(classification_report(y_test, y_pred))

# Vẽ biểu đồ ROC Curve
y_prob = best_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate (Tỉ lệ báo nhầm)")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve")
plt.legend()
Path("images").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("images/roc_curve.png", dpi=300)
plt.show()