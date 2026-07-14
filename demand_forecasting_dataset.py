import joblib
import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
plt.rcParams['font.family'] = 'DejaVu Sans'  

# ==================== BƯỚC 1: KHẢO SÁT DỮ LIỆU ====================
print("="*70)
print("BƯỚC 1: KHẢO SÁT DỮ LIỆU BAN ĐẦU")
print("="*70)

# Lấy thư mục chứa file .py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Đường dẫn tuyệt đối tới file CSV
csv_path = os.path.join(BASE_DIR, "demand_forecasting_dataset.csv")

print("Đọc dữ liệu từ:", csv_path)

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Không tìm thấy file:\n{csv_path}")

df = pd.read_csv(csv_path)

print(f"\n-> Kích thước dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột")
print(f"\n-> Kiểu dữ liệu từng cột:\n{df.dtypes}")
print(f"\n-> Số lượng giá trị thiếu (null) từng cột:\n{df.isnull().sum()}")
print(f"\n-> Số dòng trùng lặp: {df.duplicated().sum()}")
print(f"\n-> Thống kê mô tả các biến số:\n{df.describe()}")
print(f"\n-> Phân bố biến phân loại 'Category':\n{df['Category'].value_counts()}")
print(f"\n-> Phân bố biến 'Promotion' (0=không KM, 1=có KM):\n{df['Promotion'].value_counts()}")

Q1 = df['Quantity_to_Order'].quantile(0.25)
Q3 = df['Quantity_to_Order'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
n_outliers = ((df['Quantity_to_Order'] < lower) | (df['Quantity_to_Order'] > upper)).sum()
print(f"\n-> Biến mục tiêu Quantity_to_Order: min={df['Quantity_to_Order'].min()}, "
      f"max={df['Quantity_to_Order'].max()}, mean={df['Quantity_to_Order'].mean():.2f}")
print(f"-> Số lượng outlier (theo IQR) trong Quantity_to_Order: {n_outliers} "
      f"({n_outliers/len(df)*100:.1f}%) -> Đây là đặc điểm tự nhiên của dữ liệu bán hàng "
      f"(nhiều đơn = 0 khi không có nhu cầu đặt thêm hàng), không loại bỏ.")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
sns.histplot(df['Quantity_to_Order'], bins=40, ax=axes[0,0], color='steelblue')
axes[0,0].set_title('Phân bố Quantity_to_Order')

sns.boxplot(x='Category', y='Quantity_to_Order', data=df, ax=axes[0,1])
axes[0,1].set_title('Quantity_to_Order theo Category')
axes[0,1].tick_params(axis='x', rotation=45)

sns.scatterplot(x='Sales', y='Quantity_to_Order', hue='Promotion', data=df, ax=axes[0,2], alpha=0.4)
axes[0,2].set_title('Sales vs Quantity_to_Order')

sns.scatterplot(x='Stock', y='Quantity_to_Order', data=df, ax=axes[1,0], alpha=0.4, color='green')
axes[1,0].set_title('Stock vs Quantity_to_Order')

sns.boxplot(x='Promotion', y='Quantity_to_Order', data=df, ax=axes[1,1])
axes[1,1].set_title('Quantity_to_Order theo Promotion')

corr = df[['Sales','Stock','Price','Promotion','Quantity_to_Order']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=axes[1,2])
axes[1,2].set_title('Ma trận tương quan')

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "eda_overview.png"), dpi=120)
plt.close()
print("\n-> Đã lưu biểu đồ khảo sát tổng quan: eda_overview.png")


# BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU

print("\n" + "="*70)
print("BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU")
print("="*70)

df_processed = df.copy()

df_processed['Date'] = pd.to_datetime(df_processed['Date'])
df_processed['Year'] = df_processed['Date'].dt.year
df_processed['Month'] = df_processed['Date'].dt.month
df_processed['Day'] = df_processed['Date'].dt.day
df_processed['DayOfWeek'] = df_processed['Date'].dt.dayofweek
df_processed['Quarter'] = df_processed['Date'].dt.quarter
print("-> Đã tách cột 'Date' thành: Year, Month, Day, DayOfWeek, Quarter")

le = LabelEncoder()
df_processed['Category_encoded'] = le.fit_transform(df_processed['Category'])
category_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print(f"-> Đã mã hóa cột 'Category' (Label Encoding): {category_mapping}")


missing_before = df_processed.isnull().sum().sum()
df_processed = df_processed.fillna(df_processed.median(numeric_only=True))
print(f"-> Kiểm tra lại giá trị thiếu: {missing_before} -> đã xử lý (nếu có) bằng median")


feature_cols = ['Sales', 'Stock', 'Price', 'Promotion', 'Category_encoded',
                 'Year', 'Month', 'Day', 'DayOfWeek', 'Quarter']
target_col = 'Quantity_to_Order'

X = df_processed[feature_cols]
y = df_processed[target_col]

print(f"\n-> Các đặc trưng (features) sử dụng để huấn luyện: {feature_cols}")
print(f"-> Biến mục tiêu (target): {target_col}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\n-> Chia dữ liệu: {len(X_train)} mẫu train, {len(X_test)} mẫu test (80/20)")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("-> Đã chuẩn hóa dữ liệu (StandardScaler) cho Linear Regression")

# BƯỚC 3: HUẤN LUYỆN 3 MÔ HÌNH

print("\n" + "="*70)
print("BƯỚC 3: HUẤN LUYỆN MÔ HÌNH")
print("="*70)

results = {}
predictions = {}


print("\n-> Đang huấn luyện Linear Regression...")
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
pred_lr = lr.predict(X_test_scaled)
pred_lr = np.clip(pred_lr, 0, None)  # số lượng đặt hàng không thể âm
predictions['Linear Regression'] = pred_lr

print("-> Đang huấn luyện Decision Tree Regressor...")
dt = DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)
predictions['Decision Tree Regressor'] = pred_dt


print("-> Đang huấn luyện Random Forest Regressor...")
rf = RandomForestRegressor(
    n_estimators=300, max_depth=15, min_samples_leaf=3,
    random_state=RANDOM_STATE, n_jobs=-1
)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
predictions['Random Forest Regressor'] = pred_rf

print("-> Đã huấn luyện xong cả 3 mô hình.")
# Lưu mô hình Random Forest
joblib.dump(rf, os.path.join(BASE_DIR, "random_forest_model.pkl"))
print("Đã lưu mô hình Random Forest thành công!")

# BƯỚC 4: ĐÁNH GIÁ VÀ SO SÁNH

print("\n" + "="*70)
print("BƯỚC 4: ĐÁNH GIÁ KẾT QUẢ")
print("="*70)

for name, pred in predictions.items():
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('R2', ascending=False)
print("\n-> Bảng so sánh hiệu suất 3 mô hình (trên tập test):\n")
print(results_df.to_string(float_format=lambda x: f'{x:.3f}'))

best_model_name = results_df['R2'].idxmax()
print(f"\n-> Mô hình có R2 cao nhất (hiệu suất tốt nhất): {best_model_name}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = ['MAE', 'RMSE', 'R2']
colors = ['#4C72B0', '#DD8452', '#55A868']
for i, metric in enumerate(metrics):
    axes[i].bar(results_df.index, results_df[metric], color=colors)
    axes[i].set_title(f'So sánh {metric}')
    axes[i].tick_params(axis='x', rotation=20)
    for j, v in enumerate(results_df[metric]):
        axes[i].text(j, v, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "model_comparison.png"), dpi=120)
plt.close()
print("\n-> Đã lưu biểu đồ so sánh mô hình: model_comparison.png")

# Biểu đồ dự đoán vs thực tế cho từng mô hình
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (name, pred) in enumerate(predictions.items()):
    axes[i].scatter(y_test, pred, alpha=0.3, s=10)
    axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[i].set_xlabel('Thực tế')
    axes[i].set_ylabel('Dự đoán')
    axes[i].set_title(name)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "prediction_vs_actual.png"), dpi=120)
plt.close()
print("-> Đã lưu biểu đồ dự đoán vs thực tế: prediction_vs_actual.png")

# BƯỚC 5: CHỌN MÔ HÌNH TỐT NHẤT (RANDOM FOREST) - PHÂN TÍCH SÂU

print("\n" + "="*70)
print("BƯỚC 5: PHÂN TÍCH MÔ HÌNH ĐƯỢC CHỌN - RANDOM FOREST REGRESSOR")
print("="*70)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\n-> Mức độ quan trọng của từng đặc trưng (Feature Importance):")
print(feature_importance.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance, palette='viridis')
plt.title('Random Forest - Mức độ quan trọng của đặc trưng')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "feature_importance.png"), dpi=120)
plt.close()
print("\n-> Đã lưu biểu đồ feature importance: feature_importance.png")




# Lưu kết quả tổng hợp ra file JSON để tham khảo
summary = {
    'data_shape': list(df.shape),
    'features_used': feature_cols,
    'target': target_col,
    'model_comparison': results_df.to_dict(orient='index'),
    'best_model': best_model_name,
    'random_forest_params': rf.get_params(),
    'feature_importance': feature_importance.set_index('feature')['importance'].to_dict()
}
with open(os.path.join(BASE_DIR, "results_summary.json"),
          "w",
          encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print("\n" + "="*70)
print("HOÀN TẤT!")
print("="*70)