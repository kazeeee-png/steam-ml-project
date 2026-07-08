import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================
# 0. PASTIKAN FOLDER OUTPUT ADA
# ============================================================
os.makedirs("output", exist_ok=True)

# ============================================================
# 1. LOAD DATASET
# ============================================================
df = pd.read_csv("steam.csv")

print("=== 5 Data Teratas ===")
print(df.head())

print("\n=== Info Dataset ===")
print(df.info())

print("\n=== Nama Kolom ===")
print(df.columns.tolist())

# ============================================================
# 2. PILIH KOLOM YANG DIPAKAI
# ============================================================
columns_needed = [
    'release_date',
    'english',
    'required_age',
    'achievements',
    'platforms',
    'categories',
    'genres',
    'owners',
    'price'
]

existing_columns = [col for col in columns_needed if col in df.columns]
df = df[existing_columns].copy()

print("\n=== Kolom yang dipakai ===")
print(df.columns.tolist())

# ============================================================
# 3. HAPUS DATA KOSONG
# ============================================================
df.dropna(inplace=True)
print("\nJumlah data setelah hapus missing value:", len(df))

# ============================================================
# 4. UBAH RELEASE DATE MENJADI TAHUN
# ============================================================
if 'release_date' in df.columns:
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df = df.dropna(subset=['release_date'])
    df['release_year'] = df['release_date'].dt.year
    df.drop(columns=['release_date'], inplace=True)

# ============================================================
# 5. FUNGSI KONVERSI OWNERS RANGE KE ANGKA
# ============================================================
def convert_owners(owner_range):
    try:
        low, high = owner_range.split('-')
        low = int(low.replace(',', '').strip())
        high = int(high.replace(',', '').strip())
        return (low + high) // 2
    except:
        return np.nan

# ============================================================
# 6. KONVERSI OWNERS
# ============================================================
if 'owners' in df.columns:
    df['owners_numeric'] = df['owners'].apply(convert_owners)
    df.dropna(subset=['owners_numeric'], inplace=True)

# ============================================================
# 7. BUAT TARGET SUCCESS
# ============================================================
median_owners = df['owners_numeric'].median()
df['success'] = (df['owners_numeric'] > median_owners).astype(int)

# owners tidak dipakai lagi sebagai fitur
df.drop(columns=['owners', 'owners_numeric'], inplace=True, errors='ignore')

# ============================================================
# 8. ENCODING DATA KATEGORIKAL
# ============================================================
categorical_cols = []
for col in ['platforms', 'categories', 'genres']:
    if col in df.columns:
        categorical_cols.append(col)

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ============================================================
# 9. PISAH FITUR DAN TARGET
# ============================================================
X = df.drop('success', axis=1)
y = df['success']

print("\n=== Ukuran Fitur ===")
print(X.shape)

print("\n=== Distribusi Target ===")
print(y.value_counts())

# ============================================================
# 10. SPLIT DATA
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 11. TRAIN MODEL
# ============================================================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ============================================================
# 12. PREDIKSI
# ============================================================
y_pred = model.predict(X_test)

# ============================================================
# 13. EVALUASI
# ============================================================
accuracy = accuracy_score(y_test, y_pred)
print("\n=== HASIL EVALUASI ===")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# ============================================================
# 14. CONFUSION MATRIX
# ============================================================
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('output/confusion_matrix.png')
plt.show()

# ============================================================
# 15. FEATURE IMPORTANCE
# ============================================================
importances = model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\n=== 10 Fitur Paling Penting ===")
print(importance_df.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df.head(10), x='Importance', y='Feature')
plt.title('Top 10 Feature Importance')
plt.tight_layout()
plt.savefig('output/feature_importance.png')
plt.show()

# ============================================================
# 16. DISTRIBUSI TARGET
# ============================================================
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Distribusi Kelas Success')
plt.xlabel('Success (0 = Tidak Sukses, 1 = Sukses)')
plt.ylabel('Jumlah Game')
plt.tight_layout()
plt.savefig('output/distribusi_success.png')
plt.show()

print("\nSelesai. Semua output disimpan di folder output/")
