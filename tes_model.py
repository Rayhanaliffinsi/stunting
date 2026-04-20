import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Memuat Dataset
print("Sedang memproses dataset...")
df = pd.read_csv('data_balita.csv')

# 2. Preprocessing Data
le_jk = LabelEncoder()
df['Jenis Kelamin'] = le_jk.fit_transform(df['Jenis Kelamin'])

le_status = LabelEncoder()
df['Status Gizi'] = le_status.fit_transform(df['Status Gizi'])

# 3. Pembagian Data (80% Latih, 20% Uji)
X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
y = df['Status Gizi']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Implementasi Algoritma Decision Tree dengan Class Weight Balancing
# Parameter 'balanced' menyesuaikan bobot secara otomatis berbanding terbalik dengan frekuensi kelas
dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')
dt.fit(X_train, y_train)

# 5. Pengujian Model
y_pred = dt.predict(X_test)

# 6. Output Hasil ke Terminal
print("\n" + "="*60)
print("             HASIL EVALUASI MODEL SETELAH BALANCING             ")
print("="*60)

# Metrik Akurasi
acc = accuracy_score(y_test, y_pred)
print(f"Akurasi Keseluruhan: {acc*100:.2f}%")
print("-" * 60)

# Metrik Detail (Presisi, Recall, F1-Score)
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_status.classes_))
print("-" * 60)

# Matriks Kebingungan (Confusion Matrix)
print("Confusion Matrix (Tabel Perbandingan):")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=le_status.classes_, columns=le_status.classes_)
print(cm_df)
print("="*60)