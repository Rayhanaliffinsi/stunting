from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# ========================
# LOAD & TRAIN MODEL
# ========================
def load_and_train():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(BASE_DIR, 'data_balita.csv'))

    le_jk = LabelEncoder()
    df['Jenis Kelamin'] = le_jk.fit_transform(df['Jenis Kelamin'])

    le_status = LabelEncoder()
    df['Status Gizi'] = le_status.fit_transform(df['Status Gizi'])

    X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
    y = df['Status Gizi']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    dt.fit(X_train, y_train)

    return dt, le_jk, le_status

dt, le_jk, le_status = load_and_train()

# ========================
# ROUTES
# ========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        umur = int(data['umur'])
        jk   = int(data['jenis_kelamin'])   # 0 = Laki-laki, 1 = Perempuan
        tb   = float(data['tinggi_badan'])

        input_data = np.array([[umur, jk, tb]])
        pred  = dt.predict(input_data)
        hasil = le_status.inverse_transform(pred)[0]

        status_lower = hasil.lower()
        if "severely stunted" in status_lower:
            kategori = "severely_stunted"
            pesan    = "Anak terindikasi <strong>sangat pendek</strong> (Severely Stunted). Segera konsultasikan dengan dokter atau ahli gizi untuk intervensi dini."
            emoji    = "⚠️"
        elif "stunted" in status_lower:
            kategori = "stunted"
            pesan    = "Anak terindikasi <strong>pendek</strong> (Stunted). Perhatikan kecukupan gizi dan pola makan bergizi seimbang."
            emoji    = "🔶"
        elif "tinggi" in status_lower:
            kategori = "tinggi"
            pesan    = "Tinggi badan anak <strong>di atas rata-rata</strong> untuk usianya. Tetap jaga keseimbangan nutrisi dan aktivitas fisik."
            emoji    = "🌟"
        else:
            kategori = "normal"
            pesan    = "Pertumbuhan anak berada pada <strong>kondisi normal</strong>. Pertahankan pola makan sehat dan pantau tumbuh kembang secara rutin."
            emoji    = "✅"

        return jsonify({
            'success'  : True,
            'hasil'    : hasil.upper(),
            'kategori' : kategori,
            'pesan'    : pesan,
            'emoji'    : emoji
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)