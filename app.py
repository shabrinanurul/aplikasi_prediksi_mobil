from flask import Flask, render_template_string, request
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

model = joblib.load('model_random_forest.pth')
daily_df = pd.read_csv('daily_history.csv')
kolom_tgl = daily_df.columns[0]
kolom_jumlah = daily_df.columns[1]
daily_df[kolom_tgl] = pd.to_datetime(daily_df[kolom_tgl])
daily_df = daily_df.sort_values(kolom_tgl).reset_index(drop=True)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prediksi Penyewaan Mobil Harian</title>
    <style>
        * { box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        body { margin: 0; display: flex; min-height: 100vh; background-color: #ffffff; color: #1e293b; }
        .sidebar { width: 260px; background-color: #f8fafc; border-right: 1px solid #e2e8f0; padding: 24px 20px; flex-shrink: 0; }
        .sidebar h2 { font-size: 20px; margin-top: 0; margin-bottom: 20px; color: #0f172a; }
        .sidebar p { font-size: 14px; color: #475569; margin-bottom: 12px; font-weight: 600; }
        .nav-item { display: flex; align-items: center; padding: 10px 12px; margin-bottom: 6px; border-radius: 8px; text-decoration: none; color: #334155; font-size: 15px; }
        .nav-item:hover { background-color: #e2e8f0; }
        .nav-item.active { background-color: #fee2e2; color: #991b1b; font-weight: 600; }
        .radio-circle { width: 16px; height: 16px; border-radius: 50%; border: 2px solid #94a3b8; margin-right: 10px; display: inline-block; position: relative; }
        .nav-item.active .radio-circle { border-color: #dc2626; background-color: #dc2626; }
        .nav-item.active .radio-circle::after { content: ''; width: 6px; height: 6px; background: white; border-radius: 50%; position: absolute; top: 3px; left: 3px; }
        .main { flex: 1; padding: 36px 48px; max-width: 1000px; }
        h1 { margin-top: 0; font-size: 28px; color: #0f172a; }
        .subtitle { color: #64748b; margin-bottom: 24px; }
        hr { border: 0; border-top: 1px solid #e2e8f0; margin: 24px 0; }
        .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 28px; }
        .metric-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; }
        .metric-label { font-size: 13px; color: #64748b; margin-bottom: 6px; }
        .metric-value { font-size: 26px; font-weight: bold; color: #0f172a; }
        .form-box { background: #f8fafc; padding: 24px; border-radius: 10px; border: 1px solid #e2e8f0; max-width: 500px; }
        label { display: block; font-weight: 600; margin-bottom: 8px; }
        input[type="date"] { width: 100%; padding: 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 15px; margin-bottom: 16px; }
        button { background-color: #dc2626; color: white; border: none; padding: 11px 20px; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; }
        button:hover { background-color: #b91c1c; }
        .alert-success { margin-top: 20px; padding: 16px; background-color: #dcfce7; border: 1px solid #86efac; color: #166534; border-radius: 8px; font-size: 16px; }
        table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 14px; }
        th, td { border: 1px solid #e2e8f0; padding: 10px 12px; text-align: left; }
        th { background-color: #f1f5f9; }
    </style>
</head>
<body>
    <div class="sidebar">
        <h2>🚗 Navigasi Aplikasi</h2>
        <p>Pilih Halaman:</p>
        <a href="/?page=dashboard" class="nav-item {{ 'active' if page == 'dashboard' else '' }}"><span class="radio-circle"></span> Dashboard</a>
        <a href="/?page=prediksi" class="nav-item {{ 'active' if page == 'prediksi' else '' }}"><span class="radio-circle"></span> Prediksi Penyewaan</a>
        <a href="/?page=evaluasi" class="nav-item {{ 'active' if page == 'evaluasi' else '' }}"><span class="radio-circle"></span> Evaluasi Model</a>
    </div>
    <div class="main">
        {% if page == 'dashboard' %}
            <h1>📊 Dashboard Penyewaan Mobil Harian</h1>
            <p class="subtitle">Ringkasan data historis penyewaan mobil yang digunakan untuk melatih model.</p><hr>
            <div class="metrics">
                <div class="metric-card"><div class="metric-label">Total Hari Tercatat</div><div class="metric-value">{{ total_hari }} Hari</div></div>
                <div class="metric-card"><div class="metric-label">Rata-rata Penyewaan / Hari</div><div class="metric-value">{{ rata_rata }} Unit</div></div>
                <div class="metric-card"><div class="metric-label">Penyewaan Tertinggi</div><div class="metric-value">{{ maksimum }} Unit</div></div>
            </div>
            <h3>10 Data Historis Terbaru</h3>
            <table><tr><th>Tanggal</th><th>Jumlah Penyewaan</th></tr>
                {% for row in recent_rows %}<tr><td>{{ row.tgl }}</td><td>{{ row.jml }} unit</td></tr>{% endfor %}
            </table>
        {% elif page == 'prediksi' %}
            <h1>🔮 Prediksi Penyewaan Mobil Harian</h1>
            <p class="subtitle">Masukkan tanggal untuk memprediksi jumlah penyewaan mobil menggunakan <b>Random Forest Regression</b>.</p><hr>
            <div class="form-box">
                <form method="POST" action="/?page=prediksi">
                    <label for="tanggal">Pilih Tanggal Prediksi:</label>
                    <input type="date" id="tanggal" name="tanggal" value="{{ tanggal_input }}" required>
                    <button type="submit">Prediksi Penyewaan</button>
                </form>
            </div>
            {% if hasil is not none %}
            <div class="alert-success">Estimasi Jumlah Penyewaan pada <b>{{ tanggal_tampil }}</b>: <b>{{ hasil }} unit mobil</b> (Nilai mentah: {{ hasil_mentah }})</div>
            <table>
                <tr><th>Hari</th><th>Bulan</th><th>Tahun</th><th>Hari ke-</th><th>Lag 1</th><th>Lag 7</th><th>Rata-rata 7 Hari</th></tr>
                <tr><td>{{ fitur.hari }}</td><td>{{ fitur.bulan }}</td><td>{{ fitur.tahun }}</td><td>{{ fitur.hari_dalam_minggu }}</td><td>{{ fitur.lag_1 }}</td><td>{{ fitur.lag_7 }}</td><td>{{ fitur.rata_rata_7_hari }}</td></tr>
            </table>
            {% endif %}
        {% elif page == 'evaluasi' %}
            <h1>📈 Evaluasi Model Random Forest Regression</h1>
            <p class="subtitle">Performa model pada data historis penyewaan mobil.</p><hr>
            <div class="metrics">
                <div class="metric-card"><div class="metric-label">MAE (Mean Absolute Error)</div><div class="metric-value">{{ mae }}</div></div>
                <div class="metric-card"><div class="metric-label">RMSE (Root Mean Squared Error)</div><div class="metric-value">{{ rmse }}</div></div>
                <div class="metric-card"><div class="metric-label">R² Score</div><div class="metric-value">{{ r2 }}</div></div>
            </div>
            <h3>Sampel Perbandingan Aktual vs Prediksi (10 Data Terakhir)</h3>
            <table><tr><th>Tanggal</th><th>Aktual</th><th>Prediksi Model</th></tr>
                {% for row in eval_rows %}<tr><td>{{ row.tgl }}</td><td>{{ row.aktual }}</td><td>{{ row.prediksi }}</td></tr>{% endfor %}
            </table>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    page = request.args.get('page', 'prediksi')
    total_hari = len(daily_df)
    rata_rata = round(float(daily_df[kolom_jumlah].mean()), 1)
    maksimum = int(daily_df[kolom_jumlah].max())
    recent_rows = [{'tgl': r[kolom_tgl].strftime('%Y-%m-%d'), 'jml': int(r[kolom_jumlah])} for _, r in daily_df.tail(10).iterrows()]

    hasil, hasil_mentah, tanggal_tampil, fitur = None, None, "", {}
    tanggal_input = datetime.today().strftime('%Y-%m-%d')

    if request.method == 'POST' and page == 'prediksi':
        tanggal_input = request.form['tanggal']
        tgl = pd.to_datetime(tanggal_input)
        tanggal_tampil = tgl.strftime('%d %B %Y')
        hist = daily_df[daily_df[kolom_tgl] < tgl]
        if len(hist) >= 7:
            lag_1, lag_7, rata_7 = float(hist[kolom_jumlah].iloc[-1]), float(hist[kolom_jumlah].iloc[-7]), float(hist[kolom_jumlah].iloc[-7:].mean())
        elif len(hist) > 0:
            lag_1 = float(hist[kolom_jumlah].iloc[-1])
            lag_7, rata_7 = lag_1, float(hist[kolom_jumlah].mean())
        else:
            lag_1 = float(daily_df[kolom_jumlah].mean())
            lag_7 = rata_7 = lag_1

        fitur = {'hari': tgl.day, 'bulan': tgl.month, 'tahun': tgl.year, 'hari_dalam_minggu': tgl.weekday(), 'lag_1': round(lag_1, 2), 'lag_7': round(lag_7, 2), 'rata_rata_7_hari': round(rata_7, 2)}
        pred = model.predict(pd.DataFrame([fitur]))[0]
        hasil_mentah, hasil = round(float(pred), 2), round(float(pred))

    df_eval = daily_df.copy()
    df_eval['hari'], df_eval['bulan'], df_eval['tahun'], df_eval['hari_dalam_minggu'] = df_eval[kolom_tgl].dt.day, df_eval[kolom_tgl].dt.month, df_eval[kolom_tgl].dt.year, df_eval[kolom_tgl].dt.weekday
    df_eval['lag_1'], df_eval['lag_7'], df_eval['rata_rata_7_hari'] = df_eval[kolom_jumlah].shift(1), df_eval[kolom_jumlah].shift(7), df_eval[kolom_jumlah].rolling(7).mean().shift(1)
    df_eval = df_eval.dropna()

    y_actual = df_eval[kolom_jumlah]
    y_pred = model.predict(df_eval[['hari', 'bulan', 'tahun', 'hari_dalam_minggu', 'lag_1', 'lag_7', 'rata_rata_7_hari']])
    mae, rmse, r2 = round(float(mean_absolute_error(y_actual, y_pred)), 2), round(float(np.sqrt(mean_squared_error(y_actual, y_pred))), 2), round(float(r2_score(y_actual, y_pred)), 2)

    df_eval['pred'] = y_pred
    eval_rows = [{'tgl': r[kolom_tgl].strftime('%Y-%m-%d'), 'aktual': int(r[kolom_jumlah]), 'prediksi': round(float(r['pred']), 1)} for _, r in df_eval.tail(10).iterrows()]

    return render_template_string(HTML_TEMPLATE, page=page, total_hari=total_hari, rata_rata=rata_rata, maksimum=maksimum, recent_rows=recent_rows, hasil=hasil, hasil_mentah=hasil_mentah, tanggal_input=tanggal_input, tanggal_tampil=tanggal_tampil, fitur=fitur, mae=mae, rmse=rmse, r2=r2, eval_rows=eval_rows)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
