import csv
import os

import joblib
import numpy as np
from flask import Flask, render_template_string, request


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model_random_forest.pkl")
FITUR_PATH = os.path.join(BASE_DIR, "model", "fitur_model.pkl")
HISTORY_PATH = os.path.join(BASE_DIR, "dataset", "daily_history.csv")

DEFAULT_FITUR = [
    "hari",
    "bulan",
    "tahun",
    "hari_dalam_minggu",
    "lag_1",
    "lag_7",
    "rata_rata_7_hari",
]
MODEL_MAE = 0.59
MODEL_RMSE = 0.71
DEFAULT_INPUT = {
    "hari": 18,
    "bulan": 2,
    "tahun": 2025,
    "hdm": 1,
    "lag_1": 2,
    "lag_7": 2,
    "rata7": 2.0,
}

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
fitur_model = joblib.load(FITUR_PATH) if os.path.exists(FITUR_PATH) else DEFAULT_FITUR

with open(HISTORY_PATH, newline="", encoding="utf-8-sig") as history_file:
    history_rows = list(csv.DictReader(history_file))

if not history_rows:
    raise ValueError("Dataset daily_history.csv kosong.")

history_values = [float(row["jumlah_penyewaan"]) for row in history_rows]
history_start = history_rows[0]["tanggal"]
history_end = history_rows[-1]["tanggal"]
history_days = len(history_rows)
total_rentals = sum(history_values)
average_rentals = total_rentals / history_days


HTML_PAGE = """
<!doctype html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{{ page_title }} - RentPredict</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #f4f7fb; color: #172b4d; font-family: "Segoe UI", sans-serif; }
        .navbar { background: #124e96; }
        .navbar .nav-link { color: #d7e5f7; border-radius: 8px; margin-left: 4px; }
        .navbar .nav-link.active, .navbar .nav-link:hover { color: #fff; background: #ffffff24; }
        .card { border: 0; border-radius: 14px; box-shadow: 0 4px 16px #172b4d12; }
        .result-box { background: #e8f1ff; border-left: 5px solid #0d6efd; border-radius: 10px; }
        .stat-value { color: #0d6efd; }
    </style>
</head>
<body>
<nav class="navbar navbar-expand-lg navbar-dark py-3">
    <div class="container">
        <a class="navbar-brand fw-bold" href="{{ url_for('dashboard') }}">RentPredict</a>
        <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#mainNav" aria-label="Buka navigasi">
            <span class="navbar-toggler-icon"></span>
        </button>
        <div class="collapse navbar-collapse" id="mainNav">
            <div class="navbar-nav ms-auto">
                <a class="nav-link {% if active_page == 'dashboard' %}active{% endif %}" href="{{ url_for('dashboard') }}">Dashboard</a>
                <a class="nav-link {% if active_page == 'prediction' %}active{% endif %}" href="{{ url_for('predict') }}">Prediksi Penyewaan Mobil</a>
                <a class="nav-link {% if active_page == 'evaluation' %}active{% endif %}" href="{{ url_for('evaluation') }}">Evaluasi Model</a>
            </div>
        </div>
    </div>
</nav>

<main class="container py-4 py-md-5">
    {% if error %}
    <div class="alert alert-danger" role="alert">{{ error }}</div>
    {% endif %}

    {% if active_page == 'dashboard' %}
    <div class="mb-4">
        <h1 class="h3 fw-bold">Dashboard</h1>
        <p class="text-secondary mb-0">Ringkasan data dan performa prediksi penyewaan mobil.</p>
    </div>
    <div class="row g-3 mb-4">
        <div class="col-md-6 col-xl-3">
            <div class="card h-100"><div class="card-body">
                <div class="small text-secondary">Hari dalam data</div>
                <div class="fs-3 fw-bold stat-value">{{ history_days }}</div>
            </div></div>
        </div>
        <div class="col-md-6 col-xl-3">
            <div class="card h-100"><div class="card-body">
                <div class="small text-secondary">Total penyewaan tercatat</div>
                <div class="fs-3 fw-bold stat-value">{{ total_rentals_display }}</div>
            </div></div>
        </div>
        <div class="col-md-6 col-xl-3">
            <div class="card h-100"><div class="card-body">
                <div class="small text-secondary">Rata-rata penyewaan / hari</div>
                <div class="fs-3 fw-bold stat-value">{{ "%.2f"|format(average_rentals) }}</div>
            </div></div>
        </div>
        <div class="col-md-6 col-xl-3">
            <div class="card h-100"><div class="card-body">
                <div class="small text-secondary">Rentang data</div>
                <div class="fw-semibold mt-2">{{ history_start }} – {{ history_end }}</div>
            </div></div>
        </div>
    </div>
    <div class="row g-3">
        <div class="col-md-6">
            <div class="card h-100"><div class="card-body">
                <h2 class="h5 fw-bold">Model</h2>
                <p class="text-secondary">Random Forest Regression untuk memperkirakan jumlah penyewaan harian.</p>
                <a class="btn btn-primary" href="{{ url_for('predict') }}">Buka prediksi</a>
            </div></div>
        </div>
        <div class="col-md-6">
            <div class="card h-100"><div class="card-body">
                <h2 class="h5 fw-bold">Hasil pengujian model</h2>
                <div class="d-flex gap-4">
                    <div><span class="small text-secondary">MAE</span><div class="fs-5 fw-bold">{{ "%.2f"|format(model_mae) }}</div></div>
                    <div><span class="small text-secondary">RMSE</span><div class="fs-5 fw-bold">{{ "%.2f"|format(model_rmse) }}</div></div>
                </div>
                <a class="btn btn-outline-primary mt-3" href="{{ url_for('evaluation') }}">Lihat evaluasi</a>
            </div></div>
        </div>
    </div>

    {% elif active_page == 'prediction' %}
    <div class="mb-4">
        <h1 class="h3 fw-bold">Prediksi Penyewaan Mobil</h1>
        <p class="text-secondary mb-0">Masukkan tujuh fitur yang dibutuhkan model untuk menghitung estimasi.</p>
    </div>
    <div class="row g-3">
        <div class="col-lg-7">
            <div class="card">
                <div class="card-body p-4">
                    <form action="{{ url_for('predict') }}" method="post">
                        <div class="row g-3">
                            <div class="col-md-4">
                                <label class="form-label" for="hari">Tanggal (1–31)</label>
                                <input id="hari" type="number" min="1" max="31" name="hari" class="form-control" value="{{ form.hari }}" required>
                            </div>
                            <div class="col-md-4">
                                <label class="form-label" for="bulan">Bulan (1–12)</label>
                                <input id="bulan" type="number" min="1" max="12" name="bulan" class="form-control" value="{{ form.bulan }}" required>
                            </div>
                            <div class="col-md-4">
                                <label class="form-label" for="tahun">Tahun</label>
                                <input id="tahun" type="number" min="2020" max="2030" name="tahun" class="form-control" value="{{ form.tahun }}" required>
                            </div>
                            <div class="col-md-6">
                                <label class="form-label" for="hdm">Hari dalam minggu</label>
                                <select id="hdm" name="hari_dalam_minggu" class="form-select" required>
                                    <option value="0" {% if form.hdm == 0 %}selected{% endif %}>Senin (0)</option>
                                    <option value="1" {% if form.hdm == 1 %}selected{% endif %}>Selasa (1)</option>
                                    <option value="2" {% if form.hdm == 2 %}selected{% endif %}>Rabu (2)</option>
                                    <option value="3" {% if form.hdm == 3 %}selected{% endif %}>Kamis (3)</option>
                                    <option value="4" {% if form.hdm == 4 %}selected{% endif %}>Jumat (4)</option>
                                    <option value="5" {% if form.hdm == 5 %}selected{% endif %}>Sabtu (5)</option>
                                    <option value="6" {% if form.hdm == 6 %}selected{% endif %}>Minggu (6)</option>
                                </select>
                            </div>
                            <div class="col-md-6">
                                <label class="form-label" for="lag_1">Jumlah penyewaan H-1</label>
                                <input id="lag_1" type="number" step="any" name="lag_1" class="form-control" value="{{ form.lag_1 }}" required>
                            </div>
                            <div class="col-md-6">
                                <label class="form-label" for="lag_7">Jumlah penyewaan H-7</label>
                                <input id="lag_7" type="number" step="any" name="lag_7" class="form-control" value="{{ form.lag_7 }}" required>
                            </div>
                            <div class="col-md-6">
                                <label class="form-label" for="rata7">Rata-rata penyewaan 7 hari</label>
                                <input id="rata7" type="number" step="any" name="rata_rata_7_hari" class="form-control" value="{{ form.rata7 }}" required>
                            </div>
                        </div>
                        <button type="submit" class="btn btn-primary btn-lg w-100 mt-4">Lihat Prediksi</button>
                    </form>
                </div>
            </div>
        </div>
        <div class="col-lg-5">
            <div class="card h-100"><div class="card-body p-4 text-center">
                <h2 class="h5 fw-bold text-start">Hasil Prediksi</h2>
                {% if prediction is not none %}
                <div class="result-box p-4 mt-4">
                    <div class="small text-secondary fw-semibold">ESTIMASI MODEL</div>
                    <div class="display-5 fw-bold text-primary my-2">{{ "%.2f"|format(prediction) }}</div>
                    <div class="text-secondary">penyewaan per hari (rata-rata)</div>
                </div>
                <div class="mt-4">
                    <div class="small text-secondary">Perkiraan jumlah setelah pembulatan</div>
                    <div class="fs-2 fw-bold">{{ rounded_prediction }} penyewaan / hari</div>
                </div>
                <p class="small text-secondary mt-3 mb-0">Nilai model dapat berupa pecahan. Jumlah di atas dibulatkan ke bilangan terdekat untuk memudahkan pembacaan.</p>
                {% else %}
                <p class="text-secondary my-5">Isi data di sebelah kiri untuk melihat estimasi dan jumlah penyewaan.</p>
                {% endif %}
            </div></div>
        </div>
    </div>

    {% else %}
    <div class="mb-4">
        <h1 class="h3 fw-bold">Evaluasi Model</h1>
        <p class="text-secondary mb-0">Metrik pengujian untuk model Random Forest Regression.</p>
    </div>
    <div class="row g-3">
        <div class="col-md-6">
            <div class="card h-100"><div class="card-body p-4">
                <div class="small text-secondary">Mean Absolute Error (MAE)</div>
                <div class="display-5 fw-bold text-primary">{{ "%.2f"|format(model_mae) }}</div>
                <p class="text-secondary mb-0">Rata-rata selisih absolut antara prediksi dan nilai aktual, dalam penyewaan per hari.</p>
            </div></div>
        </div>
        <div class="col-md-6">
            <div class="card h-100"><div class="card-body p-4">
                <div class="small text-secondary">Root Mean Squared Error (RMSE)</div>
                <div class="display-5 fw-bold text-primary">{{ "%.2f"|format(model_rmse) }}</div>
                <p class="text-secondary mb-0">Metrik error yang memberi penalti lebih besar pada selisih prediksi yang besar.</p>
            </div></div>
        </div>
    </div>
    <div class="alert alert-info mt-4">Semakin kecil nilai MAE dan RMSE, semakin dekat hasil prediksi model dengan nilai aktual pada data pengujian.</div>
    {% endif %}
</main>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


def render_page(active_page, page_title, **context):
    return render_template_string(
        HTML_PAGE,
        active_page=active_page,
        page_title=page_title,
        history_days=history_days,
        history_start=history_start,
        history_end=history_end,
        total_rentals_display=f"{total_rentals:,.0f}".replace(",", "."),
        average_rentals=average_rentals,
        model_mae=MODEL_MAE,
        model_rmse=MODEL_RMSE,
        **context,
    )


@app.route("/", methods=["GET"])
@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_page("dashboard", "Dashboard")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_page(
            "prediction",
            "Prediksi Penyewaan Mobil",
            form=DEFAULT_INPUT,
            prediction=None,
            rounded_prediction=None,
            error="",
        )

    form = {
        "hari": request.form.get("hari", ""),
        "bulan": request.form.get("bulan", ""),
        "tahun": request.form.get("tahun", ""),
        "hdm": request.form.get("hari_dalam_minggu", ""),
        "lag_1": request.form.get("lag_1", ""),
        "lag_7": request.form.get("lag_7", ""),
        "rata7": request.form.get("rata_rata_7_hari", ""),
    }

    if model is None:
        return render_page(
            "prediction",
            "Prediksi Penyewaan Mobil",
            form=form,
            prediction=None,
            rounded_prediction=None,
            error="File model tidak ditemukan di folder model.",
        )

    try:
        feature_values = {
            "hari": int(form["hari"]),
            "bulan": int(form["bulan"]),
            "tahun": int(form["tahun"]),
            "hari_dalam_minggu": int(form["hdm"]),
            "lag_1": float(form["lag_1"]),
            "lag_7": float(form["lag_7"]),
            "rata_rata_7_hari": float(form["rata7"]),
        }
        data_array = np.array([[feature_values[column] for column in fitur_model]])
        raw_prediction = float(model.predict(data_array)[0])
        if not np.isfinite(raw_prediction) or raw_prediction < 0:
            raise ValueError("Model menghasilkan estimasi jumlah yang tidak valid.")
        prediction = round(raw_prediction, 2)
        rounded_prediction = int(np.floor(raw_prediction + 0.5))
    except (ValueError, KeyError) as error:
        return render_page(
            "prediction",
            "Prediksi Penyewaan Mobil",
            form=form,
            prediction=None,
            rounded_prediction=None,
            error=f"Input prediksi tidak valid: {error}",
        )

    form["hari"] = int(form["hari"])
    form["bulan"] = int(form["bulan"])
    form["tahun"] = int(form["tahun"])
    form["hdm"] = int(form["hdm"])
    form["lag_1"] = float(form["lag_1"])
    form["lag_7"] = float(form["lag_7"])
    form["rata7"] = float(form["rata7"])

    return render_page(
        "prediction",
        "Prediksi Penyewaan Mobil",
        form=form,
        prediction=prediction,
        rounded_prediction=rounded_prediction,
        error="",
    )


@app.route("/evaluasi", methods=["GET"])
def evaluation():
    return render_page("evaluation", "Evaluasi Model")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)