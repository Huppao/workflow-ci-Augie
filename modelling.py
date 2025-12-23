import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
# Pastikan file csv ini ada di satu folder dengan script ini
print("Memuat data...")
data = pd.read_csv('dataset_bersih.csv')

# Hapus data kosong jika ada
data = data.dropna(subset=['clean_text', 'sentiment'])

# 2. Persiapan Data
X = data['clean_text']
y = data['sentiment']

# Encode Label (Negatif/Netral/Positif -> Angka)
le = LabelEncoder()
y = le.fit_transform(y)

# Split Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Setting MLflow
mlflow.set_experiment("Analisis_Sentimen_Augie")

with mlflow.start_run():
    # Definisikan Hyperparameter
    n_estimators = 100
    max_features = 3000

    # Buat Pipeline (TF-IDF -> Random Forest)
    # Pipeline memudahkan kita menyimpan vectorizer dan model sekaligus
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=max_features)),
        ('clf', RandomForestClassifier(n_estimators=n_estimators, random_state=42))
    ])

    # Training
    print("Sedang melatih model...")
    pipeline.fit(X_train, y_train)

    # Evaluasi
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Akurasi: {accuracy}")

    # Logging ke MLflow
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_features", max_features)
    mlflow.log_metric("accuracy", accuracy)

    # Simpan Model & Vectorizer (sebagai satu paket pipeline)
    mlflow.sklearn.log_model(pipeline, "model_sentimen")

    print("Selesai! Model tersimpan di MLflow.")