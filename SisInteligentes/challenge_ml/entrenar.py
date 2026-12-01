from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "sensores_planta.csv"
MODEL_PATH = BASE_DIR / "modelo_mantenimiento.pkl"

FEATURE_COLS = [
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
]
TARGET_COL = "estado"


def main() -> None:
    df = pd.read_csv(CSV_PATH).dropna()
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(n_estimators=200, random_state=42)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    precision = accuracy_score(y_test, y_pred)
    print(f"Precisión del modelo (Accuracy): {precision * 100:.2f}%")

    joblib.dump(modelo, MODEL_PATH)
    print(f"Modelo exportado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()