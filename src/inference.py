"""Detecção de fraude a partir de um arquivo CSV."""
from functools import lru_cache
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "base" / "autoencoder_model.keras"
SCALER_PATH = BASE_DIR / "base" / "scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "base" / "threshold.pkl"


@lru_cache(maxsize=1)
def load_artifacts():
    """Carrega os arquivos do modelo somente uma vez."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from tensorflow.keras.models import load_model

    return load_model(MODEL_PATH), joblib.load(SCALER_PATH), float(joblib.load(THRESHOLD_PATH))


def detect_anomalies(csv_path: str) -> dict:
    """Recebe um caminho CSV e retorna as anomalias encontradas em um dicionário."""
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    dataframe = pd.read_csv(path)
    features = dataframe.drop(columns=["Class", "Time"], errors="ignore")
    if features.empty or features.isnull().any().any():
        raise ValueError("O CSV não possui dados válidos para a detecção.")

    model, scaler, threshold = load_artifacts()
    scaled = scaler.transform(features.to_numpy())
    reconstructed = model.predict(scaled, verbose=0)
    scores = np.mean(np.square(scaled - reconstructed), axis=1)
    predictions = (scores > threshold).astype(int)

    results = [
        {"linha": int(index), "anomalia": int(prediction), "score": float(score)}
        for index, prediction, score in zip(dataframe.index, predictions, scores)
    ]
    return {
        "arquivo": str(path),
        "total_registros": len(results),
        "total_anomalias": int(predictions.sum()),
        "threshold": threshold,
        "resultados": results,
    }


def print_report(result: dict) -> None:
    """Mostra um relatório curto para não sobrecarregar o terminal."""
    print("\n--- Resultado da detecção ---")
    print(f"Arquivo: {result['arquivo']}")
    print(f"Registros analisados: {result['total_registros']}")
    print(f"Possíveis fraudes: {result['total_anomalias']}")
    print(f"Limiar do modelo: {result['threshold']:.6f}")


def main() -> None:
    csv_path = input("Informe o caminho do arquivo CSV: ").strip().strip('"')
    try:
        print_report(detect_anomalies(csv_path))
    except (FileNotFoundError, ValueError) as error:
        print(f"Erro: {error}")


if __name__ == "__main__":
    main()
