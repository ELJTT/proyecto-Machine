"""Definiciones compartidas por 02_entrenar_modelos.py y 03_generar_resultados.py.

Todo lo que deben compartir los dos scripts (columnas, pipelines, costos, umbral, rutas)
vive aquí, para que no puedan quedar desincronizados.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ---------------------------------------------------------------- rutas
PROCESSED_DIR = Path("data/processed")
OUT_TABLES = Path("resultados")
OUT_FIGS = Path("figuras")
OUT_MODELS = Path("models")
ARCHIVO_SELECCION = OUT_TABLES / "seleccion_modelo.json"  # lo escribe 02 y lo lee 03

RANDOM_STATE = 42
N_PLIEGUES = 5

# ---------------------------------------------------------------- variables (tabla de variables de la propuesta)
NUM_COLS = [
    "clics_previos",
    "clics_curso",
    "clics_forumng",
    "clics_oucontent",
    "clics_homepage",
    "clics_subpage",
    "clics_resource",
    "dias_activos",
    "V",
    "S",
    "B",
    "nota",
    "retraso",
    "studied_credits",
    "num_of_prev_attempts",
]
CAT_COLS = ["age_band", "highest_education", "code_module"]
# Solo para la auditoría de equidad (no entran al modelo). age_band sí es predictor,
# pero también se audita porque es un atributo protegido.
SENSITIVE_COLS = ["gender", "disability", "imd_band", "region"]
AUDIT_COLS = SENSITIVE_COLS + ["age_band"]

# ---------------------------------------------------------------- costos (ecuación del umbral)
COSTO_FN = 3.0
COSTO_FP = 1.0
RELACIONES_SENSIBILIDAD = [2, 3, 4]
UMBRALES = np.linspace(0.05, 0.95, 181)


def cargar_datos():
    """Devuelve X, y y grupos (id_student) de entrenamiento, y X, y de prueba, más los DataFrames."""
    train_df = pd.read_csv(PROCESSED_DIR / "train_dia35.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_dia35.csv")
    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train = train_df["y"].values
    groups_train = train_df["id_student"].values
    X_test = test_df[NUM_COLS + CAT_COLS]
    y_test = test_df["y"].values
    return train_df, test_df, X_train, y_train, groups_train, X_test, y_test


def validacion_cruzada():
    """5 pliegues estratificados y agrupados por estudiante (sin barajar: determinista)."""
    return StratifiedGroupKFold(n_splits=N_PLIEGUES)


# ---------------------------------------------------------------- pipelines (tabla de modelos de la propuesta)
def build_pipeline_A(estimator, scale_num: bool):
    """Estrategia A: pesos de clase, priors o solo umbral. Escalar (si aplica) y one-hot dentro del pipeline."""
    num_transformer = StandardScaler() if scale_num else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    return SklearnPipeline([("prep", preprocessor), ("clf", estimator)])


def build_pipeline_B_smotenc(estimator, scale_num: bool):
    """Estrategia B: SMOTE-NC dentro del pliegue. Las categóricas entran como enteros
    al sobremuestreo y se pasan a one-hot después."""
    num_indices = list(range(len(NUM_COLS)))
    cat_indices = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))
    num_transformer = StandardScaler() if scale_num else "passthrough"
    pre_smote = ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ]
    )
    post_smote = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_indices),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_indices),
        ]
    )
    return ImbPipeline(
        [
            ("pre_smote", pre_smote),
            ("smote", SMOTENC(categorical_features=cat_indices, random_state=RANDOM_STATE)),
            ("post_smote", post_smote),
            ("clf", estimator),
        ]
    )


# Cada experimento: nombre -> (estrategia, función que crea el estimador, escalar, rejilla).
# La regresión logística usa L2 por defecto (no se pasa penalty, que está obsoleto desde scikit-learn 1.8).
EXPERIMENTOS = {
    "RegLog L2 [A: balanced]": (
        "A", lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        True, {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
    ),
    "GaussianNB [A: priors 0.5]": (
        "A", lambda: GaussianNB(priors=[0.5, 0.5]),
        False, {"clf__var_smoothing": [1e-9, 1e-7, 1e-5]},
    ),
    "KNN [A: solo umbral]": (
        "A", lambda: KNeighborsClassifier(),
        True, {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__metric": ["euclidean", "manhattan"]},
    ),
    "Random Forest [A: balanced]": (
        "A", lambda: RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
        False, {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [5, 10, None]},
    ),
    "RegLog L2 [B: SMOTE-NC]": (
        "B", lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        True, {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
    ),
    "GaussianNB [B: SMOTE-NC]": (
        "B", lambda: GaussianNB(),
        False, {"clf__var_smoothing": [1e-9, 1e-7, 1e-5]},
    ),
    "KNN [B: SMOTE-NC]": (
        "B", lambda: KNeighborsClassifier(),
        True, {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__metric": ["euclidean", "manhattan"]},
    ),
    "Random Forest [B: SMOTE-NC]": (
        "B", lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        False, {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [5, 10, None]},
    ),
}


def construir(nombre, params=None):
    """Pipeline sin ajustar del experimento `nombre`, con los hiperparámetros `params` (claves 'clf__...')."""
    estrategia, crear, escalar, _ = EXPERIMENTOS[nombre]
    constructor = build_pipeline_A if estrategia == "A" else build_pipeline_B_smotenc
    pipe = constructor(crear(), scale_num=escalar)
    if params:
        pipe.set_params(**params)
    return pipe


# ---------------------------------------------------------------- umbral y costo
def costo(y_true, y_pred, costo_fn=COSTO_FN, costo_fp=COSTO_FP):
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return costo_fn * fn + costo_fp * fp


def optimizar_umbral(y_true, y_prob, costo_fn=COSTO_FN, costo_fp=COSTO_FP):
    """t* = argmin_t [costo_fn * FN(t) + costo_fp * FP(t)] sobre la rejilla UMBRALES."""
    costos = [costo(y_true, (y_prob >= t).astype(int), costo_fn, costo_fp) for t in UMBRALES]
    i = int(np.argmin(costos))
    return float(UMBRALES[i]), float(costos[i])


# ---------------------------------------------------------------- archivo de selección
def guardar_seleccion(datos):
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    with open(ARCHIVO_SELECCION, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


def leer_seleccion():
    if not ARCHIVO_SELECCION.exists():
        raise FileNotFoundError(f"No existe {ARCHIVO_SELECCION}: ejecute primero 02_entrenar_modelos.py")
    with open(ARCHIVO_SELECCION, encoding="utf-8") as f:
        return json.load(f)
