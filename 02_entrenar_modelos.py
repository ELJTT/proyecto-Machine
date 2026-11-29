from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

PROCESSED_DIR = Path("data/processed")
RANDOM_STATE = 42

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
SENSITIVE_COLS = ["gender", "disability", "imd_band", "region"]


def build_pipeline_A(estimator, scale_num: bool):
    num_transformer = StandardScaler() if scale_num else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    return SklearnPipeline([("prep", preprocessor), ("clf", estimator)])


def build_pipeline_B_smotenc(estimator, scale_num: bool):
    # SMOTENC requiere variables categóricas codificadas como enteros antes del sobremuestreo,
    # y OneHotEncoder después del sobremuestreo dentro del mismo pliegue.
    num_indices = list(range(len(NUM_COLS)))
    cat_indices = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))

    num_transformer = StandardScaler() if scale_num else "passthrough"
    pre_smote = ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUM_COLS),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_COLS,
            ),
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


def optimizar_umbral(y_true, y_prob, costo_fn=3.0, costo_fp=1.0):
    umbrales = np.linspace(0.05, 0.95, 181)
    mejor_t = 0.5
    menor_costo = np.inf
    for t in umbrales:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        costo = costo_fn * fn + costo_fp * fp
        if costo < menor_costo:
            menor_costo = costo
            mejor_t = t
    return mejor_t, menor_costo


def main():
    train_df = pd.read_csv(PROCESSED_DIR / "train_dia35.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_dia35.csv")

    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train = train_df["y"].values
    groups_train = train_df["id_student"].values

    X_test = test_df[NUM_COLS + CAT_COLS]
    y_test = test_df["y"].values

    cv = StratifiedGroupKFold(n_splits=5)

    # 1. Líneas base DummyClassifier
    print("=== LÍNEAS BASE (CV 5-Fold StratifiedGroupKFold) ===")
    for strat in ["most_frequent", "stratified"]:
        dummy = DummyClassifier(strategy=strat, random_state=RANDOM_STATE)
        oof_probs = cross_val_predict(
            dummy, X_train, y_train, groups=groups_train, cv=cv, method="predict_proba"
        )[:, 1]
        print(f"Dummy ({strat:13s}) | PR-AUC OOF: {average_precision_score(y_train, oof_probs):.4f}")

    # 2. Rejilla de modelos (Estrategias A y B de Tabla 3)
    experimentos = [
        # Estrategia A (Principal)
        (
            "RegLog L2 [A: balanced]",
            build_pipeline_A(
                LogisticRegression(penalty="l2", class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
                scale_num=True,
            ),
            {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        ),
        (
            "GaussianNB [A: priors 0.5]",
            build_pipeline_A(GaussianNB(priors=[0.5, 0.5]), scale_num=False),
            {"clf__var_smoothing": [1e-9, 1e-7, 1e-5]},
        ),
        (
            "KNN [A: solo umbral]",
            build_pipeline_A(KNeighborsClassifier(), scale_num=True),
            {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__metric": ["euclidean", "manhattan"]},
        ),
        (
            "Random Forest [A: balanced]",
            build_pipeline_A(
                RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
                scale_num=False,
            ),
            {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [5, 10, None]},
        ),
        # Estrategia B (Variante SMOTE-NC)
        (
            "RegLog L2 [B: SMOTE-NC]",
            build_pipeline_B_smotenc(
                LogisticRegression(penalty="l2", max_iter=1000, random_state=RANDOM_STATE),
                scale_num=True,
            ),
            {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        ),
        (
            "GaussianNB [B: SMOTE-NC]",
            build_pipeline_B_smotenc(GaussianNB(), scale_num=False),
            {"clf__var_smoothing": [1e-9, 1e-7, 1e-5]},
        ),
        (
            "KNN [B: SMOTE-NC]",
            build_pipeline_B_smotenc(KNeighborsClassifier(), scale_num=True),
            {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__metric": ["euclidean", "manhattan"]},
        ),
        (
            "Random Forest [B: SMOTE-NC]",
            build_pipeline_B_smotenc(
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
                scale_num=False,
            ),
            {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [5, 10, None]},
        ),
    ]

    print("\n=== BÚSQUEDA DE HIPERPARÁMETROS (PR-AUC) ===")
    resultados_cv = []
    mejor_global_score = -1.0
    mejor_global_nombre = None
    mejor_global_estimador = None

    for nombre, pipe, grid in experimentos:
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        score = gs.best_score_
        resultados_cv.append((nombre, score, gs.best_params_))
        print(f"{nombre:28s} | PR-AUC CV: {score:.4f} | Params: {gs.best_params_}")

        if score > mejor_global_score:
            mejor_global_score = score
            mejor_global_nombre = nombre
            mejor_global_estimador = gs.best_estimator_

    print(f"\n>>> MEJOR MODELO SELECCIONADO: {mejor_global_nombre} (PR-AUC CV: {mejor_global_score:.4f})")

    # 3. Selección de umbral t* usando probabilidades out-of-fold en entrenamiento
    oof_probs_best = cross_val_predict(
        clone(mejor_global_estimador),
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    t_star, costo_oof = optimizar_umbral(y_train, oof_probs_best, costo_fn=3.0, costo_fp=1.0)
    print(f"Umbral óptimo OOF (relación 3:1): t* = {t_star:.3f} (Costo OOF: {costo_oof:.0f})")

    # 4. Evaluación única en el conjunto de prueba (2014J)
    test_probs = mejor_global_estimador.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= t_star).astype(int)

    pr_auc_test = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
    costo_test = 3 * fn + fp
    prec_test = precision_score(y_test, test_preds)
    rec_test = recall_score(y_test, test_preds)
    f1_test = f1_score(y_test, test_preds)

    print("\n=== RESULTADOS FINALES EN PRUEBA (2014J - CONGELADO) ===")
    print(f"PR-AUC Prueba     : {pr_auc_test:.4f} (Línea base sin info: 0.3720)")
    print(f"Costo Total (3:1) : {costo_test} (Intervenir todos: 4888 | Nadie: 8685)")
    print(f"Matriz Confusión  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Precisión         : {prec_test:.4f}")
    print(f"Recall            : {rec_test:.4f}")
    print(f"Puntaje F1        : {f1_test:.4f}")

    # 5. Análisis de sensibilidad de costos (2:1, 3:1, 4:1)
    print("\n=== ANÁLISIS DE SENSIBILIDAD DE COSTOS ===")
    for ratio_fn in [2, 3, 4]:
        t_r, _ = optimizar_umbral(y_train, oof_probs_best, costo_fn=float(ratio_fn), costo_fp=1.0)
        preds_r = (test_probs >= t_r).astype(int)
        _, fp_r, fn_r, _ = confusion_matrix(y_test, preds_r).ravel()
        costo_r = ratio_fn * fn_r + fp_r
        costo_nadie_r = ratio_fn * int(y_test.sum())
        print(
            f"Relación {ratio_fn}:1 -> t*={t_r:.3f} | Recall={recall_score(y_test, preds_r):.4f} | "
            f"Costo={costo_r} (vs Todos=4888, Nadie={costo_nadie_r})"
        )

    # 6. Auditoría de equidad: Recall desagregado por subgrupo sensible en prueba
    print("\n=== AUDITORÍA DE EQUIDAD EN PRUEBA (RECALL POR SUBGRUPO) ===")
    audit_df = test_df[SENSITIVE_COLS].copy()
    audit_df["y_true"] = y_test
    audit_df["y_pred"] = test_preds

    for col in SENSITIVE_COLS:
        print(f"\nSubgrupo: {col}")
        sub = audit_df.fillna("Faltante").groupby(col, observed=False)
        for grp_name, grp_data in sub:
            positivos = int(grp_data["y_true"].sum())
            rec_grp = recall_score(grp_data["y_true"], grp_data["y_pred"], zero_division=0)
            print(f"  - {str(grp_name):28s} (n={len(grp_data):4d}, Y=1: {positivos:4d}) -> Recall: {rec_grp:.4f}")


if __name__ == "__main__":
    main()