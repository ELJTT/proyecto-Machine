from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

PROCESSED_DIR = Path("data/processed")
OUT_TABLES = Path("resultados")
OUT_FIGS = Path("figuras")
OUT_MODELS = Path("models")

for folder in (OUT_TABLES, OUT_FIGS, OUT_MODELS):
    folder.mkdir(parents=True, exist_ok=True)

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


def optimizar_umbral(y_true, y_prob, costo_fn=3.0, costo_fp=1.0):
    umbrales = np.linspace(0.05, 0.95, 181)
    mejor_t = 0.5
    menor_costo = np.inf
    for t in umbrales:
        y_pred = (y_prob >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_true, y_pred).ravel()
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

    # 1. Tabla resumen de CV (Media ± Desv. Est.) con los mejores hiperparámetros
    modelos_eval = [
        ("Dummy (clase mayoritaria)", DummyClassifier(strategy="most_frequent")),
        ("Dummy (estratificado)", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        (
            "RegLog L2 [A: balanced]",
            build_pipeline_A(LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE), True),
        ),
        (
            "RegLog L2 [B: SMOTE-NC]",
            build_pipeline_B_smotenc(LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE), True),
        ),
        (
            "Random Forest [A: balanced]",
            build_pipeline_A(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), False),
        ),
        (
            "Random Forest [B: SMOTE-NC]",
            build_pipeline_B_smotenc(RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1), False),
        ),
        (
            "KNN [A: solo umbral]",
            build_pipeline_A(KNeighborsClassifier(n_neighbors=15, metric="euclidean"), True),
        ),
        (
            "KNN [B: SMOTE-NC]",
            build_pipeline_B_smotenc(KNeighborsClassifier(n_neighbors=15, metric="manhattan"), True),
        ),
        (
            "GaussianNB [A: priors 0.5]",
            build_pipeline_A(GaussianNB(priors=[0.5, 0.5], var_smoothing=1e-5), False),
        ),
        (
            "GaussianNB [B: SMOTE-NC]",
            build_pipeline_B_smotenc(GaussianNB(var_smoothing=1e-5), False),
        ),
    ]

    filas_cv = []
    for nombre, pipe in modelos_eval:
        scores = cross_val_score(pipe, X_train, y_train, groups=groups_train, cv=cv, scoring="average_precision", n_jobs=-1)
        filas_cv.append(
            {
                "Modelo": nombre,
                "PR_AUC_Media": round(scores.mean(), 4),
                "PR_AUC_Std": round(scores.std(), 4),
            }
        )
    df_cv = pd.DataFrame(filas_cv).sort_values("PR_AUC_Media", ascending=False)
    df_cv.to_csv(OUT_TABLES / "tabla_comparativa_cv.csv", index=False)
    print("Guardada resultados/tabla_comparativa_cv.csv")

    # 2. Entrenar modelo ganador, guardar artefacto y obtener probabilidades
    ganador = build_pipeline_A(
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        scale_num=True,
    )
    oof_probs = cross_val_predict(clone(ganador), X_train, y_train, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    t_star, _ = optimizar_umbral(y_train, oof_probs, costo_fn=3.0, costo_fp=1.0)

    ganador.fit(X_train, y_train)
    joblib.dump({"modelo": ganador, "umbral_optimo": t_star}, OUT_MODELS / "reglog_l2_dia35.joblib")
    print("Guardado models/reglog_l2_dia35.joblib")

    test_probs = ganador.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= t_star).astype(int)

    # 3. Tabla de sensibilidad de costos en prueba (2014J)
    filas_costos = []
    for ratio in [2, 3, 4]:
        t_r, _ = optimizar_umbral(y_train, oof_probs, costo_fn=float(ratio), costo_fp=1.0)
        preds_r = (test_probs >= t_r).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds_r).ravel()
        costo_mod = ratio * fn + fp
        costo_todos = len(y_test) - int(y_test.sum())
        costo_nadie = ratio * int(y_test.sum())
        filas_costos.append(
            {
                "Relacion_Costo": f"{ratio}:1",
                "Umbral_t": round(t_r, 3),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Precision": round(precision_score(y_test, preds_r), 4),
                "Recall": round(recall_score(y_test, preds_r), 4),
                "F1": round(f1_score(y_test, preds_r), 4),
                "Costo_Modelo": costo_mod,
                "Costo_Intervenir_Todos": costo_todos,
                "Costo_Nadie": costo_nadie,
                "Ahorro_vs_Todos": costo_todos - costo_mod,
            }
        )
    pd.DataFrame(filas_costos).to_csv(OUT_TABLES / "tabla_sensibilidad_costos.csv", index=False)
    print("Guardada resultados/tabla_sensibilidad_costos.csv")

    # 4. Figura 1: Curvas Precision-Recall comparativas en Prueba (2014J)
    comparar_test = {
        "RegLog L2 (Ganador)": ganador,
        "Random Forest": build_pipeline_A(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), False).fit(X_train, y_train),
        "KNN (k=15)": build_pipeline_A(KNeighborsClassifier(n_neighbors=15, metric="euclidean"), True).fit(X_train, y_train),
        "Naive Bayes Gaussiano": build_pipeline_A(GaussianNB(priors=[0.5, 0.5], var_smoothing=1e-5), False).fit(X_train, y_train),
    }

    plt.figure(figsize=(8, 5.5))
    for nombre, mod in comparar_test.items():
        probs = mod.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        lw = 2.5 if "Ganador" in nombre else 1.5
        plt.plot(rec, prec, lw=lw, label=f"{nombre} (PR-AUC = {ap:.4f})")

    # Punto operativo t* = 0.300
    plt.scatter(
        [recall_score(y_test, test_preds)],
        [precision_score(y_test, test_preds)],
        color="black",
        zorder=5,
        s=70,
        label=f"Punto operativo t*={t_star:.2f} (Rec={recall_score(y_test, test_preds):.2f}, Prec={precision_score(y_test, test_preds):.2f})",
    )
    plt.axhline(y_test.mean(), color="gray", linestyle="--", label=f"Línea base sin información ({y_test.mean():.3f})")
    plt.xlabel("Recall (Sensibilidad)")
    plt.ylabel("Precisión")
    plt.title("Curvas Precision-Recall en Cohorte de Prueba (2014J - Día 35)")
    plt.legend(loc="lower left", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "01_curva_precision_recall.png", dpi=300)
    plt.close()

    # 5. Figura 2: Costo Operativo vs. Umbral t en Prueba (3:1)
    umbrales_grid = np.linspace(0.05, 0.95, 181)
    costos_test_3_1 = []
    for t in umbrales_grid:
        preds = (test_probs >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_test, preds).ravel()
        costos_test_3_1.append(3 * fn + fp)

    plt.figure(figsize=(8, 5))
    plt.plot(umbrales_grid, costos_test_3_1, color="#1f77b4", lw=2.2, label="Costo modelo RegLog L2 (3·FN + FP)")
    plt.axvline(t_star, color="crimson", linestyle="--", lw=1.8, label=f"Umbral seleccionado OOF (t* = {t_star:.2f} -> Costo = 3,981)")
    plt.axhline(4888, color="darkorange", linestyle=":", lw=1.8, label="Política trivial: Intervenir a todos (4,888)")
    plt.axhline(8685, color="gray", linestyle="-.", lw=1.5, label="Política trivial: No intervenir a nadie (8,685)")
    plt.xlabel("Umbral de decisión (t)")
    plt.ylabel("Costo operativo total en 2014J")
    plt.title("Costo Operativo Asimétrico (3:1) según Umbral de Decisión")
    plt.legend(loc="upper left", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "02_costo_operativo_umbral.png", dpi=300)
    plt.close()

    # 6. Figura 3: Coeficientes del modelo ganador (Top 15 predictores)
    prep = ganador.named_steps["prep"]
    clf = ganador.named_steps["clf"]
    feature_names = prep.get_feature_names_out()
    feature_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]
    coefs = clf.coef_[0]

    df_coef = pd.DataFrame({"Variable": feature_names, "Coeficiente": coefs})
    df_coef["Abs"] = df_coef["Coeficiente"].abs()
    df_coef = df_coef.sort_values("Abs", ascending=False)
    df_coef[["Variable", "Coeficiente"]].to_csv(OUT_TABLES / "tabla_coeficientes_reglog.csv", index=False)

    top15 = df_coef.head(15).sort_values("Coeficiente")
    colores = ["#2b8cbe" if c < 0 else "#e34a33" for c in top15["Coeficiente"]]

    plt.figure(figsize=(8.5, 5.5))
    plt.barh(top15["Variable"], top15["Coeficiente"], color=colores)
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel("Coeficiente (Log-Odds de riesgo; rojo = aumenta riesgo, azul = protege)")
    plt.title("Top 15 Predictores al Día 35 - Regresión Logística L2 (C=0.1)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "03_coeficientes_reglog.png", dpi=300)
    plt.close()

    # 7. Figura 4 y Tabla de Auditoría de Equidad
    audit_df = test_df[SENSITIVE_COLS].copy()
    audit_df["y_true"] = y_test
    audit_df["y_pred"] = test_preds
    recall_global = recall_score(y_test, test_preds)

    filas_eq = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    axes = axes.ravel()

    for idx, col in enumerate(SENSITIVE_COLS):
        sub = audit_df.fillna("Faltante").groupby(col, observed=False)
        nombres_grp, recalls_grp = [], []
        for grp_name, grp_data in sub:
            rec_g = recall_score(grp_data["y_true"], grp_data["y_pred"], zero_division=0)
            nombres_grp.append(str(grp_name))
            recalls_grp.append(rec_g)
            filas_eq.append(
                {
                    "Atributo": col,
                    "Subgrupo": str(grp_name),
                    "Total_Matriculas": len(grp_data),
                    "En_Riesgo_Y1": int(grp_data["y_true"].sum()),
                    "Recall": round(rec_g, 4),
                }
            )

        ax = axes[idx]
        ax.barh(nombres_grp, recalls_grp, color="#4c72b0")
        ax.axvline(recall_global, color="crimson", linestyle="--", lw=1.5, label=f"Recall global ({recall_global:.3f})")
        ax.set_xlim(0, 1.0)
        ax.set_title(f"Recall por subgrupo: {col}")
        ax.grid(axis="x", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_FIGS / "04_auditoria_equidad_recall.png", dpi=300)
    plt.close()
    pd.DataFrame(filas_eq).to_csv(OUT_TABLES / "tabla_auditoria_equidad.csv", index=False)
    print("Todas las figuras y tablas han sido generadas exitosamente.")


if __name__ == "__main__":
    main()