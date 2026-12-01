"""Paso 2: selección del modelo y del umbral, usando SOLO los datos de entrenamiento.

- Busca hiperparámetros de los 8 experimentos (4 modelos x estrategias A y B) con
  validación cruzada agrupada por estudiante y precisión promedio (AP) como criterio.
- Evalúa las dos líneas base (DummyClassifier) con la misma validación.
- Elige el ganador (mayor AP de CV) y su umbral t* con probabilidades fuera de pliegue.
- Guarda todo en resultados/: el conjunto de prueba (2014J) NO se usa aquí; lo usa una sola vez 03.

Uso (desde la raíz del repositorio):  python 02_entrenar_modelos.py
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_val_score

from comun import (
    EXPERIMENTOS,
    OUT_TABLES,
    RANDOM_STATE,
    RELACIONES_SENSIBILIDAD,
    cargar_datos,
    construir,
    guardar_seleccion,
    optimizar_umbral,
    validacion_cruzada,
)


def main():
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    _, _, X_train, y_train, groups_train, _, _ = cargar_datos()
    cv = validacion_cruzada()

    filas = []

    # 1. Líneas base con la misma validación cruzada
    print("=== LÍNEAS BASE (CV de 5 pliegues agrupada por estudiante) ===")
    for nombre, estrategia in [("Dummy (clase mayoritaria)", "most_frequent"), ("Dummy (estratificado)", "stratified")]:
        dummy = DummyClassifier(strategy=estrategia, random_state=RANDOM_STATE)
        scores = cross_val_score(dummy, X_train, y_train, groups=groups_train, cv=cv, scoring="average_precision")
        filas.append({"Modelo": nombre, "AP_CV_Media": scores.mean(), "AP_CV_Std": scores.std(), "Mejores_parametros": "{}"})
        print(f"{nombre:28s} | AP CV: {scores.mean():.4f} ± {scores.std():.4f}")

    # 2. Búsqueda de hiperparámetros (tabla de modelos de la propuesta)
    print("\n=== BÚSQUEDA DE HIPERPARÁMETROS (criterio: precisión promedio, AP) ===")
    mejores_params, ap_cv = {}, {}
    for nombre, (_, _, _, rejilla) in EXPERIMENTOS.items():
        gs = GridSearchCV(construir(nombre), param_grid=rejilla, scoring="average_precision", cv=cv, n_jobs=-1, refit=False)
        gs.fit(X_train, y_train, groups=groups_train)
        i = gs.best_index_
        media, std = gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]
        mejores_params[nombre] = gs.best_params_
        ap_cv[nombre] = {"media": float(media), "std": float(std)}
        filas.append({"Modelo": nombre, "AP_CV_Media": media, "AP_CV_Std": std, "Mejores_parametros": str(gs.best_params_)})
        print(f"{nombre:28s} | AP CV: {media:.4f} ± {std:.4f} | {gs.best_params_}")

    tabla = pd.DataFrame(filas).sort_values("AP_CV_Media", ascending=False)
    tabla[["AP_CV_Media", "AP_CV_Std"]] = tabla[["AP_CV_Media", "AP_CV_Std"]].round(4)
    tabla.to_csv(OUT_TABLES / "tabla_comparativa_cv.csv", index=False)
    print(f"\nGuardada {OUT_TABLES / 'tabla_comparativa_cv.csv'}")

    # 3. Ganador: mayor AP de CV
    ganador = max(ap_cv, key=lambda n: ap_cv[n]["media"])
    print(f"\n>>> MODELO SELECCIONADO: {ganador} (AP CV: {ap_cv[ganador]['media']:.4f} ± {ap_cv[ganador]['std']:.4f})")
    cercanos = [n for n in ap_cv if n != ganador and ap_cv[ganador]["media"] - ap_cv[n]["media"] <= ap_cv[ganador]["std"]]
    if cercanos:
        print("    A menos de una desviación estándar del ganador:", ", ".join(cercanos))

    # 4. Umbral t* con probabilidades fuera de pliegue del ganador (relación 3:1 y sensibilidad)
    oof = cross_val_predict(
        clone(construir(ganador, mejores_params[ganador])), X_train, y_train,
        groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1,
    )[:, 1]
    umbrales, costos_oof = {}, {}
    for r in RELACIONES_SENSIBILIDAD:
        t, c = optimizar_umbral(y_train, oof, costo_fn=float(r), costo_fp=1.0)
        umbrales[f"{r}:1"], costos_oof[f"{r}:1"] = t, c
        print(f"Umbral fuera de pliegue, relación {r}:1 -> t* = {t:.3f} (costo en entrenamiento: {c:.0f})")

    guardar_seleccion({
        "ganador": ganador,
        "parametros": mejores_params,
        "ap_cv": ap_cv,
        "umbrales": umbrales,
        "costos_oof": costos_oof,
        "oof_ganador": {
            "ap": float(average_precision_score(y_train, oof)),
            "roc_auc": float(roc_auc_score(y_train, oof)),
            "prevalencia": float(y_train.mean()),
        },
    })
    print("Guardada resultados/seleccion_modelo.json (la lee 03_generar_resultados.py)")


if __name__ == "__main__":
    main()
