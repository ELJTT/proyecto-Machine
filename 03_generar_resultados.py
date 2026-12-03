"""Paso 3: evaluación única en la prueba (2014J), tablas y figuras.

Lee la selección de 02 (resultados/seleccion_modelo.json): modelo ganador, hiperparámetros
y umbrales elegidos SOLO con entrenamiento. Reajusta el ganador con todo el entrenamiento,
lo evalúa una vez en la prueba y genera:
  resultados/tabla_resultados_prueba.csv   métricas en prueba con intervalos bootstrap
  resultados/tabla_sensibilidad_costos.csv  relaciones de costo 2:1, 3:1 y 4:1
  resultados/tabla_auditoria_equidad.csv    recall, precisión y tasa de falsas alarmas por subgrupo
  resultados/tabla_coeficientes_reglog.csv  coeficientes (si el ganador es una regresión logística)
  figuras/01-04 y models/ganador_dia35.joblib

Uso (desde la raíz del repositorio):  python 03_generar_resultados.py
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from comun import (
    AUDIT_COLS,
    CAT_COLS,
    EXPERIMENTOS,
    NUM_COLS,
    OUT_FIGS,
    OUT_MODELS,
    OUT_TABLES,
    RANDOM_STATE,
    RELACIONES_SENSIBILIDAD,
    UMBRALES,
    cargar_datos,
    construir,
    costo,
    leer_seleccion,
    optimizar_umbral,
)

N_BOOTSTRAP = 1000


def familia(nombre):
    return nombre.split(" [")[0]


def wilson(aciertos, n, z=1.96):
    """Intervalo de Wilson al 95 % para una proporción (aquí, el recall de un subgrupo)."""
    if n == 0:
        return np.nan, np.nan
    p = aciertos / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centro - radio, centro + radio


def indices_por_estudiante(ids):
    """Filas de cada estudiante, para remuestrear estudiantes (un estudiante puede tener varias matrículas)."""
    s = pd.Series(np.arange(len(ids))).groupby(np.asarray(ids)).apply(np.array)
    return list(s.values)


def bootstrap(y, prob, pred, grupos, n=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    ap, rec, cos = [], [], []
    for _ in range(n):
        elegidos = rng.integers(0, len(grupos), len(grupos))
        i = np.concatenate([grupos[k] for k in elegidos])
        ap.append(average_precision_score(y[i], prob[i]))
        rec.append(recall_score(y[i], pred[i]))
        cos.append(costo(y[i], pred[i]))
    ic = lambda v: np.percentile(v, [2.5, 97.5])
    return {"AP": ic(ap), "Recall": ic(rec), "Costo": ic(cos)}


def nombres_variables(modelo, nombre):
    """Nombres de las columnas que recibe el clasificador, para las estrategias A y B."""
    if EXPERIMENTOS[nombre][0] == "A":
        return [f.replace("num__", "").replace("cat__", "") for f in modelo.named_steps["prep"].get_feature_names_out()]
    ordinal = modelo.named_steps["pre_smote"].named_transformers_["cat"]
    onehot = modelo.named_steps["post_smote"].named_transformers_["cat"]
    nombres = list(NUM_COLS)
    for j, col in enumerate(CAT_COLS):
        for codigo in onehot.categories_[j]:
            nombres.append(f"{col}_{ordinal.categories_[j][int(codigo)] if codigo >= 0 else 'desconocida'}")
    return nombres


def main():
    for carpeta in (OUT_TABLES, OUT_FIGS, OUT_MODELS):
        carpeta.mkdir(parents=True, exist_ok=True)

    sel = leer_seleccion()
    ganador, params = sel["ganador"], sel["parametros"]
    t_star = sel["umbrales"]["3:1"]
    train_df, test_df, X_train, y_train, _, X_test, y_test = cargar_datos()
    print(f"Ganador (elegido en 02 con entrenamiento): {ganador} {params[ganador]} | t* = {t_star:.3f}")

    # 1. Reajustar el ganador con todo el entrenamiento y guardarlo
    modelo = construir(ganador, params[ganador]).fit(X_train, y_train)
    joblib.dump({"nombre": ganador, "parametros": params[ganador], "modelo": modelo, "umbral_optimo": t_star},
                OUT_MODELS / "ganador_dia35.joblib")
    print(f"Guardado {OUT_MODELS / 'ganador_dia35.joblib'}")

    # 2. Evaluación única en la prueba
    prob = modelo.predict_proba(X_test)[:, 1]
    pred = (prob >= t_star).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    costo_todos, costo_nadie = int((y_test == 0).sum()), int(3 * y_test.sum())
    ic = bootstrap(y_test, prob, pred, indices_por_estudiante(test_df["id_student"].values))
    t_diag, c_diag = optimizar_umbral(y_test, prob)  # solo diagnóstico: NUNCA para elegir
    oof = sel["oof_ganador"]
    filas = [
        ("AP (precisión promedio) en prueba", average_precision_score(y_test, prob), *ic["AP"], "criterio de éxito: mayor que la prevalencia"),
        ("AP de un modelo sin información = prevalencia en prueba", y_test.mean(), np.nan, np.nan, ""),
        ("AP fuera de pliegue en entrenamiento", oof["ap"], np.nan, np.nan, f"prevalencia en entrenamiento: {oof['prevalencia']:.3f}"),
        ("ROC-AUC en prueba", roc_auc_score(y_test, prob), np.nan, np.nan, "no depende de la prevalencia"),
        ("ROC-AUC fuera de pliegue en entrenamiento", oof["roc_auc"], np.nan, np.nan, ""),
        ("Umbral t* (relación 3:1, elegido en entrenamiento)", t_star, np.nan, np.nan, ""),
        ("TP", tp, np.nan, np.nan, ""), ("FP", fp, np.nan, np.nan, ""),
        ("TN", tn, np.nan, np.nan, ""), ("FN", fn, np.nan, np.nan, ""),
        ("Precisión", precision_score(y_test, pred), np.nan, np.nan, ""),
        ("Recall", recall_score(y_test, pred), *ic["Recall"], ""),
        ("F1", f1_score(y_test, pred), np.nan, np.nan, ""),
        ("Costo 3·FN + FP del modelo", costo(y_test, pred), *ic["Costo"], "criterio de éxito: menor que ambas políticas triviales"),
        ("Costo de intervenir a todos (FP = negativos)", costo_todos, np.nan, np.nan, ""),
        ("Costo de no intervenir a nadie (3 · positivos)", costo_nadie, np.nan, np.nan, ""),
        ("Diagnóstico: umbral de menor costo mirando la prueba", t_diag, np.nan, np.nan, "solo para discutir el cambio de prevalencia; no se usa para elegir"),
        ("Diagnóstico: costo con ese umbral", c_diag, np.nan, np.nan, ""),
    ]
    res = pd.DataFrame(filas, columns=["Metrica", "Valor", "IC95_inf", "IC95_sup", "Nota"])
    res[["Valor", "IC95_inf", "IC95_sup"]] = res[["Valor", "IC95_inf", "IC95_sup"]].round(4)
    res.to_csv(OUT_TABLES / "tabla_resultados_prueba.csv", index=False)
    print(res.to_string(index=False))

    # 3. Sensibilidad de costos (umbrales elegidos en entrenamiento por 02)
    filas_costos = []
    for r in RELACIONES_SENSIBILIDAD:
        t_r = sel["umbrales"][f"{r}:1"]
        pred_r = (prob >= t_r).astype(int)
        tn_r, fp_r, fn_r, tp_r = confusion_matrix(y_test, pred_r).ravel()
        c_mod = r * fn_r + fp_r
        filas_costos.append({
            "Relacion_Costo": f"{r}:1", "Umbral_t": round(t_r, 3), "TP": tp_r, "FP": fp_r, "TN": tn_r, "FN": fn_r,
            "Precision": round(precision_score(y_test, pred_r), 4), "Recall": round(recall_score(y_test, pred_r), 4),
            "F1": round(f1_score(y_test, pred_r), 4), "Costo_Modelo": c_mod, "Costo_Intervenir_Todos": costo_todos,
            "Costo_Nadie": r * int(y_test.sum()), "Ahorro_vs_Todos": costo_todos - c_mod,
        })
    pd.DataFrame(filas_costos).to_csv(OUT_TABLES / "tabla_sensibilidad_costos.csv", index=False)
    print(f"Guardada {OUT_TABLES / 'tabla_sensibilidad_costos.csv'}")

    # 4. Figura 1: curvas precisión-recall en prueba (ganador y el mejor de cada familia, estrategia A)
    comparar = {ganador: modelo}
    for nombre in EXPERIMENTOS:
        if EXPERIMENTOS[nombre][0] == "A" and familia(nombre) != familia(ganador):
            comparar[nombre] = construir(nombre, params[nombre]).fit(X_train, y_train)
    plt.figure(figsize=(8, 5.5))
    for nombre, mod in comparar.items():
        p = prob if nombre == ganador else mod.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, p)
        etiqueta = f"{nombre}{' (ganador)' if nombre == ganador else ''}: AP = {average_precision_score(y_test, p):.4f}"
        plt.plot(rec, prec, lw=2.5 if nombre == ganador else 1.5, label=etiqueta)
    plt.scatter([recall_score(y_test, pred)], [precision_score(y_test, pred)], color="black", zorder=5, s=70,
                label=f"Punto de operación t* = {t_star:.2f} (recall {recall_score(y_test, pred):.2f}, precisión {precision_score(y_test, pred):.2f})")
    plt.axhline(y_test.mean(), color="gray", linestyle="--", label=f"Modelo sin información (AP = prevalencia = {y_test.mean():.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precisión")
    plt.title("Curvas precisión-recall en la prueba (2014J, día 35)")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "01_curva_precision_recall.png", dpi=300)
    plt.close()

    # 5. Figura 2: costo en prueba según el umbral (t* se eligió en entrenamiento)
    costos_t = [costo(y_test, (prob >= t).astype(int)) for t in UMBRALES]
    plt.figure(figsize=(8, 5))
    plt.plot(UMBRALES, costos_t, color="#1f77b4", lw=2.2, label="Costo del modelo en prueba (3·FN + FP)")
    plt.axvline(t_star, color="crimson", linestyle="--", lw=1.8,
                label=f"t* elegido fuera de pliegue = {t_star:.2f} (costo {costo(y_test, pred):,.0f})")
    plt.axhline(costo_todos, color="darkorange", linestyle=":", lw=1.8, label=f"Intervenir a todos ({costo_todos:,})")
    plt.axhline(costo_nadie, color="gray", linestyle="-.", lw=1.5, label=f"No intervenir a nadie ({costo_nadie:,})")
    plt.xlabel("Umbral de decisión t")
    plt.ylabel("Costo total en 2014J")
    plt.title("Costo asimétrico (3:1) según el umbral")
    plt.legend(loc="upper left", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "02_costo_operativo_umbral.png", dpi=300)
    plt.close()

    # 6. Figura 3: coeficientes, si el ganador es una regresión logística
    clf = modelo.named_steps["clf"]
    if hasattr(clf, "coef_"):
        df_coef = pd.DataFrame({"Variable": nombres_variables(modelo, ganador), "Coeficiente": clf.coef_[0]})
        df_coef = df_coef.reindex(df_coef["Coeficiente"].abs().sort_values(ascending=False).index)
        df_coef.to_csv(OUT_TABLES / "tabla_coeficientes_reglog.csv", index=False)
        top = df_coef.head(15).sort_values("Coeficiente")
        plt.figure(figsize=(8.5, 5.5))
        plt.barh(top["Variable"], top["Coeficiente"], color=["#2b8cbe" if c < 0 else "#e34a33" for c in top["Coeficiente"]])
        plt.axvline(0, color="black", lw=0.8)
        plt.xlabel("Coeficiente (log-odds; rojo: más riesgo, azul: menos riesgo)")
        plt.title(f"15 coeficientes más grandes · {ganador} (C = {clf.C})")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_FIGS / "03_coeficientes_reglog.png", dpi=300)
        plt.close()
    else:
        print("El ganador no es lineal: no se generan la tabla ni la figura de coeficientes.")

    # 7. Figura 4 y tabla de equidad: recall (con IC de Wilson), precisión y tasa de falsas alarmas por subgrupo
    audit = test_df[AUDIT_COLS].fillna("Faltante").assign(y_true=y_test, y_pred=pred)
    recall_global = recall_score(y_test, pred)
    filas_eq = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.ravel(), AUDIT_COLS):
        nombres, recs, errs = [], [], []
        for grupo, d in audit.groupby(col, observed=False):
            tn_g, fp_g, fn_g, tp_g = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1]).ravel()
            rec_g = tp_g / (tp_g + fn_g) if tp_g + fn_g else np.nan
            inf, sup = wilson(tp_g, tp_g + fn_g)
            filas_eq.append({
                "Atributo": col, "Subgrupo": str(grupo), "Total_Matriculas": len(d), "En_Riesgo_Y1": int(tp_g + fn_g),
                "Recall": round(rec_g, 4), "Recall_IC95_inf": round(inf, 4), "Recall_IC95_sup": round(sup, 4),
                "Precision": round(tp_g / (tp_g + fp_g), 4) if tp_g + fp_g else np.nan,
                "Tasa_Falsas_Alarmas": round(fp_g / (fp_g + tn_g), 4) if fp_g + tn_g else np.nan,
            })
            nombres.append(str(grupo)); recs.append(rec_g); errs.append([rec_g - inf, sup - rec_g])
        ax.barh(nombres, recs, xerr=np.array(errs).T, color="#4c72b0", ecolor="black", capsize=2)
        ax.axvline(recall_global, color="crimson", linestyle="--", lw=1.5, label=f"Recall global ({recall_global:.3f})")
        ax.set_xlim(0, 1.0)
        ax.set_title(f"Recall por subgrupo: {col}" + (" (predictor)" if col in CAT_COLS else ""))
        ax.grid(axis="x", alpha=0.3)
    axes.ravel()[0].legend(fontsize=8.5)
    axes.ravel()[-1].axis("off")
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "04_auditoria_equidad_recall.png", dpi=300)
    plt.close()
    pd.DataFrame(filas_eq).to_csv(OUT_TABLES / "tabla_auditoria_equidad.csv", index=False)
    print("Todas las tablas y figuras se generaron en resultados/ y figuras/.")


if __name__ == "__main__":
    main()
