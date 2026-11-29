import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OULAD_URL = (
    "https://archive.ics.uci.edu/static/public/349/"
    "open+university+learning+analytics+dataset.zip"
)

REQUIRED_FILES = [
    "studentInfo.csv",
    "studentRegistration.csv",
    "assessments.csv",
    "studentAssessment.csv",
    "vle.csv",
    "studentVle.csv",
]


def descargar_oulad():
    if all((RAW_DIR / f).exists() for f in REQUIRED_FILES):
        print("Archivos CSV encontrados en data/raw/. Omitiendo descarga.")
        return

    print("Descargando OULAD desde UCI Machine Learning Repository...")
    try:
        resp = requests.get(OULAD_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            # Extraer directamente o manejar zip interno (anonymisedData.zip)
            inner_zips = [n for n in zf.namelist() if n.endswith(".zip")]
            if inner_zips:
                with zipfile.ZipFile(io.BytesIO(zf.read(inner_zips[0]))) as inner_zf:
                    for member in inner_zf.namelist():
                        filename = Path(member).name
                        if filename.endswith(".csv"):
                            (RAW_DIR / filename).write_bytes(inner_zf.read(member))
            else:
                for member in zf.namelist():
                    filename = Path(member).name
                    if filename.endswith(".csv"):
                        (RAW_DIR / filename).write_bytes(zf.read(member))
        print("Descarga y extracción completadas en data/raw/.")
    except Exception as e:
        raise RuntimeError(
            f"No se pudo descargar automáticamente ({e}).\n"
            "Descargue OULAD manualmente desde https://analyse.kmi.open.ac.uk/open-dataset "
            "o UCI ML Repository y coloque los CSV en data/raw/."
        )


def construir_dataset():
    descargar_oulad()

    # OULAD usa '?' para valores faltantes
    na_vals = ["?", ""]
    student_info = pd.read_csv(RAW_DIR / "studentInfo.csv", na_values=na_vals)
    student_reg = pd.read_csv(RAW_DIR / "studentRegistration.csv", na_values=na_vals)
    assessments = pd.read_csv(RAW_DIR / "assessments.csv", na_values=na_vals)
    student_assess = pd.read_csv(RAW_DIR / "studentAssessment.csv", na_values=na_vals)
    vle = pd.read_csv(RAW_DIR / "vle.csv", na_values=na_vals)
    student_vle = pd.read_csv(RAW_DIR / "studentVle.csv", na_values=na_vals)

    # 1. Unión base y filtros secuenciales de población (Tabla 1, corte día 35)
    df = student_info.merge(
        student_reg,
        on=["code_module", "code_presentation", "id_student"],
        how="inner",
    )
    print(f"Inicial studentInfo: {len(df)}")

    # Filtro 1: Exclusión de retiros hasta el día 35 (<= 35)
    df = df[df["date_unregistration"].isna() | (df["date_unregistration"] > 35)].copy()
    print(f"Tras excluir retiros <= día 35: {len(df)} (esperado: 27244)")

    # Filtro 2: Exclusión de matriculados después del día 35 (> 35)
    df = df[df["date_registration"].isna() | (df["date_registration"] <= 35)].copy()
    print(f"Tras excluir matriculados > día 35: {len(df)} (esperado: 27229)")

    # Filtro 3: Exclusión de 'Withdrawn' sin fecha de retiro
    df = df[~((df["final_result"] == "Withdrawn") & df["date_unregistration"].isna())].copy()
    print(f"Tras excluir Withdrawn sin fecha: {len(df)} (esperado: 27136)")

    # Filtro 4: Exclusión de matrículas sin fecha de inscripción
    df = df[df["date_registration"].notna()].copy()
    print(f"Tras excluir sin fecha de matrícula: {len(df)} (esperado: 27129)")

    # Variable objetivo Y (1: Fail/Withdrawn, 0: Pass/Distinction)
    df["y"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    print(f"Total en riesgo (Y=1): {df['y'].sum()} ({df['y'].mean():.1%})")

    # 2. Primera evaluación e*(m): peso > 0, no Examen, menor fecha límite
    valid_assess = assessments[
        (assessments["weight"] > 0) & (assessments["assessment_type"] != "Exam")
    ].copy()
    valid_assess = valid_assess.sort_values(["date", "id_assessment"])
    first_assess = (
        valid_assess.groupby(["code_module", "code_presentation"], as_index=False)
        .first()[["code_module", "code_presentation", "id_assessment", "date"]]
        .rename(columns={"id_assessment": "first_id_assessment", "date": "due_date"})
    )

    df = df.merge(first_assess, on=["code_module", "code_presentation"], how="left")
    df = df.merge(
        student_assess[["id_assessment", "id_student", "date_submitted", "is_banked", "score"]],
        left_on=["first_id_assessment", "id_student"],
        right_on=["id_assessment", "id_student"],
        how="left",
    )

    # Indicadores Ecuación 2 y control de fuga día 35
    df["V"] = (df["due_date"] <= 35).astype(int)
    df["B"] = (df["is_banked"] == 1).astype(int)
    df["S"] = (
        (df["V"] == 1)
        & (df["B"] == 0)
        & (df["date_submitted"].notna())
        & (df["date_submitted"] <= 35)
    ).astype(int)

    df["nota"] = np.where((df["S"] == 1) | (df["B"] == 1), df["score"].fillna(0.0), 0.0)
    df["retraso"] = np.where(df["S"] == 1, df["date_submitted"] - df["due_date"], 0.0)

    print(
        f"Verificación Ecuación 2 -> V=0: {(df['V']==0).sum()} (4194), "
        f"B=1: {(df['B']==1).sum()} (480), S=1: {(df['S']==1).sum()} (20188)"
    )

    # 3. Bloque de clics hasta el día 35 inclusive
    keys = ["code_module", "code_presentation", "id_student"]
    valid_keys = df[keys].drop_duplicates()

    # Filtrar studentVle solo a matrículas válidas y hasta día 35
    svle = student_vle[student_vle["date"] <= 35].merge(valid_keys, on=keys, how="inner")

    # Clics previos al inicio (días -25 a -1)
    prev_clicks = (
        svle[(svle["date"] >= -25) & (svle["date"] <= -1)]
        .groupby(keys, as_index=False)["sum_click"]
        .sum()
        .rename(columns={"sum_click": "clics_previos"})
    )

    # Clics durante el curso (días 0 a 35) y días activos
    svle_curso = svle[(svle["date"] >= 0) & (svle["date"] <= 35)].copy()
    curso_agg = (
        svle_curso.groupby(keys, as_index=False)
        .agg(
            clics_curso=("sum_click", "sum"),
            dias_activos=("date", "nunique"),
        )
    )

    # Clics por los 5 tipos de actividad transversales (días 0 a 35)
    tipos_vle = ["forumng", "oucontent", "homepage", "subpage", "resource"]
    svle_tipos = svle_curso.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )
    svle_tipos = svle_tipos[svle_tipos["activity_type"].isin(tipos_vle)]
    piv_tipos = (
        svle_tipos.pivot_table(
            index=keys,
            columns="activity_type",
            values="sum_click",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    piv_tipos.columns.name = None
    piv_tipos = piv_tipos.rename(columns={t: f"clics_{t}" for t in tipos_vle})

    # Unir bloques de clics y rellenar con 0 donde no hubo actividad
    df = df.merge(prev_clicks, on=keys, how="left")
    df = df.merge(curso_agg, on=keys, how="left")
    df = df.merge(piv_tipos, on=keys, how="left")

    click_cols = [
        "clics_previos",
        "clics_curso",
        "clics_forumng",
        "clics_oucontent",
        "clics_homepage",
        "clics_subpage",
        "clics_resource",
    ]
    for col in click_cols + ["dias_activos"]:
        df[col] = df[col].fillna(0.0)

    # Transformación log(1 + x) en conteos de clics
    for col in click_cols:
        df[col] = np.log1p(df[col])

    # 4. Selección final de columnas y partición temporal por estudiante
    final_cols = [
        "id_student",
        "code_module",
        "code_presentation",
        "y",
        # Predictores numéricos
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
        # Predictores categóricos
        "age_band",
        "highest_education",
        # Variables solo para auditoría de equidad (no entran al modelo)
        "gender",
        "disability",
        "imd_band",
        "region",
    ]
    df_clean = df[final_cols].copy()

    train_df = df_clean[df_clean["code_presentation"].isin(["2013B", "2013J", "2014B"])].copy()
    test_raw = df_clean[df_clean["code_presentation"] == "2014J"].copy()

    estudiantes_train = set(train_df["id_student"].unique())
    test_df = test_raw[~test_raw["id_student"].isin(estudiantes_train)].copy()
    excluidos = len(test_raw) - len(test_df)

    print(f"\nEntrenamiento (2013B, 2013J, 2014B): {len(train_df)} ({train_df['y'].mean():.1%} riesgo)")
    print(f"Prueba (2014J sin vistos): {len(test_df)} ({test_df['y'].mean():.1%} riesgo)")
    print(f"Excluidos en 2014J por ya estar en train: {excluidos} (esperado: 1226)")

    train_df.to_csv(PROCESSED_DIR / "train_dia35.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_dia35.csv", index=False)
    print("\nDatasets guardados exitosamente en data/processed/.")


if __name__ == "__main__":
    construir_dataset()