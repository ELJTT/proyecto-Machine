# Predicción temprana de estudiantes en riesgo (OULAD, día 35)

Proyecto final de MAC 4002 Aprendizaje Automático (USFQ). Se predice si una matrícula terminará en
`Fail` o `Withdrawn` usando solo la información disponible hasta el día 35 del curso, con los datos
públicos de la Open University (OULAD).

**Autores:** 

Jhoan Laica
Jhonatan Alcivar

## Estructura

```
├── 01_preparar_datos.py      población, variables al día 35 y partición temporal
├── 02_entrenar_modelos.py    búsqueda de hiperparámetros, selección del ganador y del umbral (solo entrenamiento)
├── 03_generar_resultados.py  evaluación única en la prueba (2014J), tablas y figuras
├── comun.py                  columnas, pipelines, costos y umbral compartidos por 02 y 03
├── requirements.txt
├── data/
│   ├── raw/                  CSV originales de OULAD (ver "Datos")
│   └── processed/            train_dia35.csv y test_dia35.csv (salida de 01)
├── resultados/               tablas (CSV) y seleccion_modelo.json
├── figuras/                  figuras 01 a 04 (PNG)
└── models/                   modelo ganador entrenado (joblib)
```

## Instalación

Python 3.10 o superior. Desde la raíz del repositorio:

```bash
pip install -r requirements.txt
```

## Datos

`data/raw/` incluye las tablas pequeñas de OULAD. Faltan `vle.csv` y `studentVle.csv`: este último
pesa unos 450 MB y supera el límite de GitHub. Hay dos opciones:

- **Automática:** `01_preparar_datos.py` descarga el ZIP de OULAD desde el UCI Machine Learning
  Repository si no encuentra esos archivos.
- **Manual:** descargar OULAD desde <https://analyse.kmi.open.ac.uk/open-dataset> (o desde UCI) y
  copiar los siete CSV en `data/raw/`.

`data/processed/` ya contiene la salida de 01, así que 02 y 03 se pueden ejecutar sin descargar nada.

## Ejecución

Desde la raíz del repositorio, en este orden:

```bash
python 01_preparar_datos.py       # opcional si data/processed/ ya existe
python 02_entrenar_modelos.py     # unos 4 minutos
python 03_generar_resultados.py   # menos de 1 minuto
```

02 usa solo los datos de entrenamiento (2013B, 2013J, 2014B) y guarda sus decisiones en
`resultados/seleccion_modelo.json`. 03 lee ese archivo, reajusta el ganador con todo el
entrenamiento y usa la prueba (2014J) una sola vez.

## Qué genera cada script

| Script | Archivos |
|---|---|
| 01 | `data/processed/train_dia35.csv`, `data/processed/test_dia35.csv` |
| 02 | `resultados/tabla_comparativa_cv.csv` (AP de CV, media y desviación estándar, con los mejores hiperparámetros), `resultados/seleccion_modelo.json` (ganador, hiperparámetros, umbrales 2:1, 3:1 y 4:1) |
| 03 | `resultados/tabla_resultados_prueba.csv` (métricas en prueba con intervalos bootstrap del 95 %), `resultados/tabla_sensibilidad_costos.csv`, `resultados/tabla_auditoria_equidad.csv`, `resultados/tabla_coeficientes_reglog.csv`, `figuras/01` a `04`, `models/ganador_dia35.joblib` |

La métrica de selección es la precisión promedio (AP, `average_precision_score` de scikit-learn).

## Reproducibilidad

- Semilla fija (`RANDOM_STATE = 42`) y validación cruzada de 5 pliegues agrupada por estudiante,
  sin barajar.
- Resultados verificados con Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1,
  imbalanced-learn 0.14.2 y matplotlib 3.11.2. Con otras versiones, algunos promedios de CV pueden
  variar en la cuarta decimal.

## Datos y licencia

OULAD se distribuye bajo la licencia CC BY 4.0. Si usan los datos, citen:

> Kuzilek, J., Hlosta, M. y Zdrahal, Z. (2017). Open University Learning Analytics dataset.
> *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171
