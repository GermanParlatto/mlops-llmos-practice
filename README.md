# MLOps / LLMOps Practice

Práctica integradora de MLOps y LLMOps con dos componentes principales: seguimiento de experimentos con MLflow y despliegue de modelos con FastAPI.

## Objetivos

- Entrenar y comparar modelos de clasificación registrando métricas, parámetros y artefactos con **MLflow**.
- Construir una API de inferencia con **FastAPI** exponiendo endpoints de ML/NLP.
- Contenerizar y desplegar la API en **GCP Cloud Run**.

---

## Contenido

```
.
├── masterclass_practica.ipynb  # Notebook principal (MLflow + FastAPI)
├── main.py                     # Script FastAPI local
├── api/
│   ├── main.py                 # Script FastAPI para producción
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   └── diabetes.csv
└── artifacts/                  # Capturas de pantalla y gráficos
```

### Notebook `masterclass_practica.ipynb`

| Sección | Contenido |
|---|---|
| 1 – Importar librerías | Setup del entorno |
| 2 – Dataset | Pima Indians Diabetes (768 filas, clasificación binaria) |
| 3 – EDA | Distribuciones, balance de clases, correlaciones |
| 4 – Preprocesamiento | Imputación con mediana + StandardScaler |
| 5 – MLflow | Tracking de runs, comparación de hiperparámetros, Model Registry |
| Practica FastAPI | Capturas de endpoints, código y despliegue en Cloud Run |

### API FastAPI (`api/main.py`)

| Endpoint | Método | Descripción |
|---|---|---|
| `/palindromo` | GET | Verifica si una palabra o frase es palíndromo |
| `/hipotenusa` | GET | Calcula la hipotenusa dados los catetos `a` y `b` |
| `/celsius-fahrenheit` | GET | Convierte temperatura de Celsius a Fahrenheit |
| `/generate-email` | POST | Genera el cuerpo de un email (Qwen2.5-0.5B-Instruct) |
| `/token-classification` | GET | Reconocimiento de entidades nombradas (bert-base-NER) |

---

## Cómo correr

### Instalar dependencias
```bash
uv sync
```

### Jupyter Notebook
```bash
uv run jupyter lab
```

### API en desarrollo
```bash
uv run fastapi dev main.py
# Docs: http://localhost:8000/docs
```

### Docker
```bash
docker build -t mlops-api api/
docker run -p 8080:8080 mlops-api
```

### MLflow UI
```bash
uv run mlflow ui --port 5000
```

---

## Stack

- **Python 3.11** · uv
- **MLflow 2.14+** · XGBoost · scikit-learn
- **FastAPI** · Transformers (HuggingFace) · PyTorch
- **GCP Cloud Run** (despliegue opcional)
