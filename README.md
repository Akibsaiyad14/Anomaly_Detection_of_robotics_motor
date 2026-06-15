# Anomaly Detection / Rodi API Project

## **Project Overview**
- **Description:** A Python project for motor anomaly detection and a Django REST API (`api`) exposing processed motor and anomaly data. The repo includes data-processing scripts (machine-learning and ETL using pandas, scikit-learn, SQLAlchemy) and a Django app that serves results from a MySQL database.
- **Key parts:** Django API in `rodiapi/` and processing scripts under `backuped_scripts/`.

## **Requirements**
- Python 3.9+ recommended.
- Install Python packages from `req.txt` or `rodiapi/require.txt`:

```bash
pip install -r req.txt
# or for the API project specifically
pip install -r rodiapi/require.txt
```

## **Configuration & Environment**
- The Django settings file is at [rodiapi/rodiapi/settings.py](rodiapi/rodiapi/settings.py).
- The app uses `django-environ` and reads environment variables from a `.env` file or environment:
  - `DATABASE_USER`
  - `DATABASE_PASS`
  - `DATABASE_HOST`
- Database defaults in code assume a MySQL database named `abb_rodi_factory` (see `DATABASES` in settings).
- Note: `SECRET_KEY` and `DEBUG=True` are set in settings; change these for production.

## **Database**
- Schema models are defined in [rodiapi/api/models.py](rodiapi/api/models.py). Main tables:
  - `Time_Dimension` — timestamps and time parts
  - `Motor_Dimension` — motor metadata
  - `Original_MotorData` — ingested raw motor measurements
  - `Fact_PositionvsSpeed`, `Fact_PositionvsCurrent` — aggregated facts
  - `Fact_Anomalies` — detected anomalies
  - `Parameters_Threshold` — calculated thresholds per motor/speed
  - `Model_Results` — stored model evaluation results
- Django migrations exist under `rodiapi/api/migrations/`.

## **Run the Django API (development)**
1. Create a virtualenv and install requirements.
2. Set environment variables (or create a `.env`) for DB credentials.
3. From `rodiapi/` run:

```bash
python manage.py migrate
python manage.py runserver 0.0.0.0:8000
```

- The root API routes are mounted in [rodiapi/rodiapi/urls.py](rodiapi/rodiapi/urls.py) and app endpoints are in [rodiapi/api/urls.py](rodiapi/api/urls.py).

## **API Endpoints**
- The project uses Django REST Framework. The viewsets registered (via router) expose CRUD endpoints for these resources:
  - `fact_anomalies` — [api.views.FactAnomaliesViewSet](rodiapi/api/views.py)
  - `fact_correlationmatrix`
  - `fact_positionvscurrent`
  - `fact_positionvsspeed`
  - `model_results`
  - `motor_dimension`
  - `parameters_threshold`
  - `time_dimension`
  - `original_motor_data`

- Most viewsets support filtering by query param `motor` and use a custom pagination class defined at [rodiapi/api/pagination.py](rodiapi/api/pagination.py). Default page size is configured in settings (`PAGE_SIZE`).

## **Data processing & ML scripts**
- Location: `backuped_scripts/` — several ETL and anomaly-detection scripts, e.g.:
  - `mainScriptforTheProcess.py` — large ETL/ML pipeline: feature engineering, threshold calculation, IsolationForest, batch inserts into MySQL using SQLAlchemy.
  - `AnomalyPlusFeature2_autothresholds-zscore.py`, `anomalies_svm_isolation.py`, `newwithsepratemotors_randomforest.py` — alternate detection approaches (SVM, RandomForest, z-score thresholds).
  - `optimise_apache_spark.py`, `optimised_chunk_anomaly.py` — scripts aimed at scaling/batch processing (use PySpark / chunked processing).
  - `tensorflowscript.py`, `test.py`, others — helper or experimental scripts.

- These scripts expect access to the same MySQL DB and use table names matching the Django models (see `mainScriptforTheProcess.py` for connection and table usage).

## **Running the main processing script**
- Edit DB connection details in `backuped_scripts/mainScriptforTheProcess.py` (or configure to read env vars).
- Run the script using an environment with required packages installed:

```bash
python backuped_scripts/mainScriptforTheProcess.py
```

- Logging is written to `processing_log.txt` by some scripts.

## **Development notes & gotchas**
- Database primary keys use `BigAutoField` / `BigAutoField` in models — ensure MySQL schema supports these types and default sequences correctly if inserting outside Django.
- `DEBUG = True` and `ALLOWED_HOSTS = ['*']` are set — tighten for production.
- The code mixes Django ORM and SQLAlchemy in processing scripts; ensure transactions and connections are handled carefully to avoid integrity errors.
- Large batch inserts are done with `to_sql(..., if_exists='append')`. For large datasets, tune `batch_size`, DB pool, and MySQL settings.

## **Where to find things**
- Django project: [rodiapi/](rodiapi/)
- Django settings: [rodiapi/rodiapi/settings.py](rodiapi/rodiapi/settings.py)
- API app: [rodiapi/api/](rodiapi/api/)
- Processing scripts: [backuped_scripts/](backuped_scripts/)
- Requirements: `req.txt` and `rodiapi/require.txt`

## **Next steps / Recommendations**
- Add a `.env.example` documenting required env vars.
- Move sensitive settings out of source (`SECRET_KEY`, DB credentials).
- Add small HOWTOs per processing script describing expected input CSVs and parameters.

---

If you want, I can:
- Generate a `.env.example` with the DB vars.
- Add brief HOWTO comments to the top of the main scripts.
- Run quick checks (lint/tests) in the repo.

