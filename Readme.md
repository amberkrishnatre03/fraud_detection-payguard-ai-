# PayGuard AI — End-to-End Real-Time Payment Fraud Detection & Explainable Telemetry System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Champion_Model-LightGBM-02569B)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-FF6F00)](https://shap.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/Inference_API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Command_Center-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PostgreSQL](https://img.shields.io/badge/Cloud_DB-Neon_PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://neon.tech/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**PayGuard AI** is a production-deployed, end-to-end machine learning platform engineered to detect fraudulent digital payment transactions in real time. Trained on **590,540 transactions** across **438 features** from the **IEEE-CIS Fraud Detection** benchmark (3.50% positive fraud class), PayGuard combines a **LightGBM** gradient-boosted champion model, exact **TreeSHAP** per-transaction explainability, a **FastAPI** inference microservice, **Neon Cloud PostgreSQL** audit persistence, and an interactive **Streamlit + Plotly** operations command center—containerized with **Docker** and deployed on **Render**.

---

## Table of Contents
1. [Live Production Endpoints](#1-live-production-endpoints)
2. [Business Problem & Core Engineering Challenges](#2-business-problem--core-engineering-challenges)
3. [System Architecture & Runtime Lifecycle](#3-system-architecture--runtime-lifecycle)
4. [Dataset & Exploratory Data Analysis (`eda.ipynb`)](#4-dataset--exploratory-data-analysis-edaipynb)
5. [Preprocessing & Feature Engineering Pipeline](#5-preprocessing--feature-engineering-pipeline)
6. [Model Benchmarking & Champion Selection](#6-model-benchmarking--champion-selection)
7. [Real-Time Explainability with TreeSHAP](#7-real-time-explainability-with-treeshap)
8. [Cloud Database Schema (Neon PostgreSQL)](#8-cloud-database-schema-neon-postgresql)
9. [REST API Reference (FastAPI)](#9-rest-api-reference-fastapi)
10. [Analyst Command Center UI (Streamlit + Plotly)](#10-analyst-command-center-ui-streamlit--plotly)
11. [Repository Structure](#11-repository-structure)
12. [Local Setup & Reproducibility](#12-local-setup--reproducibility)
13. [Multi-Service Cloud Deployment on Render](#13-multi-service-cloud-deployment-on-render)
14. [Complete Tech Stack & Rationale](#14-complete-tech-stack--rationale)

---

## 1. Live Production Endpoints

| Service | Platform | Live Endpoint | Role |
| :--- | :--- | :--- | :--- |
| **Command Center Dashboard** | Render (`Docker`) | https://payguard-dashboard-8jpz.onrender.com | Real-time transaction scanner, holdout preset testing & Plotly telemetry |
| **Inference REST API** | Render (`Docker`) | https://payguard-api-ev8f.onrender.com | Low-latency fraud scoring (`POST /predict`), TreeSHAP computation & DB logging |
| **OpenAPI Swagger Docs** | Render (`FastAPI`) | https://payguard-api-ev8f.onrender.com/docs | Interactive API schema & live JSON payload testing |
| **Service Health Probe** | Render (`FastAPI`) | https://payguard-api-ev8f.onrender.com/health | Liveness check verifying LightGBM & OrdinalEncoder artifacts are loaded |
| **Cloud Audit Database** | Neon (`PostgreSQL`) | Managed Serverless Postgres | Persistent storage for scored transactions, risk tiers & SHAP attributions |
| **Source Code & EDA** | GitHub | https://github.com/amberkrishnatre03/fraud_detection-payguard-ai- | Complete codebase, serialized model artifacts & exploratory notebook |

> **Free-Tier Cold-Start Note:** Both web services run on Render's Free container tier, which suspends idle instances after 15 minutes of inactivity. If a container is cold, the initial request takes ~30–45 seconds while the Docker image initializes; all subsequent inference requests execute in milliseconds.

---

## 2. Business Problem & Core Engineering Challenges

In high-volume card-not-present (CNP) payment processing, automated fraud detection systems must solve four compounding statistical and operational problems:

1. **Severe Class Imbalance (3.50% Fraud Rate):** Out of 590,540 transactions, only 20,663 are fraudulent. Standard classifiers trained without imbalance handling achieve 96.50% raw accuracy simply by predicting "legitimate" on every transaction while catching zero fraud. PayGuard optimizes **Precision-Recall AUC (PR-AUC)** and **ROC-AUC** to maximize fraud capture without blocking legitimate customers.
2. **Temporal Non-Stationarity & Data Leakage:** Fraud rings adapt rapidly over time. Randomly shuffling rows (`train_test_split(..., shuffle=True)`) leaks future behavioral patterns and card velocity distributions into past training folds, inflating offline metrics. PayGuard enforces a strict **chronological train/validation split** sorted by `TransactionDT`.
3. **High-Cardinality & Structural Missingness:** Payment telemetry contains high-cardinality categorical identifiers (`card1`–`card6`, `ProductCD`, `P_emaildomain`, `R_emaildomain`) with unseen production values, alongside >70% structured missingness in device/identity columns when transactions occur on card-present or non-digital channels.
4. **Decision Accountability & Audit Compliance:** Fraud analysts cannot act on an opaque probability score alone. Every flagged transaction requires real-time latency, human-readable feature attributions (`TreeSHAP`) explaining *why* it was flagged, and an immutable database audit trail.

---

## 3. System Architecture & Runtime Lifecycle

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│                        PayGuard AI Production Architecture                    │
│                                                                               │
│  ┌──────────────────────────────────┐       HTTP POST /predict (JSON)         │
│  │   Streamlit Command Center       │ ─────────────────────────────────────▶  │
│  │   (payguard-dashboard)           │                                         │
│  │                                  │ ◀─────────────────────────────────────  │
│  │   • Tab 1: Live Risk Scanner     │       {fraud_probability, risk_tier,    │
│  │   • Holdout Sample Loader        │        is_fraud, top_drivers[]}         │
│  │   • Feature Field Guide          │                                         │
│  │   • Tab 2: Plotly Telemetry UI   │       ┌──────────────────────────────┐  │
│  └────────────────┬─────────────────┘       │   FastAPI Inference Server   │  │
│                   │                         │   (payguard-api)             │  │
│                   │ SQL SELECT              │                              │  │
│                   │ (Live Telemetry)        │   1. Pydantic Schema Check   │  │
│                   ▼                         │   2. Feature Engineering     │  │
│  ┌──────────────────────────────────┐       │   3. OrdinalEncoder Align    │  │
│  │    Neon Cloud PostgreSQL         │ ◀─────┤   4. LightGBM Scoring        │  │
│  │    Table: fraud_audit_logs       │  SQL  │   5. TreeExplainer (SHAP)    │  │
│  └──────────────────────────────────┘ INSERT└──────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘