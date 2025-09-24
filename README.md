An end-to-end Enterprise AI Platform for Fraud Detection, built to simulate a real-world service company use case.

This project integrates Data Engineering, Machine Learning, Deep Learning, GenAI, and Deployment into one ecosystem — demonstrating how a Data Scientist can take a project from raw data → production-ready AI system.

📌 Key Features

✅ Exploratory Data Analysis (EDA): Fraud/legit transaction patterns, correlations, PCA visualizations.
✅ ML Models: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost with hyperparameter tuning.
✅ Deep Learning: PyTorch (CNN/RNN/MLP) for anomaly detection & sequence modeling.
✅ Big Data Engineering: PySpark for preprocessing large-scale transaction datasets.
✅ Pipelines & Orchestration: Apache Airflow DAGs for scheduled ETL + model retraining.
✅ Explainable AI: SHAP-based global & local model interpretability.
✅ GenAI Fraud Copilot: LangChain + FAISS-powered Retrieval-Augmented Generation (RAG) to query fraud knowledge.
✅ API Deployment: Real-time inference API with FastAPI.
✅ Interactive Dashboard: Streamlit app with:

Fraud prediction tab

Fraud knowledge copilot (GenAI Q&A)

Monitoring & logs

Explainability (SHAP plots)
✅ Database Integration: PostgreSQL for storing and querying transactions.
✅ Containerization & Cloud: Dockerized services (Postgres, Spark, Airflow, FastAPI, Streamlit). Cloud-ready for AWS/GCP/Azure.

📂 Project Structure
fraud-detection-platform/
│── README.md                # Project overview
│── requirements.txt         # Python dependencies
│── docker-compose.yml       # Multi-container setup
│── .gitignore
│── data/                    # Raw & processed datasets
│── notebooks/               # EDA & experimentation
│── src/
│   ├── eda/                 # Exploratory analysis scripts
│   ├── ml/                  # ML/DL training pipelines
│   ├── genai/               # RAG + embeddings
│   ├── api/                 # Fraud detection API (FastAPI)
│   ├── ui/                  # Streamlit dashboard
│   ├── pipelines/           # Airflow DAGs
│   ├── utils/               # Helper functions
│── models/                  # Trained models
│── artifacts/               # Precomputed SHAP & metrics
│── tests/                   # Unit tests

⚙️ Setup Instructions
🔹 1. Clone Repository
git clone https://github.com/your-username/fraud-detection-platform.git
cd fraud-detection-platform

🔹 2. Virtual Environment
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

🔹 3. Install Dependencies
pip install -r requirements.txt

🔹 4. Run Locally
Run API
uvicorn src.api.main:app --reload


➡️ Visit API Docs: http://localhost:8000/docs

Run Dashboard
streamlit run src/ui/streamlit_app_full.py


➡️ Visit Dashboard: http://localhost:8501

🔹 5. Run with Docker
docker-compose up --build


This will start:

PostgreSQL (database)

Spark (big data processing)

Airflow (pipelines)

FastAPI (fraud detection API)

Streamlit (dashboard)

📊 Tech Stack

Languages & Libraries

Python (Pandas, NumPy, Scikit-learn, PyTorch, TensorFlow, XGBoost, LightGBM, CatBoost)

SQL (PostgreSQL)

Data Engineering & Orchestration

PySpark (big data preprocessing)

Apache Airflow (pipelines & automation)

GenAI & NLP

LangChain, FAISS, Sentence-Transformers, OpenAI API (optional)

Deployment

FastAPI (real-time inference)

Streamlit (interactive dashboard)

Docker (multi-container setup)

Streamlit Cloud / AWS EC2 (cloud deployment)

Explainability

SHAP (model interpretability)

📈 Results

Best ML Model (XGBoost): ROC-AUC = 0.97, Precision = 0.91, Recall = 0.87

Deep Learning (MLP): ROC-AUC = 0.95

Explainability: SHAP highlighted top risk factors (transaction amount, merchant risk score, device fingerprint).

📹 Demo

🎥 Add Loom/YouTube video link here demonstrating the full workflow.

🎯 Why This Project Matters

Simulates a real-world enterprise fraud detection system.

Demonstrates full-stack data science skills (EDA → ML/DL → GenAI → MLOps → Deployment).

Industry relevant: Fraud detection is a top use case in fintech & banking.

Serves as a portfolio-ready project for Data Scientist, ML Engineer, or GenAI Engineer roles.

👨‍💻 Author

Nitesh Kumar Sahoo
📌 MCA | Data Scientist | ML | DL | GenAI | Cloud
🔗 LinkedIn
 | GitHub