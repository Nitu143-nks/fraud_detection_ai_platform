# create_src_structure.py
import os

folders = [
    "src",
    "src/utils",
    "src/data_ingestion",
    "src/features",
    "src/models",
    "src/pipelines",
    "src/genai",
    "src/deployment",
    "src/ui",
]

files = [
    "src/__init__.py",
    "src/config.py",
    "src/utils/__init__.py",
    "src/utils/logger.py",
    "src/utils/helpers.py",
    "src/data_ingestion/__init__.py",
    "src/data_ingestion/load_data.py",
    "src/features/__init__.py",
    "src/features/feature_engineering.py",
    "src/models/__init__.py",
    "src/models/train.py",
    "src/models/save_load.py",
    "src/pipelines/__init__.py",
    "src/pipelines/ml_pipeline.py",
    "src/genai/__init__.py",
    "src/genai/vectorstore_builder.py",
    "src/genai/rag_query.py",
    "src/deployment/__init__.py",
    "src/deployment/fastapi_genai.py",
    "src/ui/streamlit_app_genai.py",
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

for file in files:
    if not os.path.exists(file):
        with open(file, "w", encoding="utf-8") as f:
            if file.endswith("__init__.py"):
                f.write("")  # keep __init__ empty

print("src/ structure created successfully!")
