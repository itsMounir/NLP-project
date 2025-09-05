# CV-Job Matching API

A FastAPI backend system for matching CVs with job descriptions using hybrid machine learning models.

## Features

1. **HR Feature**: Match multiple CVs against a job description
2. **User Feature**: Find matching jobs for a CV

## Project Structure
Project2/
├── app/
│   ├── api/
│   │   └── endpoints.py
│   ├── core/
│   │   └── model_loader.py
│   ├── models/
│   ├── services/
│   │   ├── hr_service.py
│   │   └── user_service.py
│   ├── utils/
│   │   ├── file_handlers.py
│   │   └── preprocess.py
│   └── main.py
├── models/
│   ├── hybrid_model.pkl
│   ├── scaler.pkl
│   ├── skills_index.faiss
│   ├── experience_index.faiss
│   ├── languages_index.faiss
│   └── metadata.pkl
├── export_model.py
├── requirements.txt
└── README.md

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt

2. Export trained models (if not already done):
    ```bash
    python export_model.py --load-existing --model-dir models

3. Run the API:
    ```bash
    uvicorn app.main:app --reload


## API Endpoints
### HR Feature
- POST /hr/match-cvs : Match multiple CVs to a job description
  - Form parameters:
    - job_description : Job description text
    - job_title : Job title (optional)
    - cv_files : List of CV PDF files
### User Feature
- POST /user/find-jobs : Find matching jobs for a CV
  - Form parameters:
    - cv_file : CV PDF file
    - top_k : Number of top matching jobs to return (default: 10)
### Health Check
- GET /health : Check API health and model loading status
## Model Components
- Hybrid Model : Combines FAISS similarity with ML model (Random Forest or Gradient Boosting)
- FAISS Indices : For efficient similarity search of skills, experience, and languages
- Sentence Transformer : For text embedding generation


This implementation provides a complete FastAPI backend system that integrates the trained hybrid machine learning model for CV-job matching, with separate services for HR and user features as specified in the requirements.