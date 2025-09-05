from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Optional
import os

from app.services.hr_service import HRService
from app.services.user_service import UserService
from app.utils.file_handlers import extract_text_from_pdf, process_multiple_pdfs
from app.core.model_loader import ModelLoader

router = APIRouter()

@router.post("/hr/match-cvs", tags=["HR"])
async def match_cvs_to_job(
    job_description: str = Form(...),
    job_title: str = Form(""),
    cv_files: List[UploadFile] = File(...)
):
    """Match multiple CVs to a job description"""
    try:
        # Check if model is loaded
        if not ModelLoader.is_initialized():
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        # Check if files are provided
        if not cv_files:
            raise HTTPException(status_code=400, detail="No CV files provided")
        
        # Process PDF files
        cv_texts = {}
        for i, file in enumerate(cv_files):
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"File {file.filename} is not a PDF")
            
            cv_id = f"cv_{i+1}"
            text = extract_text_from_pdf(file.file)
            cv_texts[cv_id] = text
        
        # Match CVs to job
        results = HRService.match_cvs_to_job(job_description, cv_texts, job_title)
        
        return {
            "job_title": job_title,
            "job_description": job_description,
            "matches": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/user/find-jobs", tags=["User"])
async def find_matching_jobs(
    cv_file: UploadFile = File(...),
    top_k: int = Form(10)
):
    """Find matching jobs for a CV"""
    try:
        # Check if model is loaded
        if not ModelLoader.is_initialized():
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        # Check if file is provided
        if not cv_file:
            raise HTTPException(status_code=400, detail="No CV file provided")
        
        # Check if file is a PDF
        if not cv_file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="File is not a PDF")
        
        # Extract text from PDF
        cv_text = extract_text_from_pdf(cv_file.file)
        
        # Find matching jobs
        job_dataset_path = os.path.join(os.getcwd(), "datasets", "job_desc_skill.csv")
        results = UserService.find_matching_jobs(cv_text, job_dataset_path, top_k)
        
        return {
            "matches": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))