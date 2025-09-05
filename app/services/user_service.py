import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from app.core.model_loader import ModelLoader
from app.utils.preprocess import parse_cv_sections, extract_languages_from_text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UserService:
    @staticmethod
    def process_cv(cv_text: str) -> Dict[str, Any]:
        """Process CV text and extract sections and embeddings"""
        try:
            # Get sentence transformer model
            model = ModelLoader.get_sentence_transformer()
            
            # Parse CV sections
            sections = parse_cv_sections(cv_text)
            
            # Extract relevant sections
            skills = sections.get("Skills", "")
            experience = sections.get("Experience", "")
            languages = sections.get("Languages", "")
            
            # Generate embeddings
            skills_embedding = model.encode(skills, normalize_embeddings=True).astype('float32')
            experience_embedding = model.encode(experience, normalize_embeddings=True).astype('float32')
            languages_embedding = model.encode(languages, normalize_embeddings=True).astype('float32')
            
            return {
                "text": cv_text,
                "skills": skills,
                "experience": experience,
                "languages": languages,
                "skills_embedding": skills_embedding,
                "experience_embedding": experience_embedding,
                "languages_embedding": languages_embedding
            }
        except Exception as e:
            logger.error(f"Error processing CV: {str(e)}")
            raise
    
    @staticmethod
    def predict_job_match(cv_data: Dict[str, Any], job_data: Dict[str, Any]) -> float:
        """Predict match score between CV and job using hybrid model"""
        try:
            # Get model components
            hybrid_model = ModelLoader.get_hybrid_model()
            scaler = ModelLoader.get_scaler()
            
            if not hybrid_model or not scaler:
                # Fallback to similarity-based scoring if model not available
                skills_similarity = float(np.dot(cv_data["skills_embedding"], job_data["skills_embedding"].T))
                experience_similarity = float(np.dot(cv_data["experience_embedding"], job_data["job_embedding"].T))
                languages_similarity = float(np.dot(cv_data["languages_embedding"], job_data["languages_embedding"].T))
                
                # Normalize similarities
                skills_similarity = max(0, min(1, skills_similarity))
                experience_similarity = max(0, min(1, experience_similarity))
                languages_similarity = max(0, min(1, languages_similarity))
                
                # Calculate weighted similarity
                return (
                    0.4 * skills_similarity +
                    0.4 * experience_similarity +
                    0.2 * languages_similarity
                )
            
            # Calculate similarities
            skills_similarity = float(np.dot(cv_data["skills_embedding"], job_data["skills_embedding"].T))
            experience_similarity = float(np.dot(cv_data["experience_embedding"], job_data["job_embedding"].T))
            languages_similarity = float(np.dot(cv_data["languages_embedding"], job_data["languages_embedding"].T))
            
            # Normalize similarities
            skills_similarity = max(0, min(1, skills_similarity))
            experience_similarity = max(0, min(1, experience_similarity))
            languages_similarity = max(0, min(1, languages_similarity))
            
            # Prepare features
            numerical_features = np.array([[skills_similarity, experience_similarity, languages_similarity]])
            scaled_numerical = scaler.transform(numerical_features)
            
            # Generate text embeddings for job title and skills
            job_title_emb = job_data["job_title_embedding"].reshape(1, -1)
            job_skills_emb = job_data["skills_embedding"].reshape(1, -1)
            
            # Combine features
            X = np.hstack([scaled_numerical, job_title_emb, job_skills_emb])
            
            # Predict relevance score
            relevance_score = hybrid_model.predict_proba(X)[0, 1]
            
            return float(relevance_score)
        except Exception as e:
            logger.error(f"Error predicting job match: {str(e)}")
            raise
    
    @staticmethod
    def find_matching_jobs(cv_text: str, job_dataset_path: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Find matching jobs for a CV"""
        try:
            # Process CV
            cv_data = UserService.process_cv(cv_text)
            print(cv_data)
            
            # Load job dataset
            job_df = pd.read_csv(job_dataset_path)
            
            # Get sentence transformer model
            model = ModelLoader.get_sentence_transformer()
            
            # Process each job
            results = []
            for _, job in job_df.iterrows():
                job_title = job["Job Title"]
                job_description = job["Job Description"]
                required_skills = job["required Skills"]
                
                # Generate embeddings
                job_embedding = model.encode(job_description, normalize_embeddings=True).astype('float32')
                skills_embedding = model.encode(required_skills, normalize_embeddings=True).astype('float32')
                job_title_embedding = model.encode(job_title, normalize_embeddings=True).astype('float32')
                
                # Extract languages from job description
                required_languages = extract_languages_from_text(job_description)
                languages_embedding = model.encode(required_languages if required_languages else "", 
                                                  normalize_embeddings=True).astype('float32')
                
                job_data = {
                    "job_title": job_title,
                    "job_description": job_description,
                    "required_skills": required_skills,
                    "required_languages": required_languages,
                    "job_embedding": job_embedding,
                    "skills_embedding": skills_embedding,
                    "languages_embedding": languages_embedding,
                    "job_title_embedding": job_title_embedding
                }
                
                # Predict match score
                match_score = UserService.predict_job_match(cv_data, job_data)
                
                results.append({
                    "job_title": job_title,
                    # "job_description": job_description,
                    "required_skills": required_skills,
                    "match_score": match_score
                })
            
            # Sort results by match score
            results.sort(key=lambda x: x["match_score"], reverse=True)
            
            # Return top-k results
            return results[:top_k]
        except Exception as e:
            logger.error(f"Error finding matching jobs: {str(e)}")
            raise