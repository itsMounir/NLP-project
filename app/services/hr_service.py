import numpy as np
from typing import Dict, List, Any, Tuple
from app.core.model_loader import ModelLoader
from app.utils.preprocess import parse_cv_sections, extract_languages_from_text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HRService:
    @staticmethod
    def process_job_description(job_description: str, job_title: str = "") -> Dict[str, Any]:
        """Process job description and extract embeddings"""
        try:
            # Get sentence transformer model
            model = ModelLoader.get_sentence_transformer()
            
            # Extract required skills from job description (simplified)
            required_skills = job_description
            
            # Extract languages from job description
            required_languages = extract_languages_from_text(job_description)
            
            # Generate embeddings
            job_embedding = model.encode(job_description, normalize_embeddings=True).astype('float32')
            skills_embedding = model.encode(required_skills, normalize_embeddings=True).astype('float32')
            languages_embedding = model.encode(required_languages if required_languages else "", 
                                              normalize_embeddings=True).astype('float32')
            
            return {
                "job_title": job_title,
                "job_description": job_description,
                "required_skills": required_skills,
                "required_languages": required_languages,
                "job_embedding": job_embedding,
                "skills_embedding": skills_embedding,
                "languages_embedding": languages_embedding
            }
        except Exception as e:
            logger.error(f"Error processing job description: {str(e)}")
            raise
    
    @staticmethod
    def process_cv(cv_text: str, cv_id: str) -> Dict[str, Any]:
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
                "cv_id": cv_id,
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
    def calculate_similarity(job_data: Dict[str, Any], cv_data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate similarity between job and CV"""
        try:
            # Get FAISS indices
            indices = ModelLoader.get_faiss_indices()
            
            # If FAISS indices are not available, use direct cosine similarity
            if not indices["skills"] or not indices["experience"] or not indices["languages"]:
                # Calculate cosine similarity directly
                skills_similarity = float(np.dot(job_data["skills_embedding"], cv_data["skills_embedding"].T))
                experience_similarity = float(np.dot(job_data["job_embedding"], cv_data["experience_embedding"].T))
                languages_similarity = float(np.dot(job_data["languages_embedding"], cv_data["languages_embedding"].T))
            else:
                # Use FAISS for similarity calculation
                skills_similarity = float(indices["skills"].search(job_data["skills_embedding"].reshape(1, -1), k=1)[0][0][0])
                experience_similarity = float(indices["experience"].search(job_data["job_embedding"].reshape(1, -1), k=1)[0][0][0])
                languages_similarity = float(indices["languages"].search(job_data["languages_embedding"].reshape(1, -1), k=1)[0][0][0])
            
            # Normalize similarities
            skills_similarity = max(0, min(1, skills_similarity))
            experience_similarity = max(0, min(1, experience_similarity))
            languages_similarity = max(0, min(1, languages_similarity))
            
            # Calculate weighted similarity
            weighted_similarity = (
                0.4 * skills_similarity +
                0.4 * experience_similarity +
                0.2 * languages_similarity
            )
            
            return {
                "skills_similarity": skills_similarity,
                "experience_similarity": experience_similarity,
                "languages_similarity": languages_similarity,
                "weighted_similarity": weighted_similarity
            }
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            raise
    
    @staticmethod
    def match_cvs_to_job(job_description: str, cv_texts: Dict[str, str], job_title: str = "") -> List[Dict[str, Any]]:
        """Match multiple CVs to a job description"""
        try:
            # Process job description
            job_data = HRService.process_job_description(job_description, job_title)
            
            # Process each CV
            cv_data_list = []
            for cv_id, cv_text in cv_texts.items():
                cv_data = HRService.process_cv(cv_text, cv_id)
                cv_data_list.append(cv_data)
            
            # Calculate similarity for each CV
            results = []
            for cv_data in cv_data_list:
                similarity = HRService.calculate_similarity(job_data, cv_data)
                
                results.append({
                    "cv_id": cv_data["cv_id"],
                    "skills": cv_data["skills"],
                    "experience": cv_data["experience"],
                    "languages": cv_data["languages"],
                    "skills_similarity": similarity["skills_similarity"],
                    "experience_similarity": similarity["experience_similarity"],
                    "languages_similarity": similarity["languages_similarity"],
                    "weighted_similarity": similarity["weighted_similarity"]
                })
            
            # Sort results by weighted similarity
            results.sort(key=lambda x: x["weighted_similarity"], reverse=True)
            
            return results
        except Exception as e:
            logger.error(f"Error matching CVs to job: {str(e)}")
            raise