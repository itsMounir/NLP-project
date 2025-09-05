import os
import pickle
import faiss
import numpy as np
import pandas as pd
import argparse
from sentence_transformers import SentenceTransformer
from cv_job_matcher import CVJobMatcher

def export_models(model_dir="models", load_existing=False):
    """Export trained models and indices"""
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Initialize the matcher
    print("Initializing CV-Job matcher...")
    matcher = CVJobMatcher(model_name='all-MiniLM-L6-v2')
    
    if load_existing:
        # Try to load existing models from app/models
        print("Loading existing models from app/models...")
        if matcher.load_pretrained_models("app/models"):
            print("Successfully loaded existing models")
            
            # Save models to the specified directory
            print(f"Saving models to {model_dir}...")
            
            # Save hybrid model
            with open(os.path.join(model_dir, "hybrid_model.pkl"), "wb") as f:
                pickle.dump(matcher.best_model, f)
            
            # Save scaler
            with open(os.path.join(model_dir, "scaler.pkl"), "wb") as f:
                pickle.dump(matcher.scaler, f)
            
            # Create metadata if not available
            metadata = {
                "model_version": "1.0.0",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dimension": matcher.embedding_dim,
                "training_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                "threshold": 0.7,
                "weights": {
                    "skills": 0.4,
                    "experience": 0.4,
                    "languages": 0.2
                }
            }
            
            # Save metadata
            with open(os.path.join(model_dir, "metadata.pkl"), "wb") as f:
                pickle.dump(metadata, f)
            
            # Save FAISS indices
            if matcher.skills_index:
                faiss.write_index(matcher.skills_index, os.path.join(model_dir, "skills_index.faiss"))
            if matcher.experience_index:
                faiss.write_index(matcher.experience_index, os.path.join(model_dir, "experience_index.faiss"))
            if matcher.languages_index:
                faiss.write_index(matcher.languages_index, os.path.join(model_dir, "languages_index.faiss"))
            
            print(f"Models exported to {model_dir}")
            return
        else:
            print("Failed to load existing models, falling back to training new models")
    
    # Original training code follows...
    print("Loading datasets...")
    # Load datasets
    job_df = pd.read_csv('datasets/job_desc_skill.csv')
    
    # Rest of the original function...

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Export CV-Job matching models')
    parser.add_argument('--load-existing', action='store_true', help='Load existing models from app/models')
    parser.add_argument('--model-dir', type=str, default='models', help='Directory to save models')
    args = parser.parse_args()
    
    export_models(model_dir=args.model_dir, load_existing=args.load_existing)