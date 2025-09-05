import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import Dict, Any, Optional
import logging
from catboost import CatBoostClassifier
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    _initialized = False
    model_path = "app/models"
    
    # Model components
    sentence_transformer = None
    hybrid_model = None
    scaler = None
    skills_index = None
    experience_index = None
    languages_index = None
    metadata = None
    
    @classmethod
    def initialize(cls, model_path: str = "app/models"):  # Changed default path to app/models
        """Initialize the model loader and load all required models"""
        if cls._initialized:
            return
            
        cls.model_path = model_path
        try:
            # Load sentence transformer model
            logger.info("Loading SentenceTransformer model...")
            cls.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Load hybrid ML model - try both .joblib and .pkl extensions
            logger.info("Loading hybrid ML model...")
            model_file = os.path.join(model_path, "best_model.joblib")
            hybrid_model_pkl = os.path.join(model_path, "hybrid_model.pkl")
            
            if os.path.exists(model_file):
                logger.info(f"Loading model from {model_file}")
                cls.hybrid_model = joblib.load(model_file)
            elif os.path.exists(hybrid_model_pkl):
                logger.info(f"Loading model from {hybrid_model_pkl}")
                with open(hybrid_model_pkl, 'rb') as f:
                    cls.hybrid_model = pickle.load(f)
            else:
                logger.warning(f"Hybrid model file not found at {model_file} or {hybrid_model_pkl}")
            
            # Load scaler - try both .joblib and .pkl extensions
            logger.info("Loading feature scaler...")
            scaler_file = os.path.join(model_path, "scaler.joblib")
            scaler_pkl = os.path.join(model_path, "scaler.pkl")
            
            if os.path.exists(scaler_file):
                logger.info(f"Loading scaler from {scaler_file}")
                cls.scaler = joblib.load(scaler_file)
            elif os.path.exists(scaler_pkl):
                logger.info(f"Loading scaler from {scaler_pkl}")
                with open(scaler_pkl, 'rb') as f:
                    cls.scaler = pickle.load(f)
            else:
                logger.warning(f"Scaler file not found at {scaler_file} or {scaler_pkl}")
            
            # Load FAISS indices
            logger.info("Loading FAISS indices...")
            cls.skills_index = cls._load_faiss_index("skills_index.faiss")
            cls.experience_index = cls._load_faiss_index("experience_index.faiss")
            cls.languages_index = cls._load_faiss_index("languages_index.faiss")
            
            # Load metadata - try both .joblib and .pkl extensions
            logger.info("Loading metadata...")
            metadata_file = os.path.join(model_path, "metadata.joblib")
            metadata_pkl = os.path.join(model_path, "metadata.pkl")
            
            if os.path.exists(metadata_file):
                logger.info(f"Loading metadata from {metadata_file}")
                cls.metadata = joblib.load(metadata_file)
            elif os.path.exists(metadata_pkl):
                logger.info(f"Loading metadata from {metadata_pkl}")
                with open(metadata_pkl, 'rb') as f:
                    cls.metadata = pickle.load(f)
            else:
                logger.warning(f"Metadata file not found at {metadata_file} or {metadata_pkl}")
                
            cls._initialized = True
            logger.info("Model loading completed successfully")
            
        except Exception as e:
            logger.error(f"Error initializing models: {str(e)}")
            raise
    
    @classmethod
    def _load_faiss_index(cls, index_name: str) -> Optional[faiss.Index]:
        """Load a FAISS index from file"""
        index_path = os.path.join(cls.model_path, index_name)
        if os.path.exists(index_path):
            try:
                return faiss.read_index(index_path)
            except Exception as e:
                logger.error(f"Error loading FAISS index {index_name}: {str(e)}")
                return None
        else:
            logger.warning(f"FAISS index file not found at {index_path}")
            return None
    
    @classmethod
    def get_sentence_transformer(cls):
        """Get the sentence transformer model"""
        if not cls._initialized:
            cls.initialize()
        return cls.sentence_transformer
    
    @classmethod
    def get_hybrid_model(cls):
        """Get the trained hybrid ML model"""
        if not cls._initialized:
            cls.initialize()
        return cls.hybrid_model
    
    @classmethod
    def get_scaler(cls):
        """Get the feature scaler"""
        if not cls._initialized:
            cls.initialize()
        return cls.scaler
    
    @classmethod
    def get_faiss_indices(cls):
        """Get all FAISS indices"""
        if not cls._initialized:
            cls.initialize()
        return {
            "skills": cls.skills_index,
            "experience": cls.experience_index,
            "languages": cls.languages_index
        }
    
    @classmethod
    def get_metadata(cls):
        """Get model metadata"""
        if not cls._initialized:
            cls.initialize()
        return cls.metadata
    
    @classmethod
    def is_initialized(cls):
        """Check if models are initialized"""
        return cls._initialized