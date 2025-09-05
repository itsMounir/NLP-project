import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer, util
import re
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier, Pool
import pickle
import joblib

# Helper functions for text processing
def find_section_positions(text, section_aliases):
    positions = {}
    for section, aliases in section_aliases.items():
        for alias in aliases:
            pattern = re.compile(f"\\b{re.escape(alias)}\\b", re.IGNORECASE)
            matches = pattern.finditer(text)
            for match in matches:
                positions[match.start()] = section
    return positions

def extract_section_by_aliases(text, section_aliases, section_positions):
    # Find all occurrences of section headers
    section_starts = []
    for alias in section_aliases:
        pattern = re.compile(f"\\b{re.escape(alias)}\\b", re.IGNORECASE)
        matches = pattern.finditer(text)
        for match in matches:
            section_starts.append(match.start())
    
    if not section_starts:
        return ""
    
    # Find the start of the next section after our target section
    section_start = min(section_starts)
    next_section_start = float('inf')
    
    for pos in sorted(section_positions.keys()):
        if pos > section_start:
            next_section_start = pos
            break
    
    # Extract the section content
    if next_section_start < float('inf'):
        section_content = text[section_start:next_section_start].strip()
    else:
        section_content = text[section_start:].strip()
    
    return section_content

def clean_language_text(text):
    if not text:
        return "english"
    return text

def extract_languages_from_text(text):
    common_languages = ["english", "french", "spanish", "german", "chinese", "japanese", 
                       "arabic", "russian", "portuguese", "italian"]
    found_languages = []
    
    for lang in common_languages:
        if re.search(f"\\b{lang}\\b", text.lower()):
            found_languages.append(lang)
    
    return ", ".join(found_languages) if found_languages else "english"

def parse_job_description_sections(job_description):
    sections = {
        'Experience': ""
    }
    
    # Simple pattern matching for experience section
    experience_patterns = ["experience:", "experience required:", "years of experience"]
    for pattern in experience_patterns:
        match = re.search(f"{pattern}.*?\\n\\n", job_description.lower(), re.DOTALL | re.IGNORECASE)
        if match:
            sections['Experience'] = match.group(0)
            break
    
    return sections

# Define section aliases
SKILLS_ALIASES = ["skills", "technical skills", "core competencies", "competencies"]
EXPERIENCE_ALIASES = ["experience", "work experience", "professional experience", "employment history"]
LANGUAGE_ALIASES = ["languages", "language proficiency", "language skills"]
ALL_HEADING_ALIASES = {
    "skills": SKILLS_ALIASES,
    "experience": EXPERIENCE_ALIASES,
    "languages": LANGUAGE_ALIASES
}

class CVJobMatcher:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # Initialize separate FAISS indices for different sections
        self.skills_index = None
        self.experience_index = None
        self.languages_index = None
        
        # Store original texts for reference
        self.skills_texts = []
        self.experience_texts = []
        self.languages_texts = []
        
        # Model components
        self.best_model = None
        self.scaler = None
    
    def parse_cv_sections(self, cv_text):
        extracted_data = {}
        
        section_positions = find_section_positions(cv_text, ALL_HEADING_ALIASES)
        
        extracted_data['skills'] = extract_section_by_aliases(cv_text, SKILLS_ALIASES, section_positions)
        extracted_data['experience'] = extract_section_by_aliases(cv_text, EXPERIENCE_ALIASES, section_positions)
        
        raw_language_section = extract_section_by_aliases(cv_text, LANGUAGE_ALIASES, section_positions)
        extracted_data['languages'] = clean_language_text(raw_language_section)
        
        if not extracted_data['skills']:
            extracted_data['skills'] = cv_text
        if not extracted_data['experience']:
            extracted_data['experience'] = cv_text
        if not extracted_data['languages']:
            extracted_data['languages'] = 'english'
        
        return extracted_data
    
    def build_indices(self, cv_df):
        # Initialize empty lists to store section texts and embeddings
        skills_texts = []
        experience_texts = []
        languages_texts = []
        
        skills_embeddings = []
        experience_embeddings = []
        languages_embeddings = []
        
        # Process each CV
        for _, row in cv_df.iterrows():
            cv_id = row['id']
            cv_text = row['text']
            
            # Parse CV into sections
            sections = self.parse_cv_sections(cv_text)
            
            # Store texts
            skills_texts.append((cv_id, sections['skills']))
            experience_texts.append((cv_id, sections['experience']))
            languages_texts.append((cv_id, sections['languages']))
            
            # Generate embeddings
            if sections['skills']:
                skills_embeddings.append(self.model.encode(sections['skills']))
            else:
                skills_embeddings.append(np.zeros(self.embedding_dim))
            
            if sections['experience']:
                experience_embeddings.append(self.model.encode(sections['experience']))
            else:
                experience_embeddings.append(np.zeros(self.embedding_dim))
            
            if sections['languages']:
                languages_embeddings.append(self.model.encode(sections['languages']))
            else:
                languages_embeddings.append(np.zeros(self.embedding_dim))
        
        # Convert to numpy arrays
        skills_embeddings = np.array(skills_embeddings).astype('float32')
        experience_embeddings = np.array(experience_embeddings).astype('float32')
        languages_embeddings = np.array(languages_embeddings).astype('float32')
        
        # Store original texts
        self.skills_texts = skills_texts
        self.experience_texts = experience_texts
        self.languages_texts = languages_texts
        
        # Build FAISS indices
        self.skills_index = faiss.IndexFlatIP(self.embedding_dim)
        self.skills_index.add(skills_embeddings)
        
        self.experience_index = faiss.IndexFlatIP(self.embedding_dim)
        self.experience_index.add(experience_embeddings)
        
        self.languages_index = faiss.IndexFlatIP(self.embedding_dim)
        self.languages_index.add(languages_embeddings)
        
        print(f"Built FAISS indices with {len(skills_texts)} CVs")
    
    def extract_languages_from_text(self, text):
        return extract_languages_from_text(text)
    
    def prepare_features(self, dataset):
        # Extract numerical features
        X_numerical = dataset[['skills_similarity', 'experience_similarity', 'languages_similarity']].values
        
        # Extract text features (job title, required skills)
        job_titles = dataset['job_title'].tolist()
        required_skills = dataset['required_skills'].tolist()
        
        # Generate embeddings for text features
        job_title_embeddings = np.array([self.model.encode(title) for title in job_titles])
        required_skills_embeddings = np.array([self.model.encode(skills) for skills in required_skills])
        
        # Combine all features
        X = np.hstack([X_numerical, job_title_embeddings, required_skills_embeddings])
        y = dataset['label'].values
        
        return X, y
    
    def train_hybrid_model(self, dataset, test_size=0.2, handle_imbalance=True):
        # Prepare features and labels
        X, y = self.prepare_features(dataset)
        
        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
        
        # Handle class imbalance if needed
        if handle_imbalance:
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"Applied SMOTE: Training data shape after resampling: {X_train.shape}")
        
        # Scale numerical features
        scaler = MinMaxScaler()
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        # Only scale the first 3 columns (numerical features)
        X_train_scaled[:, :3] = scaler.fit_transform(X_train[:, :3])
        X_test_scaled[:, :3] = scaler.transform(X_test[:, :3])
        
        # Train CatBoost model
        cat_model = CatBoostClassifier(
            iterations=50,
            depth=2,
            learning_rate=0.1,
            loss_function='Logloss',
            verbose=0,
            random_seed=42,
            eval_metric='Logloss'
        )
        
        # Create pools for training
        train_pool = Pool(X_train_scaled, y_train)
        test_pool = Pool(X_test_scaled, y_test)
        
        # Train the model
        cat_model.fit(
            train_pool,
            eval_set=test_pool,
            use_best_model=True,
            early_stopping_rounds=10,
        )
        
        # Save model and scaler
        self.best_model = cat_model
        self.scaler = scaler
        
        return {
            'model': cat_model,
            'scaler': scaler
        }

    def load_pretrained_models(self, model_dir="app/models"):
        """Load pre-trained models and indices from the specified directory"""
        try:
            # Load hybrid model
            hybrid_model_path = os.path.join(model_dir, "hybrid_model.pkl")
            if not os.path.exists(hybrid_model_path):
                hybrid_model_path = os.path.join(model_dir, "best_model.joblib")
                
            if os.path.exists(hybrid_model_path):
                print(f"Loading hybrid model from {hybrid_model_path}")
                if hybrid_model_path.endswith('.pkl'):
                    with open(hybrid_model_path, 'rb') as f:
                        self.best_model = pickle.load(f)
                else:
                    self.best_model = joblib.load(hybrid_model_path)
            else:
                print(f"Hybrid model not found at {hybrid_model_path}")
                
            # Load scaler
            scaler_path = os.path.join(model_dir, "scaler.pkl")
            if not os.path.exists(scaler_path):
                scaler_path = os.path.join(model_dir, "scaler.joblib")
                
            if os.path.exists(scaler_path):
                print(f"Loading scaler from {scaler_path}")
                if scaler_path.endswith('.pkl'):
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f)
                else:
                    self.scaler = joblib.load(scaler_path)
            else:
                print(f"Scaler not found at {scaler_path}")
            
            # Load FAISS indices
            skills_index_path = os.path.join(model_dir, "skills_index.faiss")
            if os.path.exists(skills_index_path):
                print(f"Loading skills index from {skills_index_path}")
                self.skills_index = faiss.read_index(skills_index_path)
            
            experience_index_path = os.path.join(model_dir, "experience_index.faiss")
            if os.path.exists(experience_index_path):
                print(f"Loading experience index from {experience_index_path}")
                self.experience_index = faiss.read_index(experience_index_path)
            
            languages_index_path = os.path.join(model_dir, "languages_index.faiss")
            if os.path.exists(languages_index_path):
                print(f"Loading languages index from {languages_index_path}")
                self.languages_index = faiss.read_index(languages_index_path)
                
            print("Pre-trained models loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading pre-trained models: {str(e)}")
            return False