import os
import tempfile
from typing import List, Dict, Any, BinaryIO
import pdfplumber
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_file: BinaryIO) -> str:
    """Extract text from a PDF file"""
    try:
        # Create a temporary file to save the uploaded PDF
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(pdf_file.read())
            temp_path = temp_file.name
        
        # Extract text from the PDF
        text = ""
        with pdfplumber.open(temp_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        
        # Clean up the temporary file
        os.unlink(temp_path)
        
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise

def process_multiple_pdfs(pdf_files: List[BinaryIO]) -> Dict[str, str]:
    """Process multiple PDF files and extract text"""
    results = {}
    for i, pdf_file in enumerate(pdf_files):
        try:
            file_id = f"cv_{i+1}"
            text = extract_text_from_pdf(pdf_file)
            results[file_id] = text
        except Exception as e:
            logger.error(f"Error processing PDF file {i+1}: {str(e)}")
            results[f"cv_{i+1}_error"] = str(e)
    
    return results