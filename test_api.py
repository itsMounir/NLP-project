import requests
import os

# API endpoint
base_url = "http://localhost:8000"

# Test health check
def test_health():
    response = requests.get(f"{base_url}/health")
    print("Health Check:", response.json())
    return response.status_code == 200

# Test HR feature
def test_hr_feature():
    # Path to test CV files
    test_cv_dir = "test_data"  # Create this directory and add some test PDFs
    
    # Job description
    job_description = "We are looking for a Python developer with experience in FastAPI, machine learning, and NLP."
    job_title = "Senior Python Developer"
    
    # Prepare files for upload
    files = []
    for filename in os.listdir(test_cv_dir):
        if filename.endswith(".pdf"):
            file_path = os.path.join(test_cv_dir, filename)
            files.append(
                ('cv_files', (filename, open(file_path, 'rb'), 'application/pdf'))
            )
    
    # Make request
    response = requests.post(
        f"{base_url}/hr/match-cvs",
        data={
            "job_description": job_description,
            "job_title": job_title
        },
        files=files
    )
    
    # Close all file handles
    for _, (_, file_obj, _) in files:
        file_obj.close()
    
    print("HR Feature Test:", response.json())
    return response.status_code == 200

# Test User feature
def test_user_feature():
    # Path to test CV file
    test_cv_path = os.path.join("test_data", "test_cv.pdf")  # Add a test CV
    
    # Make request
    with open(test_cv_path, 'rb') as cv_file:
        response = requests.post(
            f"{base_url}/user/find-jobs",
            data={"top_k": 5},
            files={
                "cv_file": ("test_cv.pdf", cv_file, "application/pdf")
            }
        )
    
    print("User Feature Test:", response.json())
    return response.status_code == 200

if __name__ == "__main__":
    print("Starting API tests...\n")
    
    # Create test_data directory if it doesn't exist
    os.makedirs("test_data", exist_ok=True)
    
    # Run tests
    health_ok = test_health()
    print("\nHealth check passed:", health_ok)
    
    # Check if you have test PDFs before running these tests
    if os.path.exists(os.path.join("test_data", "test_cv.pdf")):
        hr_ok = test_hr_feature()
        user_ok = test_user_feature()
        print("\nHR feature test passed:", hr_ok)
        print("User feature test passed:", user_ok)
    else:
        print("\nSkipping feature tests - no test PDFs found in test_data directory")
        print("Please add test PDF files to the test_data directory")