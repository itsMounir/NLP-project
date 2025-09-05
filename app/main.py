from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from app.api import endpoints
from app.core.model_loader import ModelLoader

app = FastAPI(
    title="CV-Job Matching API",
    description="API for matching CVs with job descriptions using hybrid ML models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model loader at startup
@app.on_event("startup")
async def startup_event():
    ModelLoader.initialize()

# Include API routers
app.include_router(endpoints.router)

# Health check endpoint
@app.get("/health")
async def health_check():
    model_status = "loaded" if ModelLoader.is_initialized() else "not loaded"
    return {"status": "healthy", "model_status": model_status}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)