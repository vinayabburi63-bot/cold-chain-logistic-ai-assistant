
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.database import check_database_connection
from backend.routes import analytics

app = FastAPI(
    title="Cold Chain Logistics AI API",
    description="Backend for logistics monitoring and AI analytics",
    version="1.0.0"
)

# Allow React frontend to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5176",
        "http://127.0.0.1:5176",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    analytics.router,
    prefix="/shipments",
    tags=["Shipment Analytics"]
)

@app.get("/")
def home():
    return {"message": "Cold Chain Logistics API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/health/database")
def database_health():
    return check_database_connection()

