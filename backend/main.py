
import logging
import os

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.database import (
    DatabaseConfigurationError,
    check_database_connection,
    database_is_configured,
)
from backend.routes import analytics
from backend.routes import prediction


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(
    title="Cold Chain Logistics AI API",
    description="Backend for logistics monitoring and AI analytics",
    version="1.0.0"
)

configured_origins = os.getenv("CORS_ORIGINS")
allowed_origins = (
    [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
    if configured_origins
    else [
        "http://localhost:5176",
        "http://127.0.0.1:5176",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)

app.include_router(
    analytics.router,
    prefix="/shipments",
    tags=["Shipment Analytics"]
)
app.include_router(
    prediction.router,
    prefix="/shipments",
    tags=["Predictive Shipment Risk"],
)


@app.exception_handler(DatabaseConfigurationError)
async def database_configuration_error_handler(_, error):
    return JSONResponse(
        status_code=503,
        content={"detail": str(error)},
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(_, error):
    details = [
        {
            "loc": item["loc"],
            "msg": item["msg"],
            "type": item["type"],
        }
        for item in error.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": details},
    )


@app.get("/")
def home():
    return {"message": "Cold Chain Logistics API is running"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "database_configured": database_is_configured(),
    }

@app.get("/health/database")
def database_health():
    result = check_database_connection()
    if result["status"] != "success":
        return JSONResponse(status_code=503, content=result)
    return result

