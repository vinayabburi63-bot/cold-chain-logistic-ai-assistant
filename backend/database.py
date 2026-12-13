
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

# Load database configuration
required_vars = [
    "SQL_SERVER_USER",
    "SQL_SERVER_PASSWORD",
    "SQL_SERVER_HOST",
    "SQL_SERVER_DB",
]

missing_vars = [
    key for key in required_vars
    if not os.getenv(key)
]

if missing_vars:
    raise RuntimeError(
        f"Missing database environment variables: {missing_vars}"
    )

# Build SQL Server connection URL
connection_url = URL.create(
    "mssql+pyodbc",
    username=os.getenv("SQL_SERVER_USER"),
    password=os.getenv("SQL_SERVER_PASSWORD"),
    host=os.getenv("SQL_SERVER_HOST"),
    port=int(os.getenv("SQL_SERVER_PORT", "1433")),
    database=os.getenv("SQL_SERVER_DB"),
    query={
        "driver": "ODBC Driver 18 for SQL Server",
        "TrustServerCertificate": "yes",
    },
)

# Create database engine
engine = create_engine(
    connection_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_recycle=1800,
    pool_timeout=30,
    echo=False,
)

# Database health check
def check_database_connection():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {
            "status": "success",
            "message": "Database connected successfully",
        }

    except SQLAlchemyError as error:
        return {
            "status": "error",
            "message": str(error),
        }
