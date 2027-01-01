
import os
import logging
import re
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

LOGGER = logging.getLogger(__name__)
REQUIRED_VARS = [
    "SQL_SERVER_USER",
    "SQL_SERVER_PASSWORD",
    "SQL_SERVER_HOST",
    "SQL_SERVER_DB",
]


class DatabaseConfigurationError(RuntimeError):
    pass


def database_is_configured():
    return all(os.getenv(key) for key in REQUIRED_VARS)


def _create_engine():
    missing_vars = [key for key in REQUIRED_VARS if not os.getenv(key)]
    if missing_vars:
        raise DatabaseConfigurationError(
            "Database configuration is incomplete. Set: "
            + ", ".join(missing_vars)
        )

    try:
        port = int(os.getenv("SQL_SERVER_PORT", "1433"))
    except ValueError as error:
        raise DatabaseConfigurationError(
            "SQL_SERVER_PORT must be an integer between 1 and 65535."
        ) from error
    if not 1 <= port <= 65535:
        raise DatabaseConfigurationError(
            "SQL_SERVER_PORT must be an integer between 1 and 65535."
        )

    connection_url = URL.create(
        "mssql+pyodbc",
        username=os.getenv("SQL_SERVER_USER"),
        password=os.getenv("SQL_SERVER_PASSWORD"),
        host=os.getenv("SQL_SERVER_HOST"),
        port=port,
        database=os.getenv("SQL_SERVER_DB"),
        query={
            "driver": os.getenv(
                "SQL_SERVER_DRIVER", "ODBC Driver 18 for SQL Server"
            ),
            "TrustServerCertificate": os.getenv(
                "SQL_SERVER_TRUST_CERT", "no"
            ),
        },
    )
    return create_engine(
        connection_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_recycle=1800,
        pool_timeout=30,
        echo=False,
    )


def ensure_database_exists():
    database_name = os.getenv("SQL_SERVER_DB", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", database_name):
        raise DatabaseConfigurationError(
            "SQL_SERVER_DB must contain only letters, numbers, underscores, or hyphens."
        )

    engine_url = engine._get_engine().url
    master_engine = create_engine(engine_url.set(database="master"))
    try:
        with master_engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            database_id = connection.execute(
                text("SELECT DB_ID(:database_name)"),
                {"database_name": database_name},
            ).scalar_one_or_none()
            if database_id is None:
                allow_creation = os.getenv(
                    "CREATE_DATABASE_IF_MISSING", "false"
                ).lower() in {"1", "true", "yes"}
                if not allow_creation:
                    raise DatabaseConfigurationError(
                        f"Database {database_name} does not exist. Provision it or "
                        "set CREATE_DATABASE_IF_MISSING=true for local setup."
                    )
                connection.execute(text(f"CREATE DATABASE [{database_name}]"))
    finally:
        master_engine.dispose()


class LazyDatabaseEngine:
    """Create the SQL connection only when a database-backed endpoint is used."""

    def __init__(self):
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            self._engine = _create_engine()
        return self._engine

    def connect(self):
        return self._get_engine().connect()

    def begin(self):
        return self._get_engine().begin()

    def dispose(self):
        if self._engine is not None:
            self._engine.dispose()


engine = LazyDatabaseEngine()

def check_database_connection():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {
            "status": "success",
            "message": "Database connected successfully",
        }

    except DatabaseConfigurationError as error:
        return {
            "status": "not_configured",
            "message": str(error),
        }

    except SQLAlchemyError:
        LOGGER.exception("Database health check failed.")
        return {
            "status": "error",
            "message": "Database connection failed.",
        }
