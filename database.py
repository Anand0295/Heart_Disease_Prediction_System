"""PostgreSQL prediction logging via SQLAlchemy."""

from datetime import datetime, timezone
import os
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://anand@localhost:5432/heart_db",
)

connect_args = {"connect_timeout": 2} if DATABASE_URL.startswith("postgresql") else {}
_DB_DRIVER_ERROR: str | None = None
engine = None
SessionLocal = None


def _build_engine():
    """Initialize SQLAlchemy engine, falling back between psycopg2 and psycopg v3 drivers."""
    urls = [DATABASE_URL]
    if DATABASE_URL.startswith("postgresql://"):
        urls.append(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))
        urls.append(DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1))

    last_exc: Exception | None = None
    for url in urls:
        try:
            return create_engine(url, pool_pre_ping=True, connect_args=connect_args)
        except Exception as exc:
            last_exc = exc
    raise last_exc or RuntimeError("Could not initialize database engine.")


try:
    engine = _build_engine()
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
except Exception as exc:
    _DB_DRIVER_ERROR = f"Unavailable ({exc.__class__.__name__})"

Base = declarative_base()


class PatientPrediction(Base):
    """Stores patient inputs, active model name, and risk prediction."""

    __tablename__ = "patient_predictions"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    model_name = Column(String(64), nullable=False)
    age = Column(Float, nullable=False)
    sex = Column(String(16), nullable=False)
    dataset = Column(String(32), nullable=False)
    cp = Column(String(32), nullable=False)
    trestbps = Column(Float, nullable=False)
    chol = Column(Float, nullable=False)
    fbs = Column(String(16), nullable=False)
    restecg = Column(String(32), nullable=False)
    thalch = Column(Float, nullable=False)
    exang = Column(String(16), nullable=False)
    oldpeak = Column(Float, nullable=False)
    slope = Column(String(32), nullable=False)
    ca = Column(Float, nullable=False)
    thal = Column(String(32), nullable=False)
    prediction = Column(Integer, nullable=False)
    probability = Column(Float, nullable=False)


def init_db() -> tuple[bool, str]:
    """Create database tables if needed (recreating if schema changed) and check connectivity."""
    if engine is None:
        return False, _DB_DRIVER_ERROR or "Unavailable"
    try:
        inspector = inspect(engine)
        table_name = PatientPrediction.__tablename__
        expected_cols = {col.name for col in PatientPrediction.__table__.columns}
        if inspector.has_table(table_name):
            existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
            if not expected_cols.issubset(existing_cols):
                PatientPrediction.__table__.drop(bind=engine)
        Base.metadata.create_all(bind=engine)
        return True, "Connected to PostgreSQL (`patient_predictions` ready)."
    except SQLAlchemyError as exc:
        return False, f"Unavailable ({exc.__class__.__name__})"


def check_db_status() -> tuple[bool, str]:
    """Check whether PostgreSQL is reachable."""
    if engine is None:
        return False, _DB_DRIVER_ERROR or "Unavailable"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "Connected"
    except SQLAlchemyError as exc:
        return False, f"Unavailable ({exc.__class__.__name__})"


def log_prediction(
    patient_data: dict[str, Any],
    model_name: str,
    prediction: int,
    probability: float,
) -> tuple[bool, str]:
    """Persist a prediction row to PostgreSQL."""
    if SessionLocal is None:
        return False, "PostgreSQL not configured in this environment."
    session = SessionLocal()
    try:
        row = PatientPrediction(
            model_name=str(model_name),
            age=float(patient_data["age"]),
            sex=str(patient_data["sex"]),
            dataset=str(patient_data["dataset"]),
            cp=str(patient_data["cp"]),
            trestbps=float(patient_data["trestbps"]),
            chol=float(patient_data["chol"]),
            fbs=str(patient_data["fbs"]),
            restecg=str(patient_data["restecg"]),
            thalch=float(patient_data["thalch"]),
            exang=str(patient_data["exang"]),
            oldpeak=float(patient_data["oldpeak"]),
            slope=str(patient_data["slope"]),
            ca=float(patient_data["ca"]),
            thal=str(patient_data["thal"]),
            prediction=int(prediction),
            probability=float(probability),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return True, f"Saved prediction #{row.id}"
    except SQLAlchemyError as exc:
        session.rollback()
        return False, f"Could not save prediction: {exc.__class__.__name__}"
    finally:
        session.close()


def get_recent_predictions(limit: int = 15) -> tuple[pd.DataFrame, str | None]:
    """Return recent predictions from PostgreSQL."""
    if SessionLocal is None:
        return pd.DataFrame(), _DB_DRIVER_ERROR or "PostgreSQL unavailable"
    session = SessionLocal()
    try:
        rows = (
            session.query(PatientPrediction)
            .order_by(PatientPrediction.created_at.desc(), PatientPrediction.id.desc())
            .limit(limit)
            .all()
        )
        if not rows:
            return pd.DataFrame(), None
        data = [
            {
                "id": r.id,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M UTC")
                if r.created_at
                else "",
                "model": r.model_name,
                "age": int(r.age),
                "sex": r.sex,
                "cp": r.cp,
                "trestbps": int(r.trestbps),
                "chol": int(r.chol),
                "prediction": "Elevated Risk" if r.prediction == 1 else "Low Risk",
                "probability": round(float(r.probability), 3),
            }
            for r in rows
        ]
        return pd.DataFrame(data), None
    except SQLAlchemyError as exc:
        return pd.DataFrame(), f"Database unavailable ({exc.__class__.__name__})"
    finally:
        session.close()
