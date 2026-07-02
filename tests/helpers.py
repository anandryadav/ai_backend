from sqlalchemy import create_engine, text

INTEGRATION_DATABASE_URL = "postgresql+psycopg://rag:rag@localhost:5432/rag"


def postgres_available(database_url: str = INTEGRATION_DATABASE_URL) -> bool:
    try:
        engine = create_engine(database_url, pool_pre_ping=True)
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False
