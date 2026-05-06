import os
from dotenv import load_dotenv
from urllib.parse import quote

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy.orm import declarative_base
from contextlib import asynccontextmanager

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------
load_dotenv()

DB_USER = os.getenv("DB_USER", "smartrecon")
DB_PASS = quote(os.getenv("DB_PASS", "smartrecon"))
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_DATABASE = os.getenv("DB_DATABASE", "smartrecon")

DATABASE_URL = (
    f"postgresql+asyncpg://{DB_USER}:{DB_PASS}"
    f"@{DB_HOST}:{DB_PORT}/{DB_DATABASE}"
)

# --------------------------------------------------
# 2. SQLAlchemy Base
# --------------------------------------------------
Base = declarative_base()

# --------------------------------------------------
# 3. Async Engine (ONE per app)
# --------------------------------------------------
engine = create_async_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=5,
    pool_timeout=30,
    pool_recycle=3600,
    echo=False,
)

# --------------------------------------------------
# 4. Async Session Factory
# --------------------------------------------------
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# --------------------------------------------------
# 5. FastAPI dependency
# --------------------------------------------------
async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

# --------------------------------------------------
# 6. Context manager (non-FastAPI usage)
# --------------------------------------------------
@asynccontextmanager
async def get_db_context():
    async with AsyncSessionLocal() as session:
        yield session
