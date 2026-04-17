"""
파일 위치: app/core/database.py
역할: 데이터베이스(PostgreSQL) 연결 설정 및 세션 관리
기능: 엔진 생성, ORM 베이스 클래스 정의, 의존성 주입용 DB 세션 제공
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# [1] 데이터베이스 접속 URL 설정
# 구조: postgresql://[사용자]:[비밀번호]@[서비스명]:[포트]/[DB이름]
# docker-compose.yml의 db 서비스 설정(POSTGRES_USER, PASSWORD 등)과 반드시 일치해야 합니다.
SQLALCHEMY_DATABASE_URL = "postgresql://user:password@db:5432/vision_history"

# [2] SQLAlchemy 엔진 생성
# 실제 데이터베이스에 접속하는 물리적인 연결 통로입니다.
engine = create_engine(SQLALCHEMY_DATABASE_URL)

# [3] 세션 로컬 클래스 생성
# 데이터베이스와의 개별적인 작업 단위(Transaction)를 관리하는 세션을 생성합니다.
# autocommit=False: 명시적으로 db.commit()을 호출할 때만 데이터가 저장되도록 설정합니다.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# [4] 모델 생성을 위한 기본 클래스 (Base)
# 모든 DB 테이블 모델 클래스가 상속받아야 하는 클래스입니다.
Base = declarative_base()

# [5] DB 세션 의존성 주입 함수
# 각 API 요청이 시작될 때 세션을 생성하고, 요청이 끝나면 세션을 안전하게 닫습니다.
def get_db():
    """
    FastAPI의 Depends를 통해 세션을 주입받을 때 사용합니다.
    사용 후 finally를 통해 반드시 DB 연결을 해제합니다.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()