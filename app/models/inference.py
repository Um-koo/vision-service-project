"""
파일 위치: app/models/inference.py
역할: AI 추론 결과 저장을 위한 데이터베이스 테이블 스키마 정의 (ORM 모델)
기능: 파일명, 이상치 점수, 판정 결과, 이미지 경로 및 생성 시간 컬럼 정의
"""

from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime
from core.database import Base

class InferenceResult(Base):
    """
    비전 추론 결과를 저장하기 위한 테이블 구조 정의 클래스입니다.
    이 클래스는 SQLAlchemy를 통해 'inference_results' 테이블과 맵핑됩니다.
    """
    __tablename__ = "inference_results"

    # [1] 기본키: 각 이력을 고유하게 식별하기 위한 자동 증가 ID
    id = Column(Integer, primary_key=True, index=True)
    
    # [2] 파일 정보: 분석에 사용된 원본 파일명
    filename = Column(String, nullable=False)
    
    # [3] 분석 수치: AI 모델이 계산한 이상치 점수 (Anomaly Score)
    # 0에 가까울수록 정상, 점수가 높을수록 불량 가능성이 큼
    anomaly_score = Column(Float, nullable=False)
    
    # [4] 판정 결과: Threshold(임계값)를 기준으로 한 최종 판정 (예: 'normal' 또는 'anomaly')
    prediction = Column(String, nullable=False)
    
    # [5] 시각화 경로: 히트맵이 합성된 결과 이미지의 서버 내 저장 경로
    # 예: "/static/results/bottle_01.png"
    result_image_path = Column(String, nullable=True)
    
    # [6] 기록 시간: 데이터가 생성된 날짜와 시간 (기본값은 UTC 기준 현재 시간)
    # history 조회 시 정렬의 기준이 됩니다.
    created_at = Column(DateTime, default=datetime.utcnow)