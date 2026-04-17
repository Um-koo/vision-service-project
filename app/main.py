"""
파일 위치: app/main.py
역할: FastAPI 웹 서버의 메인 진입점. 
기능: API 경로 정의(Routing), 데이터베이스 초기화, 모델 로딩 스케줄링, 정적 파일 서빙 설정.
"""

import os
import sys
import io
from PIL import Image

# [1] 경로 설정
# 현재 파일(main.py)이 위치한 경로를 시스템 경로에 추가하여 
# 내부 패키지(core, models, services)를 어디서든 참조할 수 있게 합니다.
current_path = os.path.dirname(os.path.abspath(__file__))
if current_path not in sys.path:
    sys.path.insert(0, current_path)

from fastapi import FastAPI, Depends, UploadFile, File
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from sqlalchemy.orm import Session
from sqlalchemy import desc

# [2] 프로젝트 내부 모듈 임포트
from core.model_loader import model_loader
from core.database import engine, Base, get_db
from models.inference import InferenceResult
from services.processor import VisionProcessor
from services.predictor import AnomalyPredictor

# [3] 공용 서비스 클래스 객체 생성 (싱글톤처럼 활용)
processor = VisionProcessor()  # 이미지 전처리 담당
predictor = AnomalyPredictor()  # AI 추론 및 결과 시각화 담당

# [4] Lifespan (앱 생명주기) 관리
# 서버가 시작될 때와 종료될 때 실행할 로직을 정의합니다.
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시: DB 테이블이 없으면 자동 생성
    print("[*] 데이터베이스 테이블 확인 및 생성 중...")
    Base.metadata.create_all(bind=engine)
    
    # 서버 시작 시: AI 모델을 메모리에 로드 (추론 속도 최적화)
    print(f"[*] 모델 로딩 시작: {model_loader.model_name}...")
    model_loader.load_model()
    
    yield  # 서버가 가동 중인 상태
    
    # 서버 종료 시: 정리 작업 (필요 시 작성)
    print("[*] 서버 종료 중...")

# [5] FastAPI 앱 객체 초기화
app = FastAPI(
    title="Vision AI Anomaly Detection API",
    description="제조 공정 불량 탐지를 위한 실시간 이미지 분석 서버",
    version="1.0.0",
    lifespan=lifespan
)

# [6] 정적 파일(Static Files) 서빙 설정
# 분석 결과(히트맵 이미지)를 웹 브라우저에서 직접 URL로 확인할 수 있게 합니다.
# 예: http://localhost:8000/static/results/test.png
static_path = os.path.join(current_path, "static")
if not os.path.exists(static_path):
    os.makedirs(static_path, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_path), name="static")

# [7] API 엔드포인트 정의

@app.get("/", tags=["Health Check"])
def read_root():
    """서버 가동 상태 확인용 루트 경로"""
    return {
        "status": "ok", 
        "message": "Vision Service API가 정상 작동 중입니다.",
        "model": model_loader.model_name
    }

@app.get("/history", tags=["Inference"])
def get_history(limit: int = 20, db: Session = Depends(get_db)):
    """
    최근 수행된 AI 추론 이력을 최신순으로 가져옵니다.
    - limit: 조회할 최근 기록 개수 (기본 20개)
    """
    results = db.query(InferenceResult).order_by(desc(InferenceResult.created_at)).limit(limit).all()
    return {
        "status": "success",
        "count": len(results),
        "data": results
    }

@app.post("/predict", tags=["Inference"])
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    이미지 업로드 분석 API
    과정: 이미지 수신 -> 전처리 -> AI 추론 및 히트맵 생성 -> DB 결과 저장 -> 최종 리턴
    """
    try:
        # 1. 파일 데이터 읽기 및 이미지 객체 변환
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # 2. 전처리 (모델 입력 규격에 맞게 변환)
        input_tensor = processor.process(image)
        
        # 3. AI 추론 및 결과 시각화
        # score: 불량 점수, prediction: 판정 결과, save_path: 히트맵 이미지 저장 경로
        score, prediction, save_path = predictor.predict(
            model_loader.model, 
            input_tensor, 
            image, 
            file.filename
        )
        
        # 4. 분석 결과를 데이터베이스에 기록
        new_result = InferenceResult(
            filename=file.filename,
            anomaly_score=round(float(score), 4),
            prediction=prediction,
            result_image_path=f"/static/results/{file.filename}"
        )
        
        db.add(new_result)
        db.commit()      # DB 반영
        db.refresh(new_result) # 저장된 ID 값 등을 확인하기 위해 새로고침
        
        return {
            "status": "success",
            "data": {
                "id": new_result.id,
                "filename": new_result.filename,
                "prediction": new_result.prediction,
                "score": new_result.anomaly_score,
                "result_image_path": new_result.result_image_path
            }
        }
        
    except Exception as e:
        # 에러 발생 시 로그 출력 및 클라이언트에게 에러 메시지 전달
        print(f"!!! 추론 중 에러 발생: {e}")
        return {"status": "error", "message": str(e)}