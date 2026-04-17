# 파일 위치: 프로젝트 최상위 루트 (./Dockerfile)
# 역할: FastAPI 애플리케이션을 구동하기 위한 가상 OS 환경(이미지) 정의

# [1] 베이스 이미지 설정: 가볍고 효율적인 파이썬 3.10 슬림 버전 사용
FROM python:3.10-slim

# [2] 환경 변수 설정: 
# 파이썬 출력(print 등)이 버퍼링 없이 즉시 터미널 로그에 찍히도록 설정
ENV PYTHONUNBUFFERED=1

# [3] 시스템 패키지 설치: 
# OpenCV(cv2) 구동에 반드시 필요한 리눅스 그래픽 라이브러리(libgl1 등) 설치
# 설치 후 불필요한 캐시 파일은 삭제하여 이미지 용량 최적화
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# [4] 작업 디렉토리 설정: 컨테이너 내부의 /app 폴더를 기본 경로로 사용
WORKDIR /app

# [5] 라이브러리 설치: 
# requirements.txt를 먼저 복사하여 종속성 라이브러리들(torch, fastapi 등)을 설치
# --no-cache-dir 옵션으로 빌드 용량 최소화
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# [6] 소스 코드 복사: 현재 로컬의 모든 파일(. )을 컨테이너 내부(/app)로 복사
COPY . .

# [7] 서버 실행 명령:
# uvicorn을 사용하여 0.0.0.0(모든 네트워크 인터페이스) 대역으로 8000번 포트 개방
# --reload: 코드 수정 시 서버 자동 재시작 (개발 환경용)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]