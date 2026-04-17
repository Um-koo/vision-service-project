# Vision Anomaly Detection Service

FastAPI와 PyTorch(ResNet18)를 활용한 비지도 학습 기반의 제조 공정 불량 탐지 API 서비스입니다. 
본 프로젝트는 Docker 환경에서 신속한 배포와 추론 결과 시각화, 그리고 이력 관리를 지원합니다.

---

### System Architecture

본 시스템은 마이크로서비스 아키텍처의 기본 구조를 따르며 Docker 컨테이너로 격리되어 작동합니다.

[Client] ----> [FastAPI Server (Port: 8000)]
                     |
        +------------+------------+
        |                         |
  [AI Inference]            [PostgreSQL DB]
  (PyTorch/ResNet)         (History Storage)
        |
  [Result Images]
  (/static/results)

---

### Quick Start (Deployment)

별도의 환경 설정 없이 Docker만으로 즉시 구동 가능합니다.

```bash
# 1. 컨테이너 빌드 및 실행 (백그라운드 모드)
docker-compose up --build -d

# 2. API 문서 접속 및 테스트
# 주소: http://localhost:8000/docs

# 3. 서비스 중지 및 데이터 초기화
# docker-compose down -v
```

---

### Key Features

1. Real-time Inference (/predict)
- 이미지 업로드 시 Tensor 변환 및 특징 추출(Feature Extraction)을 수행합니다.
- Heatmap 시각화 기술을 적용하여 불량 의심 부위를 이미지 파일로 저장합니다.

2. History Management (/history)
- 모든 추론 결과(파일명, 점수, 판정결과, 시간)를 DB에 기록합니다.

3. Visual Inspection
- 웹 브라우저를 통해 /static/results/파일명.png 경로에서 분석 결과 이미지를 즉시 확인할 수 있습니다.

---

### Performance Analysis and Engineering Insights

1. 기술적 분석 결과
- 사용 데이터셋: MVTec AD - Bottle (유리병 불량 탐지)
- 주요 현상: 정상 이미지와 미세 결함 이미지의 Score 대역이 4.8~4.9 내외에서 유사하게 측정됨.
- 원인 분석: 
  - 반사광 노이즈: 유리 특유의 Specular Highlight(빛 반사)가 모델에게 강력한 이상치(Anomaly) 신호로 오인됨.
  - 해상도 한계: ResNet18의 최하단 레이어는 매우 추상화된 정보를 다루므로 미세한 균열 정보가 손실될 가능성이 있음.

2. 향후 개선 방향
- Local Feature Matching: 단순 특징 추출을 넘어 PatchCore와 같이 정상 특징의 분포를 메모리에 저장하는 방식 도입 고려.
- Layer Fusion: Low-level 레이어(Texture 중심)와 High-level 레이어(Shape 중심)의 정보를 결합하여 정밀도 향상.

---

### Project Structure

```text
.
|-- app
|   |-- core          # 모델 로딩 및 DB 연결 설정
|   |-- models        # SQLAlchemy DB 스키마 정의
|   |-- services      # 전처리(Processor) 및 추론(Predictor) 로직
|   |-- static        # 분석 결과 이미지 저장 경로
|   `-- main.py       # API 라우팅 및 Static 마운트 설정
|-- docker-compose.yml
`-- requirements.txt
```