# test_run.py
import torch
from app.services.processor import VisionProcessor
from app.services.predictor import AnomalyPredictor

def quick_test():
    print("[*] 테스트 시작...")
    
    # 1. 엔진 초기화
    processor = VisionProcessor()
    predictor = AnomalyPredictor()
    
    # 2. 실제 데이터 경로 (아까 받은 Bottle 데이터 중 하나)
    test_img_path = "./sample_data/bottle/test/broken_large/000.png"
    
    try:
        # 3. 전처리 실행
        tensor = processor.process(test_img_path)
        print(f"[+] 전처리 완료: 텐서 크기 {tensor.shape}")
        
        # 4. 추론 실행 (Feature Extraction)
        features = predictor.predict(tensor)
        print(f"[+] 추론 완료: 특징 맵 크기 {features.shape}")
        print("\n[★] 오늘 작업 대성공! 모델이 데이터를 정상적으로 처리합니다.")
        
    except Exception as e:
        print(f"[!] 에러 발생: {e}")

if __name__ == "__main__":
    quick_test()
    