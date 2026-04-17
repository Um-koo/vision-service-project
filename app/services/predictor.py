"""
파일 위치: app/services/predictor.py
역할: AI 모델의 출력을 해석하여 불량 여부 판정 및 시각화 수행
기능: 이상치 맵(Anomaly Map) 생성, 통계적 점수 산출, 히트맵 합성 이미지 저장
"""

import torch
import numpy as np
import cv2
import os

class AnomalyPredictor:
    """
    AI 모델의 피처 맵을 분석하여 최종 불량 판정을 내리고
    사용자가 육안으로 확인할 수 있는 히트맵 이미지를 생성하는 클래스입니다.
    """
    def __init__(self):
        # [1] 임계값(Threshold) 설정: 이 점수보다 높으면 불량(anomaly)으로 판단
        # 테스트 결과에 따라 유동적으로 조정 가능합니다.
        self.threshold = 4.0 
        
        # [2] 결과 이미지 저장 경로 설정
        self.result_dir = "/app/app/static/results"
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir, exist_ok=True)

    def predict(self, model, image_tensor, original_image, filename):
        """
        AI 추론을 수행하고 결과 시각화 파일을 저장합니다.
        
        Args:
            model: core.model_loader에서 로드된 AI 모델
            image_tensor: processor에서 전처리된 텐서 데이터
            original_image: 원본 PIL 이미지 (합성용)
            filename: 저장 시 사용할 파일명
        """
        with torch.no_grad():
            # 1. 모델 피처 추출: ResNet18 중간 단계의 특징 맵을 가져옴
            features = model(image_tensor)
            
            # 2. Anomaly Map 생성
            # 특징 벡터의 강도를 계산하기 위해 L2 Norm(유클리드 거리) 방식을 사용합니다.
            # 이 방식은 미세한 텍스트 변화를 훨씬 예민하게 잡아냅니다.
            amap = torch.norm(features, p=2, dim=1).squeeze().detach().cpu().numpy()
            
            # 가우시안 블러(Gaussian Blur) 적용: 
            # 미세한 노이즈를 억제하여 실제 결함 부위의 경계를 부드럽고 뚜렷하게 도드라지게 합니다.
            amap = cv2.GaussianBlur(amap, (3, 3), 0)
            
            # 3. Score 계산 (상위 5% Percentile 방식)
            # 이미지 전체 평균이 아닌, 가장 이상치가 높은 상위 5% 구역의 평균 강도를 측정합니다.
            # 이는 결함 부위가 아주 작더라도 전체 점수에 반영되도록 하기 위함입니다.
            score = float(np.percentile(amap, 95))
            
            # 4. 최종 판정
            prediction = "anomaly" if score > self.threshold else "normal"
            
            # 5. 시각화 데이터 정규화 (0~255 스케일링)
            amap_min, amap_max = amap.min(), amap.max()
            amap_norm = (amap - amap_min) / (amap_max - amap_min + 1e-8)
            amap_uint8 = np.ascontiguousarray((amap_norm * 255).astype(np.uint8))
            
            # 6. Heatmap 생성
            # JET 컬러맵을 적용하여 값이 높은 곳(불량 의심)을 빨간색으로 표현합니다.
            heatmap = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
            heatmap = cv2.resize(heatmap, (224, 224))
            
            # 7. 원본 이미지와 히트맵 합성 (Overlay)
            # 원본 이미지를 224x224로 리사이즈한 뒤, 히트맵과 5:5 비율로 섞어 투명하게 겹칩니다.
            original_resized = original_image.resize((224, 224))
            original_cv = cv2.cvtColor(np.array(original_resized), cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(original_cv, 0.5, heatmap, 0.5, 0)
            
            # 8. 결과 파일 저장
            save_path = os.path.join(self.result_dir, filename)
            cv2.imwrite(save_path, overlay)
            
            return score, prediction, save_path