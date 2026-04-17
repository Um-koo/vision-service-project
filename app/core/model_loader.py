"""
파일 위치: app/core/model_loader.py
역할: AI 모델(ResNet18) 로드 및 아키텍처 커스터마이징
기능: 사전 학습된 가중치 로드, 특징 추출 레이어 설정, 가중치 고정(Freeze)
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ModelLoader:
    """
    제조 공정의 미세한 결함을 찾기 위해 
    표준 ResNet18 모델을 특징 추출기로 변환하여 로드하는 클래스입니다.
    """
    def __init__(self):
        # 모델 식별 이름 (API 응답 등에 활용)
        self.model_name = "resnet18_anomaly_fine"
        self.model = None

    def load_model(self):
        """사전 학습된 가중치를 로드하고 특징 추출 경로를 재구성합니다."""
        
        # 1. ImageNet-1K 가중치가 포함된 기본 ResNet18 로드
        base_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        base_model.eval() # 추론 모드로 설정 (Batch Norm, Dropout 비활성화)

        # 2. 모델 레이어 재구성 (Feature Extractor 설정)
        # 미세한 흠집이나 질감을 더 잘 포착하기 위해 
        # 너무 추상화된 마지막 레이어(Layer 4)를 제외하고 Layer 3(14x14 해상도)까지만 사용합니다.
        self.model = nn.Sequential(
            base_model.conv1,    # 초기 특징 추출
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,   # 저수준 특징 (선, 색상)
            base_model.layer2,   # 중수준 특징 (패턴)
            base_model.layer3    # 고수준 특징 (복합 질감 및 형태)
        )
        
        # 3. 모델 가중치 고정
        # 학습을 하지 않고 '추론' 전용으로만 사용하므로 메모리와 연산 효율을 위해 모든 파라미터를 고정합니다.
        for param in self.model.parameters():
            param.requires_grad = False
            
        print(f"[*] 모델 최적화 완료: 세밀한 특징 추출 모드(Layer 3) 활성화")

# 싱글톤 패턴처럼 사용하기 위해 객체 미리 생성
model_loader = ModelLoader()