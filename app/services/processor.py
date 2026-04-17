"""
파일 위치: app/services/processor.py
역할: 입력을 위한 이미지 데이터 전처리(Preprocessing) 수행
기능: 이미지 크기 조정, 텐서 변환, 정규화(Normalization)
"""

import torch
from torchvision import transforms

class VisionProcessor:
    """
    사용자로부터 전달받은 이미지를 AI 모델(ResNet18)이 학습했던 
    동일한 데이터 분포로 변환해주는 클래스입니다.
    """
    def __init__(self):
        # [1] 전처리 파이프라인 정의
        self.transform = transforms.Compose([
            # 1. 크기 조정: 모델의 입력 규격인 224x224로 리사이즈
            transforms.Resize((224, 224)),
            
            # 2. 텐서 변환: 0~255 사이의 픽셀 값을 0.0~1.0 사이의 텐서로 변환
            transforms.ToTensor(),
            
            # 3. 정규화: ImageNet 사전 학습 모델의 표준 평균(mean)과 표준편차(std) 적용
            # 이 과정을 거쳐야 모델이 이미지의 특징을 왜곡 없이 추출할 수 있습니다.
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def process(self, image):
        """
        PIL Image 객체를 받아 AI 모델 추론이 가능한 형태의 4차원 텐서로 변환합니다.
        
        Args:
            image (PIL.Image): 업로드된 원본 이미지 객체
            
        Returns:
            torch.Tensor: (1, 3, 224, 224) 형태의 가공된 텐서
        """
        # [2] 이미지 변환 및 배치(Batch) 차원 추가
        # 모델은 항상 '묶음(Batch)' 단위로 데이터를 받으므로, 
        # 단일 이미지 분석 시에도 unsqueeze(0)를 통해 (Batch_size=1) 차원을 추가해줍니다.
        input_tensor = self.transform(image).unsqueeze(0)
        
        return input_tensor