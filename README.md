# CIFAR-10 이미지 분류 CNN 모델

## 소개

CIFAR-10 데이터셋을 이용하여 이미지를 분류하는 CNN 모델을 구현하고 학습하는 것을 목표로 한다.

## 모델 구조

본 과제에서는 두 개의 Convolution Layer를 사용하는 CNN 모델을 구현하였다.

모델 구조는 다음과 같다.

Input

→ Convolution

→ ReLU

→ Pooling

→ Convolution

→ ReLU

→ Pooling

→ Affine Layer

→ ReLU

→ Affine Layer

→ Softmax

Convolution Layer는 이미지의 특징을 추출하며, Pooling Layer는 특징을 압축하여 계산량을 줄이는 역할을 한다.

## 사용한 하이퍼파라미터

* Filter 개수 : 10, 15
* Filter 크기 : 3 × 3
* Padding : 0
* Stride : 1
* Hidden Layer 크기 : 100
* Output 크기 : 10
* Optimizer : Adam
* Learning Rate : 0.001
* Batch Size : 100
* Epoch : 20

## 학습 방법

주어진 CIFAR-10 데이터셋을 이용하여 모델을 학습하였다.

학습 과정에서는 Adam Optimizer를 사용하여 가중치를 갱신하였으며, Batch 단위로 데이터를 선택하여 반복 학습을 수행하였다.

학습이 완료된 후 모델 파라미터를 `trained_TLC.pkl` 파일로 저장하였다.

## 학습 결과

학습이 진행될수록 정확도가 점차 증가하는 것을 확인할 수 있었다.

초기에는 낮은 정확도를 보였으나 학습이 진행되면서 성능이 향상되었고, 최종적으로 약 60% 수준의 정확도를 달성하였다.

