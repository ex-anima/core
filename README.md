# Ex Anima Core

Ex Anima Core는 C++ 프로그램에 내장하는 범용 행동 모방학습 라이브러리다. 자체 CPU 연산으로 단일 은닉층 ReLU MLP를 구성하고 오프라인 Behavioral Cloning을 수행한다.

## 모듈 책임

| 모듈 | 책임 |
| --- | --- |
| Neural Core | 모델 구조, 계층, 활성화 함수, 수치 연산과 순전파 |
| Training | 손실 함수, 역전파와 옵티마이저 |
| Inference | 학습 기능 없이 빌드할 수 있는 모델 로드 및 추론 |
| Imitation | 시연 데이터와 Behavioral Cloning |

호출자가 JSON으로 현재 관측 특성 순서와 단일 선택 출력 라벨을 정의한다. 학습은 Softmax 교차 엔트로피와 SGD를 사용한다. 모델 구조와 메타데이터는 `model.json`, 가중치와 편향은 `weights.bin`에 저장한다.

Core는 다른 Ex Anima 저장소나 게임 엔진과 독립적으로 빌드할 수 있다. Windows x64에서 v0.1.2 공개 소스의 학습 포함·추론 전용 빌드, 수치 미분 및 모델 저장·로드 테스트, 배포 모델과 손실 파일 재현을 확인했다. Adam과 전처리에서 과거 관측을 추가하는 방식은 후속 검토 범위다. [검증 결과](https://github.com/ex-anima/docs/blob/main/DEVELOPMENT_STATUS.md#구현-및-검증)

## 최소 학습·추론 실행

C++17과 CMake 3.20 이상이 필요하다. CMake는 SHA-256을 고정한 nlohmann/json 3.12.0을 사용한다. 동일한 공식 소스 묶음의 로컬 경로는 `EXANIMA_JSON_ARCHIVE`로 지정할 수 있다.

```powershell
cmake -S . -B build/full
cmake --build build/full --config Release
ctest --test-dir build/full -C Release --output-on-failure
cmake -S . -B build/inference -DEXANIMA_BUILD_TRAINING=OFF -DBUILD_TESTING=OFF
cmake --build build/inference --config Release
```

학습 명령 끝에 `--loss-history`를 추가하면 모델 폴더에 에폭별 손실을 `loss-history.json`으로 저장한다. [Core 손실 기록 형식](https://github.com/ex-anima/docs/blob/main/CORE_OFFLINE_BC.md#에폭별-학습-손실)

`exanima-train`은 현재 상태 벡터에서 하나의 행동을 예측하는 ReLU MLP를 SGD로 학습한다. `exanima-infer`는 JSON+Binary 모델을 로드해 관측별 인덱스, 라벨과 점수를 출력한다. 파라미터는 API에서 조회할 수 있다.

[C++ API와 모델 형식](https://github.com/ex-anima/docs/blob/main/CORE_OFFLINE_BC.md) · [통합 프로젝트 기획서 v0.2](https://github.com/ex-anima/docs/blob/main/PROJECT_PLAN.md)
