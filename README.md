# NEON 안무 동작 분류 모델

MediaPipe 3D 골격(33개 관절 × x·y·z)으로 A2O LITE 〈NEON〉 하이라이트의 연속된 다섯 동작(`action_1`~`action_5`)을 프레임 단위로 분류하는 **1D CNN**입니다.
학습된 모델 `runs/C1_cnn1d_10/final_seed_0.pth`를 내려받아 바로 예측에 쓸 수 있습니다.

## 설치

확인한 환경: Windows 11, Python 3.9.25, PyTorch 2.8.0 (CPU). GPU는 필요 없습니다.

```bat
conda create -n neon python=3.9.25 -y
conda activate neon
pip install -r requirements.txt
```

## 바로 확인하기

포함된 09번 영상의 골격으로 예측하고 정답과 비교합니다.

```bat
python scripts/p4_predict_cnn.py --checkpoint runs/C1_cnn1d_10/final_seed_0.pth --pose "data/processed/test_pose/09_NEON_카메라무빙.npz" --labels data/annotations/test_09_reviewed_v2_action_segments.csv --output results/check_09
```

`정확도 92.27%, Macro F1 0.9190`이 출력되고 `results/check_09/`에 혼동행렬, 프레임별 예측(`predictions.csv`), 오류 목록, 지표가 저장됩니다. 이미 있는 `--output` 폴더에는 저장하지 않으므로 다시 실행할 때는 폴더 이름을 바꿉니다.

## 내 영상에 쓰기

영상은 30 FPS, 한 사람이 전신으로 나오게 준비합니다.

```bat
python scripts/p1_extract_edited_keypoints.py --video "C:\경로\my_dance.mp4"
python scripts/p4_predict_cnn.py --checkpoint runs/C1_cnn1d_10/final_seed_0.pth --pose "data/processed/test_pose/my_dance.npz" --output results/my_dance
```

- 1단계가 영상에서 골격을 추출해 `data/processed/test_pose/my_dance.npz`로 저장합니다(MediaPipe 모델 다운로드에 인터넷이 필요할 수 있습니다).
- 2단계가 프레임별 예측을 `results/my_dance/predictions.csv`에 저장합니다.
- 정답이 있으면 `--labels 정답.csv`를 추가합니다. 형식은 `video,label,start_frame,end_frame_exclusive,fps`이고 label은 `action_1`~`action_5`입니다(예: `data/annotations/test_09_reviewed_v2_action_segments.csv`). 정답이 있으면 정확도·Macro F1·혼동행렬도 저장합니다.

## 학습 재현

실행 순서는 **p1 골격 추출 → p2 데이터셋 생성 → p3 학습·검증 → p3 전체 학습 → p4 예측**입니다.
저장소에는 8개 영상의 골격(p1 결과)과 정답이 들어 있어 **p2부터 영상 없이 실행할 수 있습니다**. 원본 영상은 저작권 때문에 없으며 출처는 `data/raw_videos/video_sources.csv`에 있습니다(p1을 다시 하려면 영상을 직접 준비해야 합니다).

| 단계 | 명령 | 결과 |
|---|---|---|
| p1 | `python scripts/p1_extract_edited_keypoints.py` (영상 필요, 이미 실행됨) | `data/processed/pose_v1/*.npz` |
| p2 | `python scripts/p2_create_dataset.py --config configs/E0_holdout_20_rebuild.json` | `data/dataset/E0_holdout_20_rebuild/` (포함된 `E0_holdout_20`과 같은 내용) |
| p3 검증 | 아래 첫 번째 명령 | 검증 정확도 95.88%, Macro F1 0.9526 |
| p3 전체 학습 | 아래 두 번째 명령 | `runs/C1_cnn1d_final_reproduce/final_seed_0.pth` |
| p4 | 위 "바로 확인하기"에서 `--checkpoint`만 위 모델로 바꿉니다 | 09번 92.27%, 0.9190 |

```bat
python scripts/p3_train_cnn.py --dataset data/dataset/E0_holdout_20 --config configs/C1_cnn1d_final_reproduce.json --hypothesis "최종 모델 설정의 재현성을 확인한다"
python scripts/p3_train_cnn.py --dataset data/dataset/E0_holdout_20 --config configs/C1_cnn1d_final_reproduce.json --mode final --hypothesis "최종 모델 설정을 전체 8개 영상으로 학습한다"
```

- 첫 번째 명령은 03~08번으로 학습하고 01·02번으로 검증합니다. 제공 MLP 기준(`runs/E0_holdout_21`)과 같은 검증 프레임인지 확인한 뒤 비교합니다.
- 두 번째 명령은 같은 설정으로 8개 영상 전체를 학습합니다.
- 같은 이름의 결과가 있으면 기존 결과를 지키기 위해 멈춥니다. 다시 하려면 설정 파일의 `name`을 바꿉니다.
- CPU에서 한 번에 1분이 걸리지 않습니다.

## 모델

| 항목 | 값 |
|---|---|
| 입력 | 21프레임 창 `[배치, 21, 99]` (엉덩이 중심, 몸통 길이로 정규화) |
| 구조 | Conv1D 99→16→32→64 (커널 3, ReLU, 드롭아웃 0.2) → 64 → 5 → Softmax |
| 출력 | 가운데 프레임의 동작 5개 중 하나 |
| 학습 | 8개 영상(01~08번), Adam 0.001, 배치 32, 10에포크, 시드 0 |

## 성능과 한계

- 01·02번 영상 검증(03~08번으로 학습): 정확도 95.88%, Macro F1 0.9526 (제공 MLP 기준 90.07%).
- 09번 영상(YouTube 편집본, 194프레임): 정확도 92.27%, Macro F1 0.9190. 정답 경계를 예측을 본 뒤 다시 확인했으므로 독립 테스트가 아닙니다.
- 단일 분할·단일 시드 결과이며 작은 차이의 통계적 유의성은 주장하지 않습니다.
- 동작 5개 외의 움직임에도 "해당 없음" 없이 다섯 중 하나로 답합니다.
- 오류는 대부분 동작 경계 5프레임 안에서 발생합니다.
- 원본 영상(저작권)과 최종 모델 외의 실험 기록은 포함하지 않았습니다.
