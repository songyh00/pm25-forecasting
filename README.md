# pm25-forecasting

다음 날 일평균 PM2.5 농도를 예측하는 머신러닝 프로젝트입니다. 현재 구현된 코드는 데이터 전처리, 데이터 품질 검증, 일내 PM2.5 특성 생성, 연도별 분포 변화 분석까지 포함합니다.

## 프로젝트 구조

```text
pm25-forecasting/
├── configs/
├── data/
│   ├── raw/
│   │   ├── air_quality/
│   │   └── weather/
│   └── processed/
├── docs/
├── notebooks/
├── references/
├── report/
├── ai_usage/
├── src/
│   ├── __init__.py
│   ├── paths.py
│   ├── preprocessing/
│   ├── data_audit/
│   ├── eda/
│   ├── datasets/
│   ├── models/
│   │   ├── baselines/
│   │   └── neural_networks/
│   ├── experiments/
│   └── evaluation/
├── results/
│   ├── data_audit/
│   ├── eda/
│   ├── experiments/
│   └── evaluation/
├── checkpoints/
├── .gitignore
├── requirements.txt
└── README.md
```

`src/paths.py`는 소스 파일 위치를 기준으로 프로젝트 루트를 찾고 원본, 가공 데이터, 품질 검증 결과 경로를 제공합니다. 원본 대기질 ZIP 파일은 `data/raw/air_quality/`에, 기상 CSV 파일은 `data/raw/weather/`에 둡니다. 가공 CSV는 `data/processed/`에, 데이터 감사 및 분포 분석 결과는 `results/data_audit/`에 저장됩니다.

`configs/default.yaml`은 최종 공통 학습 데이터 구성 C19를 기록합니다. `configs/data_config_search.json`은 예비 실험 재현에 사용합니다.

## 실행 방법

Windows와 macOS 모두 프로젝트 루트에서 `requirements.txt`의 의존성이 설치된 Python으로 실행합니다. 모듈을 실행하면 기존과 동일한 출력 경로에 결과를 저장하므로, 기존 결과를 보존해야 하는 재검증은 프로젝트와 필요한 입력을 복사한 별도 작업 공간에서 실행합니다.

### 최종 공통 데이터셋 생성

```bash
python -m src.datasets.export_final_dataset
```

공유용 ZIP은 `data/final/PM25_Common_Training_Dataset_C19.zip`에 저장됩니다. 2024년 Test는 `data/final/heldout/`에 별도로 보관합니다.

### 기존 추출 데이터로 검증 및 분석

```bash
python -m src.data_audit.audit_dataset
python -m src.preprocessing.build_extended_dataset
python -m src.data_audit.analyze_distribution_shift
```

`audit_dataset`은 연도별 시간별 CSV와 통합 일평균·관측시간 CSV를 사용합니다. `build_extended_dataset`은 연도별 시간별 CSV와 `prepared_daily.csv`를 사용해 `extended_daily.csv`를 생성합니다. `analyze_distribution_shift`는 이 확장 데이터셋을 사용합니다.

### 기본 데이터셋 재생성

추출과 일별 집계는 필요한 연도별로 실행합니다. `aggregate_daily`의 기본 유효 관측시간은 18시간입니다. 2026년은 기존 수집 종료일을 집계에 명시합니다. 이후 통합과 기상 전처리, 병합, 기본 데이터셋 준비 순서로 실행합니다.

```bash
python -m src.preprocessing.extract_air_quality --year 2015
python -m src.preprocessing.aggregate_daily --year 2015 --min-hours 18
python -m src.preprocessing.aggregate_daily --year 2026 --end-date 2026-06-30
python -m src.preprocessing.combine_air_quality
python -m src.preprocessing.preprocess_weather
python -m src.preprocessing.merge_data
python -m src.preprocessing.prepare_dataset
```

### 개별 데이터 점검

```bash
python -m src.data_audit.inspect_data
python -m src.data_audit.inspect_air_archives
python -m src.data_audit.check_quality
python -m src.data_audit.check_daily_coverage
python -m src.data_audit.check_precipitation
```
