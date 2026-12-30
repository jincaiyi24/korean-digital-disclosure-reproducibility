# BMODD 연구 재현자료

## 논문 최종 분류기

논문에 사용한 최종 분류기는 [`bmodd_classifier_v4.py`](BMODD_재현자료/코드/bmodd_classifier_v4.py)입니다. 이 코드는 사업보고서의 문장을 `BMODD`, `NonBMODD`, `Exclude`로 분류합니다. `NonBMODD`는 실질적 디지털 문장 수에서 `BMODD` 문장 수를 뺀 값입니다.

저장소의 최상위 폴더에서 아래 명령을 실행합니다. Python 3.10 이상이면 별도 패키지 설치가 필요 없습니다. 환경에 따라 `python` 대신 `python3`를 사용합니다.

- **문장 분류** — UTF-8 CSV에 `text`(문장), `year`(보고연도), `company`(기업명) 열을 넣습니다. 결과는 새 CSV 파일로 저장됩니다.

  ```bash
  python "BMODD_재현자료/코드/bmodd_classifier_v4.py" sentences input.csv output.csv
  ```

- **보고서 한 건 집계** — 사업보고서에서 미리 추출한 UTF-8 텍스트를 입력하면 분류별 문장 수와 유효문장 1,000개당 공시 비율이 JSON으로 출력됩니다.

  ```bash
  python "BMODD_재현자료/코드/bmodd_classifier_v4.py" report report.txt --year 2024 --company "예시기업"
  ```

## 재현자료 구성

모든 연구자료는 [BMODD_재현자료](BMODD_재현자료) 한 폴더 안에 정리했습니다.

- [설명서](BMODD_재현자료/설명서): 분류·회귀 재현과 KLUE-BERT·KR-FinBERT 비교 안내, 고정설정, 실행기록
- [코드](BMODD_재현자료/코드): 규칙분류·회귀 및 고정 300문장 비교의 실행·평가 코드
- [CSV자료](BMODD_재현자료/CSV자료): 기존 회귀자료, 고정 1,500/300/300 분할, 인간 참조, 네 시드 예측과 결과

[전체 실행 안내](BMODD_재현자료/README.md) · [KLUE-BERT·KR-FinBERT 비교 바로 실행하기](BMODD_재현자료/설명서/벤치마크_재현_안내.md)

하위 폴더는 위 세 개만 사용합니다. 원문·모형·인간 라벨 및 원래 수치 결과는 이름 정리 과정에서 변경하지 않았습니다. 원본 소프트웨어는 MIT, 제3자 자료는 각 제공처의 이용조건을 따릅니다.
