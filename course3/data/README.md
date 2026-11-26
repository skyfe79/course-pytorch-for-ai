# 시퀀스 모델 실습 데이터

원본과 파생 데이터는 저장소에 함께 보관합니다. 강좌 루트에서 다음 명령을
실행하면 고정된 원본으로 같은 바이트의 파일을 다시 생성합니다. 누락된
파일을 처음 준비할 때도 같은 명령을 사용합니다.

```bash
uv run python -m data.download
```

원본 파일이 있고 SHA-256이 일치하면 다운로드를 건너뜁니다. 파일이 없거나
해시가 다르면 고정된 주소에서 다시 내려받고 해시를 확인합니다. 기존
`MANIFEST.json`이 있으면 새로 생성한 파생 파일의 해시와 이전 기록을 비교해
일치 여부를 출력합니다. 매니페스트에는 시각이나 절대 경로를 넣지 않습니다.

## 파일 구성

아래 경로는 이 문서가 있는 `data/` 폴더를 기준으로 합니다. TSV의 행 수는
머리글을 제외하고 셉니다.

| 구분 | 파일 | 내용 |
| --- | --- | --- |
| 원본 | `raw/input.txt` | Tiny Shakespeare 원문입니다. |
| 원본 | `raw/ratings_train.txt` | NSMC 학습용 리뷰 150,000행입니다. |
| 원본 | `raw/ratings_test.txt` | NSMC 테스트용 리뷰 50,000행입니다. |
| 파생 | `nsmc_clean.tsv` | 학습용 원본에 NFC 정규화를 적용하고 빈 리뷰를 제외한 중간 파일입니다. |
| 파생 | `nsmc_train.tsv` | 정제된 학습용 리뷰의 텍스트 그룹 중 앞 90%에 속한 행입니다. |
| 파생 | `nsmc_val.tsv` | 나머지 10%의 텍스트 그룹에 속한 검증용 행입니다. |
| 파생 | `nsmc_test.tsv` | 테스트용 원본을 NFC 정규화하고 빈 리뷰를 제외한 파일입니다. |
| 파생 | `shakespeare_train.txt` | 원문에서 문자 위치를 기준으로 앞 90%를 담습니다. |
| 파생 | `shakespeare_val.txt` | 원문의 나머지 문자를 담습니다. |
| 기록 | `MANIFEST.json` | 출처, 커밋, 파일 크기, SHA-256, 행·문자 수와 정제·분할 통계를 기록합니다. |

## 정제와 분할

NSMC는 탭 구분 파일로 읽으며 `csv.QUOTE_NONE`으로 따옴표를 글자 그대로
보존합니다. 읽는 시점에 NFC 정규화를 적용하고, 공백을 제외하면 비어 있는
리뷰만 제거합니다. 남긴 리뷰의 앞뒤 공백은 그대로 보존합니다. 원본 기준으로
학습용에서 5행, 테스트용에서 3행을 제외하여 각각 149,995행과 49,997행이
남도록 합니다. 실제 처리 결과는 실행 출력과 매니페스트에서 확인합니다.

정제한 학습용 리뷰는 같은 텍스트끼리 묶고 원본 순서로 그룹 목록을 만듭니다.
`random.Random(0)`으로 그룹을 섞은 뒤 `int(그룹 수 * 0.9)`개를 학습에,
나머지를 검증에 사용합니다. 비율은 행 수가 아니라 그룹 수를 기준으로 하며,
같은 텍스트가 학습과 검증에 함께 들어가지 않습니다. 중복 행과 서로 다른
레이블을 가진 같은 텍스트도 제거하지 않고 한 그룹에 유지합니다.

파생 TSV는 UTF-8, LF 줄바꿈과 `id`, `document`, `label` 머리글로 저장합니다.
쓰기에도 `csv.QUOTE_NONE`을 사용하고 `quotechar=None`으로 따옴표에 별도
이스케이프를 추가하지 않습니다. 같은 읽기 설정으로 리뷰 내용을 보존합니다.
Tiny Shakespeare는 UTF-8로 읽고 줄바꿈을 변환하지 않은 채 문자 위치로 나눕니다.

`ratings.txt`는 내려받거나 사용하지 않습니다. `nsmc_test.tsv`는 최종 감성
분류 평가에만 사용하며, 학습이나 검증에 섞지 않습니다. 어휘 사전은 각
코퍼스의 학습 파일인 `nsmc_train.tsv`와 `shakespeare_train.txt`로만 만듭니다.

## 출처와 이용 조건

NSMC의 출처는 [e9t/nsmc](https://github.com/e9t/nsmc)입니다. 저장소 README의
License 항목은 CC0 1.0을 명시하며, 리뷰는 네이버 이용자가 작성한 글입니다.
사용하는 커밋은 `cc0670e872d4ac27bfe36c87456783004b39ef6c`입니다.

- 학습 원본: https://raw.githubusercontent.com/e9t/nsmc/cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_train.txt
- 테스트 원본: https://raw.githubusercontent.com/e9t/nsmc/cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_test.txt

Tiny Shakespeare의 출처는
[karpathy/char-rnn의 원문 파일](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)입니다.
셰익스피어의 퍼블릭 도메인 희곡 텍스트를 사용합니다. 사용하는 커밋은
`6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e`입니다.

- 원본: https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt
