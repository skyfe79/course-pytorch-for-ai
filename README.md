# PyTorch: From Math to Models — 실습 저장소

강좌 세 개의 실습 코드가 이 저장소 하나에 들어 있습니다. 강좌마다 폴더가 따로 있고, 폴더마다
패키지 설정(`pyproject.toml`·`uv.lock`)도 따로 있습니다. 듣고 있는 강좌의 폴더 하나만 사용하면 됩니다.

| 폴더 | 강좌 | 태그 |
| :--- | :--- | :--- |
| `course1/` | PyTorch: From Math to Models 1 — 텐서에서 숫자 인식기까지 | `c1_ep_NNN` |
| `course2/` | PyTorch: From Math to Models 2 — 딥러닝 실전 | `c2_ep_NNN` |
| `course3/` | PyTorch: From Math to Models 3 — 시퀀스 모델 | `c3_ep_NNN` |

`shared/`와 `scripts/`는 강좌 사이에 공통 코드를 맞추는 관리용 폴더입니다. 수강할 때는 쓰지 않습니다.
강좌에서 쓰는 공통 코드는 각 강좌 폴더의 `common/`에 이미 들어 있습니다.

## 준비

Python 패키지 관리는 [uv](https://docs.astral.sh/uv/)로 합니다. uv가 없다면 먼저 설치합니다.

```bash
# macOS · Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

저장소를 내려받고, 듣고 있는 강좌 폴더로 이동해 패키지를 설치합니다.

```bash
git clone <이 저장소 주소>
cd <저장소 폴더>/course1
uv sync
```

`uv sync`는 강좌 폴더의 `.python-version`에 적힌 Python 3.12와 `uv.lock`에 고정된 패키지를 그대로 설치합니다.
Python을 따로 설치하지 않아도 됩니다.

## 실행

모든 명령은 **강좌 폴더 안에서** 실행합니다. 예제는 `uv run python -m <섹션 폴더>.<파일 이름>` 형식으로 실행합니다.

```bash
cd course1
uv run python -m s02_setup.l05_first_run
```

저장소 루트나 다른 강좌 폴더에서 실행하면 `common` 모듈을 찾지 못해 오류가 납니다.

## 영상 시점의 코드로 이동하기

영상마다 그 시점의 코드를 담은 태그가 있습니다. 태그 이름 앞에는 강좌 번호가 붙습니다.
1강좌의 `ep_009`라면 `c1_ep_009`입니다.

```bash
git checkout c1_ep_009
uv sync
```

강좌의 태그 목록은 다음 명령으로 볼 수 있습니다.

```bash
git tag -l 'c1_*'
```

태그로 이동하면 저장소 전체가 그 시점으로 바뀝니다. 다른 강좌 폴더가 비어 있거나 없어 보여도 정상입니다.
듣고 있는 강좌 폴더만 사용하면 됩니다. 최신 코드로 돌아오려면 `main`으로 이동합니다.

```bash
git checkout main
uv sync
```

코드를 직접 고치면서 따라가고 싶다면 태그에서 브랜치를 만들어 작업합니다. 고친 내용은 그 브랜치에 남습니다.

```bash
git switch -c my-ep-009 c1_ep_009
```

태그 번호는 수업을 보는 순서와 다를 수 있습니다. 수업 순서와 태그의 대응은 각 강좌 폴더의 `README.md`에
정리되어 있습니다. 새 코드가 없는 수업은 태그가 없으며, 이때는 바로 앞 태그의 코드를 그대로 사용합니다.

## 데이터셋

| 강좌 | 데이터셋 | 준비 방법 |
| :--- | :--- | :--- |
| 1 | MNIST · Fashion-MNIST | `main`의 `course1/data/`에 들어 있습니다. 영상의 태그에는 들어 있지 않습니다. |
| 2 | MNIST · Fashion-MNIST · CIFAR-10 | `course2/data/`에 들어 있습니다. 태그에도 들어 있습니다. |
| 3 | Tiny Shakespeare · NSMC | `course3/data/`에 들어 있습니다. 파일이 없으면 `uv run python -m data.download`로 다시 만듭니다. |

1강좌는 태그로 이동하면 `data/`가 사라지고, 데이터셋을 쓰는 예제가 처음 실행할 때 데이터셋을 다시 내려받습니다.
내려받지 않고 `main`의 파일을 그대로 쓰려면, 태그로 이동한 뒤 `course1` 폴더에서 다음 명령을 한 번 실행합니다.

```bash
git restore --source=main --worktree -- data
```

`checkpoints/`와 `outputs/`도 같은 방법으로 되살릴 수 있습니다. 데이터셋의 출처와 라이선스는 각 강좌의
`data/README.md`에 있습니다.

## GPU

장치는 `common/device.py`의 `get_device()`가 CUDA → MPS → CPU 순서로 고릅니다. 코드를 고치지 않아도
있는 장치를 사용하며, 모든 예제는 CPU로도 실행됩니다.

- **macOS(Apple Silicon)**: 설치한 그대로 MPS를 사용합니다.
- **Windows + NVIDIA GPU**: 기본 설치는 CPU 빌드입니다. 강좌 폴더의 `pyproject.cu132.toml`로 CUDA 빌드를
  설치하는 방법은 각 강좌 폴더의 `README.md`에 있습니다.
- **Linux + NVIDIA GPU**: `uv sync`가 CUDA 13 빌드를 설치합니다. `nvidia-smi`의 `CUDA Version`이 13.0 이상이어야 합니다.

## 저장소를 최신으로 받기

강좌 코드에 수정이 생기면 `main`에 반영됩니다. 다음 명령으로 받습니다.

```bash
git checkout main
git pull
uv sync
```

영상의 태그는 녹화한 화면과 같은 코드를 유지하기 위해 바꾸지 않습니다. 그래서 수정 사항은 `main`에만 들어 있습니다.
