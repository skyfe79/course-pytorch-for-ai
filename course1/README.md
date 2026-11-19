# PyTorch: From Math to Models 1 — 기초

강좌 루트에서 실행합니다.

```bash
uv sync
uv run python -m s02_setup.l05_first_run
```

## Windows에서 NVIDIA GPU 사용하기

저장소의 `pyproject.toml`로 설치하면 Windows에는 CPU 빌드가 설치됩니다. NVIDIA GPU가 있다면
CUDA 설정을 미리 적어 둔 `pyproject.cu132.toml`을 사용합니다. 이 파일은 `main` 브랜치에 있으므로,
영상의 태그로 이동하기 전에 `main`에서 적용합니다.

먼저 명령 프롬프트에서 드라이버가 지원하는 CUDA 버전을 확인합니다.

```bat
nvidia-smi
```

출력 오른쪽 위의 `CUDA Version`이 13.2 이상이면, 강좌 루트에서 파일을 복사하고 패키지를 다시 설치합니다.
CUDA 툴킷은 따로 설치하지 않아도 됩니다.

```bat
copy /Y pyproject.cu132.toml pyproject.toml
uv sync
uv run python -m s02_setup.l03_check_cuda
```

`True`와 GPU 이름이 나오면 준비가 끝났습니다. `uv sync`가 이 컴퓨터의 `uv.lock`도 함께 바꾸기 때문에
`git status`에는 두 파일이 수정된 것으로 표시됩니다. 원래대로 되돌리려면 다음 명령을 실행합니다.

```bat
git checkout -- pyproject.toml uv.lock
uv sync
```

`CUDA Version`이 13.2보다 낮으면 먼저 NVIDIA 드라이버를 업데이트합니다. 업데이트할 수 없다면
`pyproject.toml`을 바꾸지 않고 CPU 빌드로 진행합니다. 이 강좌의 예제는 CPU로도 모두 실행됩니다.

## 클라우드 GPU에서 실행하기

이 저장소의 코드는 `common.device.get_device()`가 CUDA → MPS → CPU 순서로 장치를 고르므로, 코드를
고치지 않고 NVIDIA GPU가 있는 리눅스 머신에서도 그대로 돕니다. GPU가 없거나 학습을 더 빨리 돌리고
싶을 때 쓰는 보조 경로입니다. 이 강좌의 예제는 CPU로도 모두 실행됩니다.

### 준비물

- NVIDIA GPU가 달린 리눅스 머신(x86_64) — 클라우드 GPU 인스턴스, 또는 터미널을 쓸 수 있는 원격 개발 환경
- 터미널 접속(SSH 등)

`uv.lock`이 리눅스용 PyTorch를 CUDA 13 빌드로 고정하고 있습니다. GPU 드라이버가 CUDA 13을 지원하는지
먼저 확인합니다. `nvidia-smi` 출력 오른쪽 위의 `CUDA Version`이 13.0 이상이면 됩니다.

```bash
nvidia-smi
```

### 설치와 실행

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

git clone <이 저장소 주소>
cd <저장소 폴더>
uv sync
```

`uv sync`가 `.python-version`의 Python 3.12와 `uv.lock`에 고정된 패키지를 그대로 설치합니다.
CUDA 런타임 라이브러리도 이때 함께 설치되므로 CUDA 툴킷을 따로 설치할 필요는 없습니다.

GPU를 쓸 수 있는지 확인합니다.

```bash
uv run python -m s02_setup.l03_check_cuda
```

`True`와 GPU 이름이 나오면 준비가 끝났습니다. 이후 실행 명령은 로컬과 같습니다.

```bash
uv run python -m s02_setup.l05_first_run
```

마지막 줄에 `device: cuda`가 찍히면 GPU에서 돌고 있습니다.

### 영상 시점의 코드로 이동하기

영상마다 `ep_009` 같은 태그가 있습니다. 보고 있는 영상의 태그로 이동한 뒤 실행합니다.

```bash
git checkout ep_009
uv sync
```

수업에서 쓰는 데이터셋은 `main`의 `data/`에 들어 있지만, 영상의 태그에는 포함되어 있지 않습니다. 그래서 태그로
이동하면 `data/`가 사라지고, 데이터셋을 쓰는 예제는 처음 실행할 때 데이터셋을 다시 내려받습니다. 내려받지 않고
`main`의 파일을 그대로 쓰려면, 태그로 이동한 뒤 다음 명령을 한 번 실행합니다.

```bash
git restore --source=main --worktree -- data
```

되살린 `data/`는 태그의 `.gitignore`에 포함된 폴더라서 `git status`에 나타나지 않고, 다른 태그로 이동해도
그대로 남습니다. `checkpoints/`와 `outputs/`도 같은 방법으로 되살릴 수 있습니다.

### 그림 파일

원격 머신에는 그림 창을 띄울 화면이 없습니다. 그림을 그리는 예제는 `MPLBACKEND=Agg`를 붙여 실행하면 창을
띄우지 않고 `outputs/`에 PNG만 저장합니다.

```bash
MPLBACKEND=Agg uv run python -m <패키지>.<모듈>
```

저장된 그림은 `scp`로 내려받아 봅니다.

```bash
scp -r <사용자>@<서버 주소>:<저장소 폴더>/outputs ./outputs
```

### 알아 둘 것

- 결과 값이 로컬과 조금 다를 수 있습니다. 같은 시드라도 장치마다 난수 생성과 연산 방식이 다르기 때문입니다.
- 시간을 재는 예제의 수치는 머신마다 다릅니다.
- 다운로드한 데이터셋(`data/`), 체크포인트(`checkpoints/`), 그림(`outputs/`)은 인스턴스를 지우면 함께 사라집니다.
  필요한 파일은 지우기 전에 내려받습니다.
- 클라우드 GPU는 켜 둔 시간만큼 요금이 나옵니다. 다 쓰면 인스턴스를 멈추거나 지웁니다.
