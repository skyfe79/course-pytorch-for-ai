## Windows에서 NVIDIA GPU 사용하기

저장소의 `pyproject.toml`로 설치하면 Windows에는 CPU 빌드가 설치됩니다. NVIDIA GPU가 있다면
CUDA 설정을 미리 적어 둔 `pyproject.cu132.toml`을 사용합니다.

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
