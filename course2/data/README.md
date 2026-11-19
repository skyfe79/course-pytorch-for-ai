# 데이터셋 출처

이 폴더에는 수업에서 쓰는 데이터셋이 미리 들어 있습니다. 코드는 모두 `download=False`로 불러오므로
따로 내려받지 않아도 됩니다.

| 폴더 | 데이터셋 | 만든 곳 | 라이선스 | 원본 |
|---|---|---|---|---|
| `MNIST/raw/` | MNIST 손글씨 숫자 (학습 60,000장, 시험 10,000장, 28×28 흑백) | Yann LeCun, Corinna Cortes, Christopher J.C. Burges | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | [웹 아카이브 사본](https://web.archive.org/web/20231229081350/http://yann.lecun.com/exdb/mnist/) |
| `FashionMNIST/raw/` | Fashion-MNIST 의류 이미지 (학습 60,000장, 시험 10,000장, 28×28 흑백, 10종류) | Zalando Research (Han Xiao, Kashif Rasul, Roland Vollgraf) | [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) | <https://github.com/zalandoresearch/fashion-mnist> |
| `cifar-10-batches-py/` | CIFAR-10 컬러 이미지 (학습 50,000장, 시험 10,000장, 32×32 RGB, 10종류) | Alex Krizhevsky, Vinod Nair, Geoffrey Hinton | 별도 라이선스 표기 없음 — 사용 시 아래 기술 보고서를 인용 | <https://cave.cs.toronto.edu/kriz/cifar.html> |

## 받은 곳

| 데이터셋 | 받은 곳 |
|---|---|
| MNIST | `https://ossci-datasets.s3.amazonaws.com/mnist/<파일 이름>` |
| Fashion-MNIST | `http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/<파일 이름>` |
| CIFAR-10 | `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` (지금은 `cave.cs.toronto.edu`로 넘어갑니다) |

MNIST와 Fashion-MNIST의 `raw/` 폴더에는 원본 압축 파일(`.gz`)과 압축을 푼 파일이 함께 있습니다.
MNIST 받은 곳은 폴더 목록을 열 수 없어서 `https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz`처럼
파일 이름까지 붙여야 받아집니다. MNIST의 원래 페이지(`yann.lecun.com/exdb/mnist/`)는 지금 빈 폴더만 남아 있어서
위 표에는 2023년 12월의 웹 아카이브 사본을 걸었습니다.

CIFAR-10은 압축을 푼 `cifar-10-batches-py/`만 넣었습니다. 원본 `cifar-10-python.tar.gz`(약 163MB)는 GitHub의 파일
크기 한도 100MB를 넘기 때문입니다. torchvision의 `CIFAR10(root="data", download=False)`는 이 폴더를 그대로 읽습니다.

## 사전 학습 가중치 (ResNet-18)

섹션 8은 torchvision의 `ResNet18_Weights.DEFAULT`(= `IMAGENET1K_V1`, 약 44.7MB)를 사용합니다. 이 파일은 저장소에 넣지
않았습니다. 처음 실행할 때 torchvision이 `https://download.pytorch.org/models/resnet18-f37072fd.pth`에서 받아
`~/.cache/torch/hub/checkpoints/`에 저장하고, 다음부터는 그 파일을 씁니다. 저장 위치는 환경 변수 `TORCH_HOME`으로
바꿀 수 있습니다. 인터넷이 없는 컴퓨터라면 다른 컴퓨터에서 받은 `resnet18-f37072fd.pth`를 같은 폴더에 복사해 둡니다.
가중치는 ImageNet으로 학습했고 [torchvision 모델 문서](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)에
정확도와 전처리가 적혀 있습니다.

## 인용

> Han Xiao, Kashif Rasul, Roland Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747, 2017.

> Alex Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical Report, University of Toronto, 2009.
