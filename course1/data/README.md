# 데이터셋 출처

이 폴더에는 수업에서 쓰는 데이터셋이 미리 들어 있습니다. 코드를 처음 실행할 때 따로 내려받지 않아도 됩니다.
torchvision은 `raw/`에 파일이 있으면 다운로드를 건너뜁니다.

| 폴더 | 데이터셋 | 만든 곳 | 라이선스 | 원본 |
|---|---|---|---|---|
| `MNIST/raw/` | MNIST 손글씨 숫자 (학습 60,000장, 시험 10,000장, 28×28 흑백) | Yann LeCun, Corinna Cortes, Christopher J.C. Burges | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | [웹 아카이브 사본](https://web.archive.org/web/20231229081350/http://yann.lecun.com/exdb/mnist/) |
| `FashionMNIST/raw/` | Fashion-MNIST 의류 이미지 (학습 60,000장, 시험 10,000장, 28×28 흑백, 10종류) | Zalando Research (Han Xiao, Kashif Rasul, Roland Vollgraf) | [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) | <https://github.com/zalandoresearch/fashion-mnist> |

각 `raw/` 폴더에는 원본 압축 파일(`.gz`)과 압축을 푼 파일이 함께 있습니다. 파일은 torchvision의 다운로드 주소에서
받은 것을 그대로 두었습니다.

| 데이터셋 | 받은 곳 (뒤에 파일 이름을 붙임) |
|---|---|
| MNIST | `https://ossci-datasets.s3.amazonaws.com/mnist/<파일 이름>` |
| Fashion-MNIST | `http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/<파일 이름>` |

MNIST 받은 곳은 폴더 목록을 열 수 없습니다. 예를 들어
<https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz>처럼 파일 이름까지 붙여야 받아집니다.

MNIST의 원래 페이지(`yann.lecun.com/exdb/mnist/`)는 지금 빈 폴더만 남아 있어서 위 표에는 2023년 12월의 웹 아카이브
사본을 걸었습니다. MNIST는 NIST의 원본 데이터를 가공해 만든 데이터셋이고, 저작권은 Yann LeCun과 Corinna Cortes에게
있습니다. 라이선스 표기는 [Keras의 MNIST 문서](https://keras.io/api/datasets/mnist/)를 따랐습니다.
GitHub에는 CVDF가 운영하는 미러 [cvdfoundation/mnist](https://github.com/cvdfoundation/mnist)가 있어 같은 파일을 받을 수 있습니다.
Fashion-MNIST를 인용할 때는 다음 논문을 씁니다.

> Han Xiao, Kashif Rasul, Roland Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747, 2017.
