import torch

from common.device import get_device
from common.seed import set_seed

set_seed(0)
device = get_device()
x = torch.rand(2, 3, device=device)
print(x.shape, x.device)
