from common.device import get_device
from common.linalg_tools import pca_fit
from common.plotting import save_figure
from common.seed import set_seed
from common.train_loop import fit


if __name__ == "__main__":
    set_seed(0)
    print("set_seed(0): OK")
    get_device()
    for helper in (fit, save_figure, pca_fit):
        print(f"{helper.__name__}: callable={callable(helper)}")
