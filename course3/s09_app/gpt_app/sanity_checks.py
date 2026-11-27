import torch

from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s07_gpt.mini_gpt.config import TrainConfig
from s07_gpt.mini_gpt.model import GPT
from s09_app.gpt_app.config import jamo_config, syllable_config
from s09_app.gpt_app.ko_data import load_jamo_streams, load_syllable_streams


def test_shapes(model, ids, config):
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        ids, TrainConfig().batch_size, config.block_size, generator
    )
    assert x.shape == y.shape
    assert (x[:, 1:] == y[:, :-1]).all()
    model.eval()
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (*x.shape, config.vocab_size)
    print(f"input shape: {tuple(x.shape)}")
    print(f"target shape: {tuple(y.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"V: {config.vocab_size:,}")
    print("shapes passed")


def main():
    specs = (
        ("ko_syllable", syllable_config, load_syllable_streams),
        ("ko_jamo", jamo_config, load_jamo_streams),
    )
    for name, make_config, load_streams in specs:
        _, val_ids, vocab_size = load_streams()
        config = make_config()
        assert config.vocab_size == vocab_size
        print(f"\n{name} | V {config.vocab_size:,}")
        set_seed(0)
        model = GPT(config)
        model.eval()
        test_shapes(model, val_ids, config)


if __name__ == "__main__":
    main()
