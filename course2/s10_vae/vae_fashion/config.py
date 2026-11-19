from pathlib import Path


LATENT_DIM = 16
IMAGE_CHANNELS = 1
IMAGE_SIZE = 28

BETA = 1.0
SEED = 0
BATCH_SIZE = 128
EPOCHS = 20
QUICK_EPOCHS = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
WARMUP_STEPS = 200
MAX_GRAD_NORM = 100.0
CHECKPOINT_PATH = Path("checkpoints") / "vae_fashion" / "vae.pt"
VAL_SIZE = 10000
QUICK_TRAIN_SIZE = 5000
QUICK_VAL_SIZE = 1000


def mu_shape(batch_size):
    return (batch_size, LATENT_DIM)


def logits_shape(batch_size):
    return (batch_size, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)


def main():
    print(f"mu, logvar: {mu_shape(4)}")
    print(f"logits: {logits_shape(4)}")


if __name__ == "__main__":
    main()
