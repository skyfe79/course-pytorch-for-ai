LATENT_DIM = 16
IMAGE_CHANNELS = 1
IMAGE_SIZE = 28

BETA = 1.0
SEED = 0
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-3


def mu_shape(batch_size):
    return (batch_size, LATENT_DIM)


def logits_shape(batch_size):
    return (batch_size, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)


def main():
    print(f"mu, logvar: {mu_shape(4)}")
    print(f"logits: {logits_shape(4)}")


if __name__ == "__main__":
    main()
