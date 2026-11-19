import torch
from torch import nn

from s10_vae.vae_fashion.config import (
    IMAGE_CHANNELS,
    LATENT_DIM,
    SEED,
    logits_shape,
    mu_shape,
)


class Encoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(IMAGE_CHANNELS, 32, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

    def forward(self, x):
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = self.flatten(h)
        return self.fc_mu(h), self.fc_logvar(h)


def check_encoder():
    encoder = Encoder()
    x = torch.zeros(4, 1, 28, 28)
    with torch.inference_mode():
        h = torch.relu(encoder.conv1(x))
        print(f"conv1 {tuple(h.shape)}")
        h = torch.relu(encoder.conv2(h))
        print(f"conv2 {tuple(h.shape)}")
        h = encoder.flatten(h)
        print(f"flatten {tuple(h.shape)}")
        mu, logvar = encoder(x)
        print(f"mu {tuple(mu.shape)}")
        print(f"logvar {tuple(logvar.shape)}")
        assert mu.shape == mu_shape(4)
        assert logvar.shape == mu_shape(4)


class Decoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.deconv1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(
            32, IMAGE_CHANNELS, 4, stride=2, padding=1
        )

    def forward(self, z):
        h = torch.relu(self.fc(z)).view(-1, 64, 7, 7)
        h = torch.relu(self.deconv1(h))
        return self.deconv2(h)


def check_decoder():
    decoder = Decoder()
    z = torch.zeros(4, LATENT_DIM)
    with torch.inference_mode():
        h = torch.relu(decoder.fc(z))
        print(f"fc {tuple(h.shape)}")
        h = h.view(-1, 64, 7, 7)
        print(f"view {tuple(h.shape)}")
        h = torch.relu(decoder.deconv1(h))
        print(f"deconv1 {tuple(h.shape)}")
        logits = decoder(z)
        print(f"logits {tuple(logits.shape)}")
        assert logits.shape == logits_shape(4)


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def encode(self, x):
        return self.encoder(x)

    def reparameterize(self, mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def check_vae():
    torch.manual_seed(SEED)
    model = VAE()
    with torch.inference_mode():
        logits, mu, logvar = model(torch.zeros(4, 1, 28, 28))
        print(f"logits {tuple(logits.shape)}")
        print(f"mu {tuple(mu.shape)}")
        print(f"logvar {tuple(logvar.shape)}")
        assert logits.shape == logits_shape(4)
        assert mu.shape == mu_shape(4)
        assert logvar.shape == mu_shape(4)
        print("Shape contract OK.")


def main():
    check_encoder()
    print()
    check_decoder()
    print()
    check_vae()


if __name__ == "__main__":
    main()
