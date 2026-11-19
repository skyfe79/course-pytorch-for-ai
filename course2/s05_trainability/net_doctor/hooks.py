import torch
import torch.nn.functional as F

from common.seed import set_seed
from s05_trainability.net_doctor.model import DeepSigmoidMLP


class ActivationGradRecorder:
    def __init__(self, named_layers):
        self.named_layers = list(named_layers)
        self.activations = {}
        self.gradients = {}
        self.handles = []

    def _forward_hook(self, name):
        def hook(module, args, output):
            self.activations[name] = output.detach().cpu()
            if output.requires_grad:
                def record_gradient(grad):
                    self.gradients[name] = grad.detach().cpu()

                output.register_hook(record_gradient)

        return hook

    def register(self):
        for name, layer in self.named_layers:
            handle = layer.register_forward_hook(self._forward_hook(name))
            self.handles.append(handle)
        return self

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self):
        return self.register()

    def __exit__(self, *exc):
        self.remove()


def named_blocks(model):
    return [
        (f"layer{i}", block) for i, block in enumerate(model.hidden, start=1)
    ]


def main():
    set_seed(0)
    model = DeepSigmoidMLP()
    x = torch.rand(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    with ActivationGradRecorder(named_blocks(model)) as recorder:
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

    print(f"recorded layers: {len(recorder.activations)}")
    print(f"activation shape: {recorder.activations['layer1'].shape}")
    print(f"gradient shape: {recorder.gradients['layer1'].shape}")
    for i in (1, 2, 3, 18, 19, 20):
        name = f"layer{i}"
        activation = recorder.activations[name]
        gradient = recorder.gradients[name]
        print(
            f"{name}  act mean|x| {activation.abs().mean().item():.4f}"
            f"  grad mean|x| {gradient.abs().mean().item():.2e}"
        )
    print(f"hooks remaining: {len(recorder.handles)}")


if __name__ == "__main__":
    main()
