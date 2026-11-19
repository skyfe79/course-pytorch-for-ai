from dataclasses import dataclass, fields

from s05_trainability.net_doctor.model import DeepSigmoidMLP


@dataclass(frozen=True)
class RunConfig:
    name: str
    init: str = "small_normal"
    norm: str = "none"
    clip_max_norm: float | None = None


CONFIGS = {
    c.name: c for c in [
        RunConfig("baseline"),
        RunConfig("he", init="he"),
        RunConfig("batchnorm", norm="batchnorm"),
        RunConfig("layernorm", norm="layernorm"),
        RunConfig("clip", clip_max_norm=1.0),
    ]
}


def build_model(config):
    return DeepSigmoidMLP(init=config.init, norm=config.norm)


def changed_fields(config, base):
    return [
        field.name for field in fields(config)
        if field.name != "name"
        and getattr(config, field.name) != getattr(base, field.name)
    ]


def main():
    base = CONFIGS["baseline"]
    for config in CONFIGS.values():
        changes = changed_fields(config, base)
        description = ", ".join(
            f"{name}={getattr(config, name)}" for name in changes
        ) or "(no change)"
        model = build_model(config)
        parameter_count = sum(p.numel() for p in model.parameters())
        print(f"{config.name}  {description}  parameters: {parameter_count:,}")
    single_change = all(
        len(changed_fields(config, base)) == 1
        for name, config in CONFIGS.items() if name != "baseline"
    )
    print(f"Every non-baseline config changes exactly one field: {single_change}")


if __name__ == "__main__":
    main()
