import argparse
import statistics
import time

import torch

from common.device import get_device
from s08_speed.speed_lab.bench_train import sync
from s09_app.gpt_app.export import INFER_PATHS
from s09_app.gpt_app.generate_api import generate, load_model


PROMPTS = {"en": "ROMEO:", "ko": "이 영화"}
NEW_TOKENS = 200
TOP_K = 1
WARMUP = 2
REPEATS = 5
LOAD_REPEATS = 5


def time_load(ckpt_path, device, repeats):
    seconds = []
    for _ in range(repeats):
        sync(device)
        started_at = time.perf_counter()
        model, tokenizer = load_model(ckpt_path, device)
        sync(device)
        seconds.append(time.perf_counter() - started_at)
        del model, tokenizer
    return seconds


def time_generate(model, tokenizer, prompt, device, warmup, repeats,
                  new_tokens):
    for _ in range(warmup):
        generate(
            model, tokenizer, prompt, max_new_tokens=new_tokens,
            temperature=1.0, top_k=TOP_K,
        )
    seconds = []
    for _ in range(repeats):
        sync(device)
        started_at = time.perf_counter()
        output = generate(
            model, tokenizer, prompt, max_new_tokens=new_tokens,
            temperature=1.0, top_k=TOP_K,
        )
        sync(device)
        seconds.append(time.perf_counter() - started_at)
    token_count = len(tokenizer.encode(output)) - len(tokenizer.encode(prompt))
    return statistics.median(seconds), token_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if any(not path.exists() for path in INFER_PATHS.values()):
        print(
            "Missing inference checkpoint. Run first: "
            "uv run python -m s09_app.gpt_app.export"
        )
        return
    new_tokens = 25 if args.quick else NEW_TOKENS
    warmup = 1 if args.quick else WARMUP
    repeats = 1 if args.quick else REPEATS
    load_repeats = 2 if args.quick else LOAD_REPEATS
    device = get_device()
    devices = [torch.device("cpu")]
    if device.type != "cpu":
        devices.append(device)
    else:
        print("No accelerator available; CPU only.")
    print(
        f"new tokens <= {new_tokens} | top_k {TOP_K} | "
        f"warmup {warmup} | repeats {repeats} | load repeats {load_repeats}"
    )
    print("\nModel load")
    repeat_headers = " | ".join(
        f"{f'load {index + 1} ms':>10}" for index in range(load_repeats)
    )
    print(
        f"{'device':<6} | {'model':<5} | {repeat_headers} | "
        f"{'median ms':>10}"
    )
    for device in devices:
        for language in PROMPTS:
            seconds = time_load(INFER_PATHS[language], device, load_repeats)
            repeat_values = " | ".join(
                f"{value * 1000:>10.2f}" for value in seconds
            )
            print(
                f"{str(device):<6} | {language:<5} | {repeat_values} | "
                f"{statistics.median(seconds) * 1000:>10.2f}"
            )
    print("\nGeneration (new tokens in returned text; EOS excluded)")
    print(
        f"{'device':<6} | {'model':<5} | {'new tokens':>10} | "
        f"{'median ms':>10} | {'ms per token':>12}"
    )
    for device in devices:
        for language, prompt in PROMPTS.items():
            model, tokenizer = load_model(INFER_PATHS[language], device)
            seconds, token_count = time_generate(
                model, tokenizer, prompt, device, warmup, repeats, new_tokens,
            )
            median_ms = seconds * 1000
            per_token = (
                f"{median_ms / token_count:.2f}" if token_count else "n/a"
            )
            print(
                f"{str(device):<6} | {language:<5} | {token_count:>10} | "
                f"{median_ms:>10.2f} | {per_token:>12}"
            )
            del model, tokenizer


if __name__ == "__main__":
    main()
