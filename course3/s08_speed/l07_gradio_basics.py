import inspect
import time

import gradio as gr
import torch

from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import generate_cached, load_model


SEED = 0
NEW_TOKENS = 200
PROMPTS = ("ROMEO:", "JULIET:", "KING:")

load_start = time.perf_counter()
MODEL, _ = load_model()
TOKENIZER = load_tokenizer()
LOAD_SECONDS = time.perf_counter() - load_start


def shout(prompt):
    return prompt.upper()


def generate_text(model, tok, prompt):
    tokens = tok.encode(prompt or "\n")
    tokens = tokens[-(model.config.block_size - 1):]
    prompt_ids = torch.tensor([tokens], dtype=torch.long)
    generator = torch.Generator().manual_seed(SEED)
    ids, _ = generate_cached(
        model, prompt_ids, NEW_TOKENS, generator, verbose=False
    )
    return tok.decode(ids[0].tolist())


def respond_reload(prompt):
    model, _ = load_model()
    tok = load_tokenizer()
    return generate_text(model, tok, prompt)


def respond(prompt):
    return generate_text(MODEL, TOKENIZER, prompt)


def build_app(fn):
    return gr.Interface(
        fn=fn, inputs="text", outputs="text", flagging_mode="never"
    )


def show_wiring(demo):
    parameters = len(inspect.signature(demo.fn).parameters)
    print(f"function: {demo.fn.__name__}")
    print(
        f"input components: {len(demo.input_components)} | "
        f"parameters: {parameters}"
    )
    print(
        f"output components: {len(demo.output_components)} | "
        f"return values: 1"
    )


def time_requests(fn, prompts):
    seconds = []
    for prompt in prompts:
        start = time.perf_counter()
        fn(prompt)
        seconds.append(time.perf_counter() - start)
    return seconds


def compare_load_places():
    print(f"one-time load seconds: {LOAD_SECONDS:.3f}")
    for fn in (respond_reload, respond):
        seconds = time_requests(fn, PROMPTS)
        values = ", ".join(f"{value:.3f}" for value in seconds)
        print(f"{fn.__name__} request seconds: {values}")
        mean = sum(seconds) / len(seconds)
        print(f"{fn.__name__} mean seconds: {mean:.3f}")


def main():
    demo = build_app(shout)
    show_wiring(demo)
    print(shout("hello, Gradio!"))
    demo = build_app(respond)
    show_wiring(demo)
    print("\n".join(respond("ROMEO:").splitlines()[:3]))
    compare_load_places()
    return demo


if __name__ == "__main__":
    main().launch()
