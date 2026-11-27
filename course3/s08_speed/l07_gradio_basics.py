import inspect

import gradio as gr
import torch

from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import generate_cached, load_model


SEED = 0
NEW_TOKENS = 200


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


def respond(prompt):
    model, _ = load_model()
    tok = load_tokenizer()
    return generate_text(model, tok, prompt)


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


def main():
    demo = build_app(shout)
    show_wiring(demo)
    print(shout("hello, Gradio!"))
    demo = build_app(respond)
    show_wiring(demo)
    print("\n".join(respond("ROMEO:").splitlines()[:3]))
    return demo


if __name__ == "__main__":
    main().launch()
