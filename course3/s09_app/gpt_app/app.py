import gradio as gr

from common.device import get_device
from s09_app.gpt_app.export import INFER_PATHS
from s09_app.gpt_app.generate_api import generate, load_model
from s09_app.gpt_app.knobs import DEFAULTS


DEVICE = get_device()
LANGUAGES = {"English": "en", "한국어": "ko"}
PROMPTS = {"English": "ROMEO:", "한국어": "이 영화"}
MODELS = {
    label: load_model(INFER_PATHS[key], DEVICE)
    for label, key in LANGUAGES.items()
}


def respond(language, prompt, temperature, top_k, max_new_tokens):
    model, tokenizer = MODELS[language]
    return generate(
        model, tokenizer, prompt, max_new_tokens=int(max_new_tokens),
        temperature=temperature, top_k=int(top_k),
    )


def settings_for(language):
    settings = DEFAULTS[LANGUAGES[language]]
    return (
        PROMPTS[language], settings["temperature"], settings["top_k"],
        settings["max_new_tokens"],
    )


def build_app():
    defaults = DEFAULTS["en"]
    with gr.Blocks() as demo:
        language = gr.Radio(
            choices=list(LANGUAGES), value="English", label="Language",
        )
        prompt = gr.Textbox(value=PROMPTS["English"], label="Prompt")
        temperature = gr.Slider(
            minimum=0.1, maximum=2.0, step=0.1,
            value=defaults["temperature"], label="Temperature",
        )
        top_k = gr.Slider(
            minimum=1, maximum=100, step=1,
            value=defaults["top_k"], label="Top-k",
        )
        max_new_tokens = gr.Slider(
            minimum=10, maximum=500, step=10,
            value=defaults["max_new_tokens"], label="Max new tokens",
        )
        button = gr.Button("Generate")
        output = gr.Textbox(label="Output")
        button.click(
            respond,
            inputs=[language, prompt, temperature, top_k, max_new_tokens],
            outputs=output,
        )
        language.change(
            settings_for, inputs=language,
            outputs=[prompt, temperature, top_k, max_new_tokens],
        )
    return demo


if __name__ == "__main__":
    build_app().launch()
