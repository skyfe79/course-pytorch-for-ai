from common.device import get_device
from s09_app.gpt_app.export import INFER_PATHS
from s09_app.gpt_app.generate_api import generate, load_model


DEVICE = get_device()
LANGUAGES = {"English": "en", "한국어": "ko"}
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
