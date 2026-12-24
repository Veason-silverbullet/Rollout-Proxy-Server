from .gemma4 import Gemma4


class Gemma4_31B_IT(Gemma4):
    name = "gemma4_31b_it"
    tokenizer_dir = "Gemma-4-31B-it"


PROFILE = Gemma4_31B_IT()
