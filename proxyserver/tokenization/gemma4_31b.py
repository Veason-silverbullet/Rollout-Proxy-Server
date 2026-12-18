from .gemma4 import Gemma4


class Gemma4_31B(Gemma4):
    name = "gemma4_31b"
    tokenizer_dir = "Gemma-4-31B"


PROFILE = Gemma4_31B()
