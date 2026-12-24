from .gemma4 import Gemma4


class Gemma4_12B(Gemma4):
    name = "gemma4_12b"
    tokenizer_dir = "Gemma-4-12B"


PROFILE = Gemma4_12B()
