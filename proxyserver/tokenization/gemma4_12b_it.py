from .gemma4 import Gemma4


class Gemma4_12B_IT(Gemma4):
    name = "gemma4_12b_it"
    tokenizer_dir = "Gemma-4-12B-it"


PROFILE = Gemma4_12B_IT()
