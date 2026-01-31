import torch
from transformers import pipeline

# nld_Latn
# eng_Latn
# fra_Latn

translate = pipeline("translation", model="facebook/nllb-200-3.3B", src_lang="nld_Latn", tgt_lang="eng_Latn",
                     device=torch.device('cpu'))

# with open("data/transcript/HCA_32_157_22_OVasDeLisboa.txt", "r") as f:
# with open("data/transcript/HCA_32_131_1A_LaMadonnaSantissimaRosario.txt", "r") as f:
with open("data/transcript/HCA_32_1828_2_StadenStockholm.txt", "r") as f:
    full_text = '\n'.join(f.readlines())

text_chunks = full_text.split("<!#!>")
for idx, chunk in enumerate(text_chunks):

    print(f"\nPart: {idx}")
    print(translate(chunk))
