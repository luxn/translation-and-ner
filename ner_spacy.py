import spacy
from spacy import displacy

import loader
from helpers import count_entities

# python -m spacy download en_core_web_lg
# python -m spacy download nl_core_news_lg
# python -m spacy download fr_core_news_lg

# Set the threshold
threshold = 0.5

analyses = [
    ("./data/transcript/HCA_32_157_22_OVasDeLisboa.txt", "en_core_web_lg"),
    ("./data/transcript/HCA_32_131_1A_LaMadonnaSantissimaRosario.txt", "fr_core_news_lg"),
    ("./data/transcript/HCA_32_1828_2_StadenStockholm.txt", "nl_core_news_lg"),
    ("./data/translated-nllb/OVasDeLisboa_NLLB_Translated.txt", "en_core_web_lg"),
    ("./data/translated-nllb/LaMadonnaSantissimaRosario_NLLB_Translated.txt", "en_core_web_lg"),
    ("./data/translated-nllb/StadenStockholm_NLLB_Translated.txt", "en_core_web_lg"),
    ("./data/translated-mistral/OVasDeLisboa_Mistral_Translated.txt", "en_core_web_lg"),
    ("./data/translated-mistral/LaMadonnaSantissimaRosario_Mistral_Translated.txt", "en_core_web_lg"),
    ("./data/translated-mistral/StadenStockholm_Mistral_Translated.txt", "en_core_web_lg"),
]

for path, model in analyses:
    nlp = spacy.load(model)

    transcript = loader.load_transcript(path)
    doc = nlp(transcript)

    title = path.split("/")[-1]
    doc.user_data["title"] = title

    #filter entities
    tags = ["PERSON", "LOC", "GPE", "DATE"]

    print(title)
    for tag in tags:
        count = count_entities(doc, tag)
        print(f"{tag}: {count}")
        for ent in doc.ents:
            if ent.label_ in tag:
                print(f"{ent.label_} | {ent.text}")

    print()

    displacy.serve(doc, style="ent")
