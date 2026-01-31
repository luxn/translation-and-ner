import spacy
from gliner_spacy.pipeline import GlinerSpacy
from spacy import displacy

import loader
from helpers import count_entities

analyses = [
    ("./data/transcript/HCA_32_157_22_OVasDeLisboa.txt", "en"),
    ("./data/transcript/HCA_32_131_1A_LaMadonnaSantissimaRosario.txt", "fr"),
    ("./data/transcript/HCA_32_1828_2_StadenStockholm.txt", "nl",),
    ("./data/translated-nllb/OVasDeLisboa_NLLB_Translated.txt", "en"),
    ("./data/translated-nllb/LaMadonnaSantissimaRosario_NLLB_Translated.txt", "en"),
    ("./data/translated-nllb/StadenStockholm_NLLB_Translated.txt", "en"),
    ("./data/translated-mistral/OVasDeLisboa_Mistral_Translated.txt", "en"),
    ("./data/translated-mistral/LaMadonnaSantissimaRosario_Mistral_Translated.txt", "en"),
    ("./data/translated-mistral/StadenStockholm_Mistral_Translated.txt", "en"),
]

CHUNK_SIZE = 300
THRESHOLD = 0.5
MODEL = "onnx-community/gliner_multi-v2.1" #"urchade/gliner_multi-v2.1"
LABELS = ["date", "location"]

for path, lang in analyses:
    transcript = loader.load_transcript(path)
    nlp = spacy.blank(lang)

    custom_spacy_config = { "gliner_model": MODEL,
                            "chunk_size": CHUNK_SIZE,
                            "labels": LABELS,
                            "style": "ent",
                            "map_location": "cpu",
                            "threshold":THRESHOLD
                            }

    nlp.add_pipe("gliner_spacy", config=custom_spacy_config)

    doc = nlp(transcript)

    # display NER
    title = path.split("/")[-1]
    doc.user_data["title"] = title

    print(title)
    for tag in LABELS:
        count = count_entities(doc, tag)
        print(f"{tag}: {count}")
        for ent in doc.ents:
            if ent.label_ in tag:
                print(f"{ent.label_} | {ent.text}")

    print()

    # display NER
    displacy.serve(doc, style="ent")
