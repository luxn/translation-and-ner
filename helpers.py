import spacy

def count_entities(doc: spacy.tokens.Doc, label: str) -> int:
    """
    Count the number of entities in a spaCy `Doc`
    :param doc: spacy.tokens.Doc
    :param label: name of the label
    :return: count of entities as integer
    """
    target_label = label.upper()
    count = sum(1 for ent in doc.ents if ent.label_.upper() == target_label)
    return count
