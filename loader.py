SPLIT_TOKEN = '<!#!>'

def load_transcript(path: str) -> str:
    with open(path, mode="r", encoding="utf-8") as f:
        lines = f.readlines()
        text = '\n'.join(lines)
        text = text.replace(SPLIT_TOKEN, '')
    return text
