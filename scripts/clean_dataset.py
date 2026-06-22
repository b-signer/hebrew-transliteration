import re
import unicodedata

INPUT_PATH = "../data/processed/raw_pairs.tsv"
OUTPUT_PATH = "../data/processed/clean_pairs.tsv"

'''
def remove_niqqud(text):
    return re.sub(r'[\u0591-\u05C7]', '', text)

def normalize_english(text):
    text = text.lower()

    text = text.replace("’", "'")

    text = "".join(
        c for c in text 
        if unicodedata.category(c) != "Mn"
    )
    
    # Replace IPA symbols if needed
    replacements = {
        "ɡ": "g",
        "ḥ": "h",
        "ḫ": "kh",
        "š": "sh",
        "ṭ": "t",
    }
    
    for k, v in replacements.items():
        text = text.replace(k, v)
    
    # Keep only letters and apostrophe
    text = re.sub(r"[^a-z']", "", text)
    
    return text

def clean_line(hebrew, english):
    hebrew = remove_niqqud(hebrew)
    english = normalize_english(english)

    hebrew = re.sub(r'[^\u0590-\u05FF\s]', '', hebrew)
    english = re.sub(r'[^a-z]', '', english)

    if len(hebrew) == 0 or len(english) == 0:
        return None
    
    return hebrew, english


def main():
    cleaned = set()

    with open(INPUT_PATH, encoding="utf-8") as infile, \
        open(OUTPUT_PATH, "w", encoding="utf-8") as outfile:

        for line in infile:
            parts = line.strip().split("\t")

            if len(parts) != 2:
                continue

            hebrew, english = parts

            result = clean_line(hebrew, english)
            if not result:
                continue

            hebrew, english = result

            pair = (hebrew, english)
            if pair in cleaned:
                continue
            cleaned.add(pair)
            outfile.write(f"{hebrew}\t{english}\n")


'''

def clean_pronounciation(text, keep_stress=False):
    '''
    text = unicodedata.normalize("NFC", text)

    cleaned = []

    for ch in text:
        cat = unicodedata.category(ch)

        if cat.startswith("L"):
            cleaned.append(ch)

        elif keep_stress and ch == "\u0301":
            cleaned.append(ch)

        elif ch == "\u0300":
            cleaned.append(ch)

        elif ch == "'":
            cleaned.append(ch)
        
        elif ch.isspace():
            cleaned.append(ch)

    result = "".join(cleaned)

    result = re.sub(r"\s+", " ", result).strip()

    return result
    '''

    if keep_stress:
        text = unicodedata.normalize("NFC", text)
        cleaned = []
        for ch in text:
            cat = unicodedata.category(ch)
            if cat.startswith("L") or ch in ["'", "\u02BC"] or ch.isspace() or ch == "\u0301":
                cleaned.append(ch)
        result = "".join(cleaned)
    else:
        text = unicodedata.normalize("NFKD", text)
        cleaned = []
        for ch in text:
            cat = unicodedata.category(ch)
            
            if ch == "\u0301":
                continue

            if cat.startswith("L") or ch in ["'", "\u02BC"] or ch.isspace():
                cleaned.append(ch)
        
        result = "".join(cleaned)
        result = unicodedata.normalize("NFC", result)

    result = re.sub(r"\s+", " ", result).strip()
    return result

def clean_dataset(input_path, output_path, keep_stress=False):
    kept = 0
    removed = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
        open(output_path, "w", encoding="utf-8") as outfile:

        for line in infile:
            line = line.strip()

            if not line:
                continue

            parts = line.split("\t")

            if len(parts) != 2:
                removed += 1
                continue

            word, pron = parts

            cleaned_pron = clean_pronounciation(pron, keep_stress=keep_stress)

            if not cleaned_pron:
                removed += 1
                continue

            outfile.write(f"{word}\t{cleaned_pron}\n")
            kept += 1

        print(f"Done")
        print(f"Kept: {kept}")
        print(f"Removed: {removed}")

def is_standard_transliteration(text):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' \u02BC")
    for c in text:
        if c not in allowed:
            return False
    return True


def select_one_transliteration(text):
    candidates = re.split(r"[,/]", text)
    candidates = [c.strip() for c in candidates if c.strip()]

    for cand in candidates:
        if is_standard_transliteration(cand):
            return cand
        
    return candidates[0] if candidates else None


def clean_line(hebrew, english):
    if not hebrew or not english:
        return None
    
    english = select_one_transliteration(english)

    cleaned_pron = clean_pronounciation(english, keep_stress=False)

    if not is_standard_transliteration(cleaned_pron):
        return None
    
    return hebrew.strip(), cleaned_pron


def main():
    cleaned = set()

    with open(INPUT_PATH, encoding="utf-8") as infile, \
        open(OUTPUT_PATH, "w", encoding="utf-8") as outfile:

        for line in infile:
            parts = line.strip().split("\t")

            if len(parts) != 2:
                continue

            hebrew, english = parts

            result = clean_line(hebrew, english)
            if not result:
                continue

            hebrew, english = result
            pair = (hebrew, english)
            if pair in cleaned:
                continue
            cleaned.add(pair)
            outfile.write(f"{hebrew}\t{english}\n")




if __name__ == "__main__":
    main()