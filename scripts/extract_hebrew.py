import mwxml
import mwparserfromhell
import re
from tqdm import tqdm
import bz2

INPUT_PATH = "../data/raw/enwiktionary-latest-pages-articles.xml.bz2"
OUTPUT_PATH = "../data/processed/raw_pairs.tsv"

def contains_hebrew(text):
    return re.search(r'[\u0590-\u05FF]', text) is not None

def extract_hebrew_section(text):
    if "==Hebrew==" not in text:
        return None
    
    sections = text.split("==Hebrew==")
    if len(sections) < 2:
        return None
    
    hebrew_part = sections[1]

    next_lang = re.search(r'\n==[^=]', hebrew_part)
    if next_lang:
        hebrew_part = hebrew_part[:next_lang.start()]

    return hebrew_part

'''
def extract_transliterations(hebrew_section):
    wikicode = mwparserfromhell.parse(hebrew_section)

    transliterations = []

    for template in wikicode.filter_templates():
        name = str(template.name).strip().lower()

        # if template.has("tr"):
        if name.startswith("he-") and template.has("tr"):
            tr_value = str(template.get("tr").value).strip()
            transliterations.append(tr_value)

    return transliterations
'''

def extract_headword_transliteration(hebrew_section):
    wikicode = mwparserfromhell.parse(hebrew_section)

    for template in wikicode.filter_templates(recursive=False):
        name = str(template.name).strip().lower()

        if name.startswith("he-") and template.has("tr"):
            tr_value = str(template.get("tr").value).strip()
            return tr_value
        
    return None


def main():
    # dump = mwxml.Dump.from_file(open(INPUT_PATH, "rb"))
    with bz2.open(INPUT_PATH, "rb") as f:
        dump = mwxml.Dump.from_file(f)

        with open(OUTPUT_PATH, "w", encoding="utf-8") as out_file:
            for page in tqdm(dump.pages):
                if page.namespace != 0:
                    continue
                
                title = page.title

                if not contains_hebrew(title):
                    continue

                revision = next(page)
                text = revision.text

                if not text:
                    continue

                hebrew_section = extract_hebrew_section(text)
                if not hebrew_section:
                    continue

                # trs = extract_transliterations(hebrew_section)

                # for tr in trs:
                #     out_file.write(f"{title}\t{tr}\n")

                tr = extract_headword_transliteration(hebrew_section)
                if tr:
                    out_file.write(f"{title}\t{tr}\n")

if __name__ == "__main__":
    main()