# Hebrew Transliteration

A seq2seq model that learns Hebrew-to-Latin transliteration from Wiktionary data.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the raw data

The raw data is the English Wiktionary XML dump (~1.5 GB). Download it from Wikimedia:

```bash
mkdir -p data/raw
curl -L https://dumps.wikimedia.org/enwiktionary/latest/enwiktionary-latest-pages-articles.xml.bz2 \
     -o data/raw/enwiktionary-latest-pages-articles.xml.bz2
```

Or download it manually from https://dumps.wikimedia.org/enwiktionary/latest/ and place it at `data/raw/enwiktionary-latest-pages-articles.xml.bz2`.

## Pipeline

Run the scripts in order from the `scripts/` directory:

```bash
cd scripts
python extract_hebrew.py    # extracts Hebrew/transliteration pairs → data/processed/raw_pairs.tsv
python clean_dataset.py     # cleans and filters pairs → data/processed/clean_pairs.tsv
python analyze_data.py      # prints dataset statistics
python train_transliterator.py  # trains the model
```

The processed TSV files (`data/processed/`) are included in the repo so you can skip straight to training without re-downloading the dump.
