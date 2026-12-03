"""Japanese text front end for the JSUT models (davidguzmanr/VITS-JSUT-Japanese, davidguzmanr/EveryVoice-JSUT-Japanese):
kanji/kana text -> katakana as pronounced (pyopenjtalk), with the Japanese punctuation mapped to ASCII marks. Both models were
trained on transcripts converted by this exact function (their Hub repos ship it as code/kana.py), so the listening-test
sentences must go through it too: kanji and hiragana are not in their vocabulary. pyopenjtalk writes the pronunciation, not the
spelling: particles は/へ come out as ワ/エ, long vowels as ー, numbers and Latin letters are read out (100 -> ヒャク,
NHK -> エヌエイチケイ). Use pyopenjtalk 0.4.1, the version the training transcripts were converted with (pyopenjtalk-plus
uses another dictionary and reads some words differently).

    python src/synthesis/kana.py "木曜日、停戦会談は、何の進展もないまま終了しました。"
"""
import re, sys, unicodedata

# pauses and sentence intonation: the only phrase boundaries the models see, since Japanese has no spaces
PUNCT = {"、": ",", "，": ",", "。": ".", "．": ".", "？": "?", "！": "!", "…": ",", "―": ",", "—": ","}
KANA = re.compile(r"[ァ-ヺー]")          # katakana U+30A1-U+30FA and the long-vowel mark U+30FC
KEEP = re.compile(r"[ァ-ヺー,.?!]")


def convert(text):
    """(kana, unconverted): the katakana pronunciation of `text` with ASCII punctuation, and the letters or digits pyopenjtalk
    could not read (e.g. a kanji missing from its dictionary), which are dropped from the kana. Brackets, middle dots, spaces
    and symbols carry no sound and are dropped silently."""
    import pyopenjtalk                                                # lazy: only Japanese needs it (and its dictionary download)
    raw = "".join(PUNCT.get(ch, ch) for ch in pyopenjtalk.g2p(text, kana=True))
    unconverted = [ch for ch in raw if not KEEP.match(ch) and unicodedata.category(ch)[0] in "LN"]
    return "".join(ch for ch in raw if KEEP.match(ch)), unconverted


def to_kana(text):
    return convert(text)[0]


if __name__ == "__main__":
    for t in sys.argv[1:]:
        kana, bad = convert(t)
        print(f"{t}\n  -> {kana}" + (f"\n  unconverted: {''.join(bad)}" if bad else ""))
