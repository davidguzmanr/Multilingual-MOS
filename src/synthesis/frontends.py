"""Text front ends of our own single-speaker models, applied to the listening-test sentences exactly as to their training
transcripts (as the Hub model cards describe): the Japanese JSUT models (VITS, EveryVoice) read katakana (kana.py, pyopenjtalk),
the Korean KSS EveryVoice model reads conjoining jamo (Unicode NFD), the Indonesian INDspeech EveryVoice model reads the text as
written. A front end returns (model_input, unconverted): the text the model reads, and the letters or digits it could not
convert; the caller then drops anything the model was not trained on (its characters plus the punctuation marks that occurred
in training, `punctuation` below, as the cards' TRAINED sets) and saves the model input of every clip in model_input.csv.
Languages without a front end get the identity. The MMS checkpoints (vits.py) have their own tokenizers and do not use these.
"""
import unicodedata
from kana import convert as kana


def jamo(text):
    """Korean text -> conjoining jamo, as the KSS training transcripts (card of davidguzmanr/EveryVoice-KSS-Korean): whitespace
    collapsed, then NFD decomposes every syllable into its letters (각 = ᄀ ᅡ ᆨ). The result looks the same on screen but is
    about 2.5x longer. Digits and Latin letters are reported as unconverted: KSS wrote them out in Hangul, so the model has
    never seen them (none occur in the 34 Korean sentences)."""
    nfd = unicodedata.normalize("NFD", " ".join(text.split()))
    return nfd, [ch for ch in nfd if unicodedata.category(ch)[0] in "LN" and not 0x1100 <= ord(ch) <= 0x11FF]


def as_written(text):
    """Indonesian text as written, whitespace collapsed, as the INDspeech training transcripts (card of
    davidguzmanr/EveryVoice-INDspeech-Indonesian; case kept). Digits are reported as unconverted: the transcripts have none,
    numbers must be written out in words (none occur in the 34 Indonesian sentences)."""
    collapsed = " ".join(text.split())
    return collapsed, [ch for ch in collapsed if ch.isdigit()]


FRONTENDS = {   # fn: text -> (model_input, unconverted); punctuation: the marks seen in training, kept by the trained-symbol filter
    "Japanese": dict(fn=kana, punctuation=",.?!", name="pyopenjtalk 0.4.1 g2p katakana (src/synthesis/kana.py)"),
    "Korean": dict(fn=jamo, punctuation=",.?!", name="Unicode NFD conjoining jamo, whitespace collapsed (src/synthesis/frontends.py)"),
    "Indonesian": dict(fn=as_written, punctuation=",.?!-", name="text as written, whitespace collapsed (src/synthesis/frontends.py)"),
}


def frontend(language):
    """text -> (model_input, unconverted) for `language`; identity for languages without a front end."""
    return FRONTENDS[language]["fn"] if language in FRONTENDS else (lambda t: (t, []))


def frontend_name(language):
    """Short description for the params column of metadata.csv."""
    return FRONTENDS[language]["name"] if language in FRONTENDS else "none"


def trained_punctuation(language):
    """Punctuation marks that occurred in the model's training transcripts (the model card's TRAINED set)."""
    return set(FRONTENDS[language]["punctuation"]) if language in FRONTENDS else set()
