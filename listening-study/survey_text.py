"""Text shown to annotators in every HumanSignal task of the listening study: the labeling interface (two 1-5
questions with hover hints) and the instructions block at the top of each task. Single source for the annotator
tutorial (tutorial/build_tutorial.py) and the per-language surveys (surveys/build_surveys.py), so the two cannot
drift apart. Scripts import it with

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # listening-study/
    from survey_text import LABELING_CONFIG, instructions_html
"""
from __future__ import annotations

import html
import xml.etree.ElementTree as ET

INSTRUCTIONS_TEMPLATE = (
    "<p>You will hear a short speech clip in {language}, which may be a real recording or "
    "computer-generated, together with the text it is supposed to say. Listen to the whole clip, "
    "then answer two separate questions.</p>"
    "<p>Both use a scale from 1 to 5: 5 is the best score (completely natural, every word correct) and 1 "
    "the worst (completely unnatural, mostly wrong).</p>"
    "<p><strong>1. Naturalness</strong> is about how the voice sounds: does it sound like a real person "
    "speaking? Judge only the sound, not whether the words are correct.</p>"
    "{naturalness_scale}"
    "<p><strong>2. Intelligibility</strong> is about the words. Listen while reading the text: are all the "
    "words clear and the same as in the text? Look out for words that are unclear, wrong, missing, added or "
    "repeated, or cut off. A word that is pronounced as a different word, even a similar-sounding one, is a "
    "wrong word, and a word you cannot make out is an error, even if you can guess it from the text.</p>"
    "{intelligibility_scale}"
    "<p>Answer each question on its own: a natural voice can say the wrong words, and a poor voice can say "
    "the right words.</p>"
)


def instructions_html(language: str) -> str:
    """The block shown at the top of every task: the two questions, which end of the scale is good, and the
    meaning of each score, taken from the hover hints in LABELING_CONFIG so the two texts never drift apart."""
    scales = {}
    for choices in ET.fromstring(LABELING_CONFIG).iter("Choices"):
        items = "".join(f'<li><strong>{html.escape(c.get("value"))}:</strong> {html.escape(c.get("hint"))}</li>'
                        for c in choices.findall("Choice"))
        scales[choices.get("name")] = f"<ul>{items}</ul>"
    return INSTRUCTIONS_TEMPLATE.format(language=language, naturalness_scale=scales["naturalness"],
                                        intelligibility_scale=scales["intelligibility"])


# History. The Yoruba, Swahili and Hausa surveys deployed in November 2026 used shorter instructions and the
# intelligibility labels "1 - Hardly any", "2 - Only part of it", "3 - Most words", "4 - Almost every word",
# "5 - Every word", which 4 of 14 annotators read backwards (as "hardly any problems"). Those projects were left as
# they were; their files are kept in surveys/<Language>/. The labels below carry their own direction instead.


LABELING_CONFIG = """\
<View>
  <!-- Hide the auto-assigned hotkey hints ([1]..[0] superscripts) next to each option: they clash with
       the 1-5 scale values. The number keys still work; only the hint is hidden. -->
  <Style>
    .lsf-choice sup, .choice sup, .lsf-hint, sup.hint { display: none !important; }
  </Style>
  <HyperText name="instructions" value="$instructions_html" />

  <View style="background:#f5f5f5;border-left:4px solid #aaa;padding:10px 16px;margin:12px 0;border-radius:4px;">
    <Header value="Reference text" size="5" />
    <Text name="ref_text" value="$reference_text" />
  </View>

  <Audio name="audio" value="$audio_url" />

  <Header value="1. Naturalness: how natural does the voice sound, like a real person speaking? Judge only how it sounds, not whether the words are correct." size="4" />
  <Choices name="naturalness" toName="audio" choice="single" showInline="true" required="true">
    <Choice value="1 - Completely unnatural" hint="Severe distortion or garbling; barely sounds like speech." />
    <Choice value="2 - Unnatural" hint="Strong artifacts or very unnatural rhythm and intonation throughout; clearly not a person." />
    <Choice value="3 - Somewhat unnatural" hint="You can tell it is not a person, but it is not unpleasant to listen to." />
    <Choice value="4 - Mostly natural" hint="Small artifacts or slightly odd rhythm, noticeable only when listening closely." />
    <Choice value="5 - Completely natural" hint="Sounds like a real person speaking; no artifacts." />
  </Choices>

  <Header value="2. Intelligibility: are all the words clear and the same as in the text? Look out for words that are unclear, wrong, missing, added or repeated, or cut off." size="4" />
  <Choices name="intelligibility" toName="audio" choice="single" showInline="true" required="true">
    <Choice value="1 - Mostly wrong" hint="Most of the text is wrong or missing, it is a different sentence or a different language, or no words can be made out." />
    <Choice value="2 - Several errors" hint="Several words are unclear, wrong, missing or repeated, or part of the text is cut off or cannot be made out. You cannot follow the sentence without reading the text." />
    <Choice value="3 - Noticeable errors" hint="Some words are unclear, wrong, missing, added or repeated. You notice them, but you can still follow the sentence." />
    <Choice value="4 - Minor slip" hint="Nearly everything is clear and as in the text. One small problem that hardly gets in the way." />
    <Choice value="5 - Every word correct" hint="All words are clear and exactly the words in the text. Nothing is missing, added or changed." />
  </Choices>
</View>
"""
