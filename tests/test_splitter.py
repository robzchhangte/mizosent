import pytest
from mizosent import MizoSentenceSplitter, split_sentences

def test_basic_sentence_splitting():
    text = "Dr. Lalnuntluanga hi Aizawl-ah a cheng. He khua hi a nuam hle."
    expected = [
        "Dr. Lalnuntluanga hi Aizawl-ah a cheng.",
        "He khua hi a nuam hle."
    ]
    assert split_sentences(text) == expected

def test_nospace_joins():
    text = "Inhnukdawk.Kum 26-a upa a ni."
    expected = [
        "Inhnukdawk.",
        "Kum 26-a upa a ni."
    ]
    assert split_sentences(text) == expected

def test_class_based_splitter():
    splitter = MizoSentenceSplitter()
    text = "Vawiin hi June 22 a ni. Vety. Dept. hna thar an la."
    expected = [
        "Vawiin hi June 22 a ni.",
        "Vety. Dept. hna thar an la."
    ]
    assert splitter.split(text) == expected

def test_empty_input():
    assert split_sentences("") == []
    assert split_sentences("   ") == []
