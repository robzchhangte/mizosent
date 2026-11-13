# MizoSent

A fast and accurate Sentence Boundary Detection (SBD) and Tokenizer for the Mizo language. It accurately splits sentences while properly preserving Mizo abbreviations, titles (Dr., Er., Rev.), name initials (K., R.), ordinals (No., Sl.), and currency (Rs.).

---

## Installation

```bash
pip install mizosent
```

---

## Usage

### Python API

```python
from mizosent import split_sentences, MizoSentenceSplitter

text = (
    "Dr. Lalthlengliana chuan thu a sawi a. "
    "K. Vanlalvena pawh a tel ve a ni. "
    "A hmun chu Aizawl a ni a, Rs. 500 an chawi a nih chu!"
)

# Simple function
sentences = split_sentences(text)
for s in sentences:
    print("-", s)

# Or class-based interface
splitter = MizoSentenceSplitter()
sentences = splitter.split(text)
```

---

## License

[MIT License](LICENSE)
