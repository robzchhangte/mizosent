# MizoSent

Sentence boundary detection (SBD) for Mizo (Lushai). MizoSent splits Mizo text into
sentences using a trained CRF classifier that is bundled with the package. It is
designed to handle periods that do not end a sentence, such as those in titles
(*Dr.*), name initials (*K.*), currency (*Rs.*) and number abbreviations (*No.*).

This repository accompanies the **MizoSBD** benchmark paper (ICON 2026).

## Installation

Requires Python 3.10 or later.

```bash
pip install mizosent
```

To train or run the other model types, install the extra dependencies:

```bash
pip install "mizosent[train]"
```

## Usage

### Python

```python
from mizosent import split_sentences, MizoSentenceSplitter

text = (
    "Dr. Lalthlengliana chuan thu a sawi a. "
    "K. Vanlalvena pawh a tel ve a ni. "
    "A hmun chu Aizawl a ni a, Rs. 500 an chawi a nih chu!"
)

for sentence in split_sentences(text):
    print("-", sentence)

# Class-based interface
sentences = MizoSentenceSplitter().split(text)
```

Output:

```text
- Dr. Lalthlengliana chuan thu a sawi a.
- K. Vanlalvena pawh a tel ve a ni.
- A hmun chu Aizawl a ni a, Rs. 500 an chawi a nih chu!
```

### Command line

Prints one sentence per line. Reads a file, or standard input if no file is given.

```bash
mizosent split input.txt -o sentences.txt
```

## Scope and limitations

- Sentences can only be split at `.`, `?`, `!`, `…`, or a quotation mark that
  directly follows one of them.
- The benchmark covers news, government and church text. The models have not been
  evaluated on social media, chat or other informal Mizo text.
- Like any classifier, the splitter can make mistakes.

## Resources

| Resource | Link |
|---|---|
| Code | https://github.com/robzchhangte/mizosent |
| Python package | https://pypi.org/project/mizosent/ |
| Dataset | https://huggingface.co/datasets/robzchhangte/mizosent |
| Models | https://huggingface.co/robzchhangte/mizosent |

## Citation

> **Placeholder:** the publisher, page numbers and link are still `TBA`. This entry
> will be updated when the paper is published.

```bibtex
@inproceedings{mizosbd2026,
  title     = {{MizoSBD}: A Sentence Boundary Detection Benchmark for a Low Resource
               {Tibeto-Burman} Language with Abbreviation Aware Evaluation},
  author    = {Lalramhluna, Robert and Dash, Sandeep Kumar and Pakray, Partha
               and {R. Lalruatfeli}},
  booktitle = {Proceedings of ICON 2026},
  year      = {2026},
  publisher = {TBA},
  pages     = {TBA},
  url       = {TBA}
}
```

## License

Code: [MIT License](LICENSE). The dataset has its own license; see its dataset card.
