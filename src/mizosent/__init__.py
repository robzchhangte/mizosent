import importlib.resources
from pathlib import Path
from typing import List

from mizosent.models.crf import CRFModel
from mizosent.candidates import Candidate, iter_candidates
from mizosent.data import Paragraph

__all__ = ["MizoSentenceSplitter", "split_sentences"]

class MizoSentenceSplitter:
    """Class-based interface for splitting Mizo sentences using a pre-trained CRF model."""
    
    def __init__(self, model_path: Path | str | None = None) -> None:
        if model_path is None:
            # Load default package model using importlib.resources
            ref = importlib.resources.files("mizosent.models") / "crf_model.pkl"
            with importlib.resources.as_file(ref) as path:
                self.model = CRFModel.load(path)
        else:
            self.model = CRFModel.load(Path(model_path))
            
    def split(self, text: str) -> List[str]:
        """Split Mizo text into sentences."""
        if not text.strip():
            return []
            
        # Wrap the whole text into a single Paragraph object with dummy boundaries
        para = Paragraph(para_id=0, text=text, boundary_offsets=[], boundary_chars=[])
        candidates = list(iter_candidates([para]))
        if not candidates:
            return [text.strip()]
            
        # Predict boundaries for candidates
        preds = self.model.predict(candidates)
        
        # Gather all candidate offsets that were predicted as boundaries
        boundary_offsets = [
            (c.char_offset, c.punct)
            for c, is_boundary in zip(candidates, preds)
            if is_boundary
        ]
        
        # Split the text
        sentences = []
        last_idx = 0
        for offset, punct in boundary_offsets:
            end_idx = offset + len(punct)
            sent = text[last_idx:end_idx].strip()
            if sent:
                sentences.append(sent)
            last_idx = end_idx
            
        if last_idx < len(text):
            sent = text[last_idx:].strip()
            if sent:
                sentences.append(sent)
                
        return sentences


_DEFAULT_SPLITTER = None


def split_sentences(text: str) -> List[str]:
    """Convenience function to split Mizo text into sentences using the default CRF model."""
    global _DEFAULT_SPLITTER
    if _DEFAULT_SPLITTER is None:
        _DEFAULT_SPLITTER = MizoSentenceSplitter()
    return _DEFAULT_SPLITTER.split(text)
