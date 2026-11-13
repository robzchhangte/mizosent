import pytest
from unittest.mock import patch
from mizosent.abbrev import get_gazetteer, is_protected

def test_gazetteer_fallback_without_dataset():
    # Force FileNotFoundError on mine_from_train
    with patch("mizosent.abbrev.mine_from_train", side_effect=FileNotFoundError("Dataset missing")):
        # Clear cache to force reload
        import mizosent.abbrev
        mizosent.abbrev._GAZETTEER = None
        gaz = get_gazetteer()
        assert len(gaz) > 100, "Gazetteer should have fallback mined abbreviations"
        assert "Rs" in gaz
        assert "Adv" in gaz
        assert "a.m" in gaz
        assert is_protected("Dr") is True
        assert is_protected("Aizawl") is False
