import pytest
from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor

class TestSpacyTextProcessor:

    @pytest.fixture(scope="class")
    def processor(self):
        # Using small model for fast pipeline testing execution execution
        return SpacyTextProcessor(model_name="pt_core_news_sm")

    def test_analyze_returns_token_aligned_morphology(self, processor):
        sample_sentence = "O cientista estuda o cérebro."
        morphology = processor.analyze(sample_sentence)

        # Ensure all structural lists match the length of tokens exactly
        num_tokens = len(morphology["tokens"])
        
        for field in processor.REQUIRED_MORPHOLOGY_FIELDS:
            assert field in morphology, f"Missing required field {field}"
            assert len(morphology[field]) == num_tokens, f"{field} is not token-aligned!"

    def test_validate_morphology_catches_mismatch(self, processor):
        malformed_morphology = {
            "tokens": ["A", "B"],
            "pos_tags": ["NOUN"], # Mismatching length!
            "lemma": ["A", "B"],
            "tag": ["A", "B"],
            "deps": ["A", "B"],
            "verb_inflection": ["", ""]
        }
        
        with pytest.raises(ValueError, match="Morphology fields must be token-aligned"):
            processor._validate_morphology(malformed_morphology)