import pytest
import json
from unittest.mock import MagicMock, patch
from src.Framework.processes.simplify.text_simplifier import TextSimplifier

class TestTextSimplifier:

    @patch("src.Framework.processes.simplify.text_simplifier.path.generate_path")
    def test_get_word_explanations_handles_malformed_llm_json(self, mock_path, sample_text_unit, tmp_path):
        # Point paths to local safe temp directory paths
        mock_path.return_value = tmp_path / "dummy.jsonl"
        
        # Seed an input file with a real TextUnit line 
        tu_file = tmp_path / "dummy.jsonl"
        with open(tu_file, "w") as f:
            f.write(json.dumps(sample_text_unit.to_dict()) + "\n")

        # Mock the LLM to return completely broken unstructured garbage
        mock_llm = MagicMock()
        mock_llm.llm_request.return_value = {
            "status": "success",
            "inference_payload": "NOT_VALID_JSON_STRING!!!"
        }

        simplifier = TextSimplifier(llm_processor=mock_llm)
        
        # Test pipeline execution isolation to ensure it catches errors and logged fields gracefully
        simplifier.get_word_explanations(book_id="test-uuid", batch_size=1)
        # Should drop out gracefully without leaking exceptions up the stack trace execution line