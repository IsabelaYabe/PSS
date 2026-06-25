import json
from collections import defaultdict
import json
from pathlib import Path
from uuid import UUID, uuid4
from datetime import datetime, timezone

# Framework / Project imports
from src.Framework.data_classes.entities.text_unit_data import TextUnit
from src.Framework.data_classes.entities.explanation_data import ExplanationUnit
from src.Framework.processes.shared.llm_model import TextLLM
from src.Framework.utils import path
from src.Framework.utils.logger import logger

# Instance imports, it expects that the LinguisticPhenomenom and Keys will be implemented by the Framework user
from src.Instance.data_classes.linguistic_phenomenon_data import LinguisticPhenomenom
from src.Instance.data_classes.phenomenon_keys import PhenomenonKey
from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor
from src.Instance.processes.train_word_explainer.difficulty_aware_explainer import DifficultyAwareExplainer
from src.Instance.processes.train_word_explainer.edit_predictor_word_detector import EditPredictorWordDetector


class TextSimplifier:
    """Handles updating and overwriting specific Book Text Units inside a master

    JSONL repository using a TextLLM processing strategy.
    """

    def __init__(self, llm_processor: TextLLM, model_dir: str | Path | None = None) -> None:
        """Initializes the simplifier with a concrete TextLLM processor engine.

        Args:
            llm_processor: LLM adapter used for text simplification and word explanation.
            model_dir: Path to the trained Edit Predictor model directory. Required for
                get_word_explanations; if None, that method will log an error and return.
        """
        self.llm_processor = llm_processor
        self.model_dir = Path(model_dir) if model_dir is not None else None

    def get_word_explanations(self, book_id: str) -> None:
        """Detect difficult word spans with Edit Predictor and generate explanations via LLM.

        For each TextUnit, runs the Edit Predictor to find difficult spans, then asks
        the LLM only to explain those spans — not to select them or rewrite the sentence.
        Saves ExplanationUnit records to the JSONL explanation file expected by the exporter.
        """
        logger.info(
            f"TextSimplifier: Starting word explanation routine for book_id: {book_id}"
        )

        if self.model_dir is None:
            logger.error(
                "TextSimplifier: model_dir not set — cannot run Edit Predictor. "
                "Pass model_dir to TextSimplifier.__init__."
            )
            return

        text_units_path = path.generate_path(
            file_type=path.FileType.TEXT_UNIT, book_id=book_id
        )
        explanations_path = path.generate_path(
            file_type=path.FileType.EXPLANATION, book_id=book_id
        )

        if not text_units_path.exists():
            logger.error(
                f"TextSimplifier: Text units file does not exist at: {text_units_path}"
            )
            return

        text_units = []

        try:
            with open(text_units_path, "r", encoding="utf-8") as infile:
                for line in infile:
                    if not line.strip():
                        continue

                    try:
                        data_dict = json.loads(line.strip())
                        unit = TextUnit.from_dict(data_dict)
                        text_units.append(unit)

                    except Exception as parse_error:
                        logger.error(
                            f"TextSimplifier: Skipping malformed TextUnit row: {parse_error}"
                        )
                        continue

        except Exception as read_error:
            logger.critical(
                f"TextSimplifier: Failed to read TextUnit JSONL file: {read_error}"
            )
            return

        if not text_units:
            logger.warning(f"TextSimplifier: No TextUnits found for book_id: {book_id}")
            return

        detector = EditPredictorWordDetector(
            model_dir=self.model_dir,
            text_processor=SpacyTextProcessor(),
            mask_threshold=0.70,
            max_length=128,
        )

        explainer = DifficultyAwareExplainer(llm=self.llm_processor)

        total_saved = 0

        try:
            explanations_path.parent.mkdir(parents=True, exist_ok=True)

            with open(explanations_path, "w", encoding="utf-8") as outfile:
                for text_unit in text_units:
                    sentence = (text_unit.processed or text_unit.original or "").strip()

                    if not sentence:
                        continue

                    try:
                        detection = detector.detect(sentence)
                    except Exception as detection_error:
                        logger.error(
                            f"TextSimplifier: Detection failed for unit {text_unit.id}: {detection_error}"
                        )
                        continue

                    if not detection.mask_spans:
                        continue

                    try:
                        explanation_result = explainer.explain(
                            sentence=sentence,
                            masked_sentence=detection.masked_sentence,
                            mask_spans=detection.mask_spans,
                        )
                    except Exception as explain_error:
                        logger.error(
                            f"TextSimplifier: LLM explanation failed for unit {text_unit.id}: {explain_error}"
                        )
                        continue

                    for explanation in explanation_result.explanations:
                        explanation_unit = ExplanationUnit(
                            id=uuid4(),
                            text_unit_id=text_unit.id,
                            word=explanation.word,
                            explanation=explanation.explanation,
                            created_at=datetime.now(timezone.utc),
                        )

                        outfile.write(
                            json.dumps(
                                explanation_unit.to_dict(),
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                        total_saved += 1

            logger.info(
                f"TextSimplifier: Saved {total_saved} word explanations to {explanations_path}"
            )

        except Exception as write_error:
            logger.critical(
                f"TextSimplifier: Failed to write explanation JSONL file: {write_error}"
            )

    def identify_linguistic_phenomenoms(self, tu: TextUnit) -> list:
        lp_object = LinguisticPhenomenom.check_for_phenomena(tu)
        return [lp_object]

    def simplify_text_units(self, book_id: str) -> None:
        """Filters out target text units matching book_id, passes them to the LLM,

        and overwrites the JSONL file with updated entries.
        """
        logger.info(
            f"TextSimplifier: Starting book simplification routine for book_id: {book_id}"
        )

        text_units = []

        text_units_path = path.generate_path(
            file_type=path.FileType.TEXT_UNIT, book_id=book_id
        )
        phenomena_file_path = path.generate_path(
            file_type=path.FileType.PHENOMENON, book_id=book_id
        )

        if not text_units_path.exists():
            logger.error(
                f"TextSimplifier: Text units file does not exist at: {text_units_path}"
            )
            return

        try:
            with open(text_units_path, "r", encoding="utf-8") as infile:
                for line in infile:
                    if not line.strip():
                        continue

                    try:
                        data_dict = json.loads(line.strip())
                        unit = TextUnit.from_dict(data_dict)
                        text_units.append(unit)

                    except Exception as parse_error:
                        logger.error(
                            f"TextSimplifier: Skipping malformed row during parse sequence: {parse_error}"
                        )
                        continue

        except Exception as read_error:
            logger.critical(
                f"TextSimplifier: Failed to read historical JSONL data file: {read_error}"
            )
            return

        try:
            logger.info(
                f"TextSimplifier: Identifying phenomena and writing to {phenomena_file_path}"
            )
            phenomena_map = {}

            with open(phenomena_file_path, "w", encoding="utf-8") as phen_file:
                for tu in text_units:
                    lp_list = self.identify_linguistic_phenomenoms(tu)
                    if lp_list:
                        lp_obj = lp_list[0]
                        phen_file.write(
                            json.dumps(lp_obj.to_dict(), ensure_ascii=False) + "\n"
                        )
                        phenomena_map[str(tu.id)] = lp_obj

            groups = defaultdict(list)

            for tu in text_units:
                lp_obj = phenomena_map.get(str(tu.id))
                if lp_obj:
                    signature = tuple(
                        getattr(lp_obj, key.value) for key in PhenomenonKey
                    )
                    groups[signature].append(tu)

            tu_lookup = {str(tu.id): tu for tu in text_units}

            for signature, units_in_group in groups.items():
                if not any(signature):
                    for tu in units_in_group:
                        tu.update_nlp_data(processed=tu.original)
                    continue
                sample_lp = phenomena_map[str(units_in_group[0].id)]

                active_phenomena_keys = [
                    key for key in PhenomenonKey if getattr(sample_lp, key.value, False)
                ]

                prompt = self.llm_processor.build_prompt_simplification(
                    units_in_group, active_phenomena_keys
                )

                response_dict = self.llm_processor.llm_request(prompt)

                raw_content = response_dict.get("inference_payload", "")

                if response_dict.get("status") != "success":
                    logger.info(f"TextSimplifier: Error for group {signature}")
                    continue
                if not raw_content:
                    logger.info(f"TextSimplifier: Empty response for group {signature}")
                    continue

                try:
                    clean_content = raw_content.strip()
                    parsed_data = json.loads(clean_content)
                    simplified_list = []

                    if isinstance(parsed_data, list):
                        simplified_list = parsed_data

                    elif isinstance(parsed_data, dict):
                        if "frase" in parsed_data:
                            simplified_list = [parsed_data]

                        else:
                            for key in [
                                "resultados",
                                "results",
                                "data",
                                "items",
                                "frase",
                            ]:
                                if key in parsed_data and isinstance(
                                    parsed_data[key], list
                                ):
                                    simplified_list = parsed_data[key]
                                    break

                            if not simplified_list:
                                values = list(parsed_data.values())
                                if (
                                    values
                                    and isinstance(values[0], dict)
                                    and "frase" in values[0]
                                ):
                                    simplified_list = values
                                elif values and all(isinstance(v, str) for v in values):
                                    simplified_list = [{"frase": v} for v in values]
                                else:
                                    logger.error(
                                        "Could not extract list from JSON object"
                                    )

                    else:
                        raise ValueError(
                            f"Unexpected JSON type: {type(parsed_data).__name__}"
                        )

                except json.JSONDecodeError as e:
                    logger.error(
                        f"TextSimplifier: Failed to parse JSON for group {signature}: {e}"
                    )
                    logger.debug(f"Raw content causing error: {raw_content}")
                    for tu in units_in_group:
                        tu.update_nlp_data(processed=tu.original)
                    continue

                for i, tu in enumerate(units_in_group):
                    if i < len(simplified_list):
                        item = simplified_list[i]

                        if isinstance(item, dict) and "frase" in item:
                            processed_text = item["frase"]
                            tu.update_nlp_data(processed=processed_text)
                        else:
                            logger.warning(
                                f"Item {i} missing 'frase' key or wrong type. Using original."
                            )
                            tu.update_nlp_data(processed=tu.original)
                    else:
                        logger.warning(
                            f"LLM returned fewer items ({len(simplified_list)}) than requested ({len(units_in_group)})."
                        )
                        logger.warn(f"LLM Returned: {raw_content}")
                        tu.update_nlp_data(processed=tu.original)
        except Exception as pipeline_error:
            logger.critical(
                f"TextSimplifier: Processing pipeline aborted execution abnormally: {pipeline_error}"
            )
            return

        try:
            logger.info(
                f"TextSimplifier: Compiling and saving updates to: {text_units_path}"
            )
            with open(text_units_path, "w", encoding="utf-8") as outfile:
                for updated_unit in text_units:
                    outfile.write(
                        json.dumps(updated_unit.to_dict(), ensure_ascii=False) + "\n"
                    )

            logger.info(
                f"TextSimplifier: Successfully completed compilation routine for book_id: {book_id}."
            )

        except Exception as write_error:
            logger.critical(
                f"TextSimplifier: Failed to write modifications to data storage safely: {write_error}"
            )
