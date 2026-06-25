from typing import List
from functools import lru_cache
import sys
import spacy
from spacy import Language
from spacy.tokens import Doc

# Framework / Project imports
from src.Framework.data_classes.entities.text_unit_data import MorphologyData
from src.Framework.utils.logger import logger
from src.Framework.processes.simplify.text_processor import TextProcessor

spacy_text_processor = sys.modules[__name__]


class SpacyTextProcessor(TextProcessor):
    """SpaCy-based implementation of the TextProcessor NLP interface.

    Processes text strings to extract morphological, syntactic, and structural linguistic
    features. This processor wraps a spaCy pipeline model to parse text tokens and map
    them into standardized data schemas.

    Attributes:
        _nlp (Language): The underlying loaded spaCy pipeline model engine.
    """

    def __init__(
        self,
        model_name: str = "pt_core_news_lg",
    ) -> None:
        logger.info(f"Loading spaCy model '{model_name}'.")

        try:
            self._nlp: Language = spacy.load(model_name)
        except OSError:
            logger.warning(
                f"spaCy model '{model_name}' not found locally. Attempting automatic download..."
            )
            try:
                spacy.cli.download(model_name)
                self._nlp = spacy.load(model_name)
                logger.info(
                    f"spaCy model '{model_name}' downloaded and loaded successfully."
                )

            except Exception as download_exc:
                logger.exception(
                    f"Failed to automatically download and load spaCy model '{model_name}'."
                )
                raise RuntimeError(
                    f"spaCy model '{model_name}' could not be downloaded automatically. "
                    f"Please run 'python -m spacy download {model_name}' manually."
                ) from download_exc

        logger.info(f"spaCy model '{model_name}' ready for use.")

    @lru_cache(maxsize=20_000)
    def analyze(self, text: str) -> MorphologyData:
        """Method for parsing and extract a single isolated sentence morphology.

        This method acts as a cached pass-through to the core morphological engine.
        It does not alter database states or stream transactions from external files.

        Args:
            text: The input text payload string to evaluate.

        Returns:
            A populated MorphologyData object containing token mappings and syntax traits.
        """
        return self._extract_morphology(text)

    def _extract_morphology(self, text: str) -> MorphologyData:
        """Extracts descriptive morphology structures using the configured spaCy model pipeline.

        Tokenizes incoming strings, processes part-of-speech (POS) tags, tags dependencies,
        computes baseline lemmatization, and isolate features specifically tied to verbal
        and auxiliary syntax inflections.

        Args:
            text: The raw input text string to parse. None types are safely handled.

        Returns:
            MorphologyData: An data entity wrapper containing structured lists for tokens,
            pos_tags, lemmas, fine-grained tags, dependency mappings, and verbal inflections.
            All internal lists maintain strict positional alignment by index.
        """
        safe_text = "" if text is None else str(text)
        doc: Doc = self._nlp(safe_text)

        tokens: List[str] = []
        pos_tags: List[str] = []
        lemma: List[str] = []
        tag: List[str] = []
        deps: List[str] = []
        verb_inflection: List[str] = []

        for token in doc:
            tokens.append(token.text)
            pos_tags.append(token.pos_)
            lemma.append(token.lemma_)
            tag.append(token.tag_)
            deps.append(token.dep_)

            if token.pos_ in {"VERB", "AUX"}:
                morph_str = str(token.morph) if token.morph else ""
                verb_inflection.append(morph_str)
            else:
                verb_inflection.append("")

        return MorphologyData(
            tokens=tokens,
            pos_tags=pos_tags,
            lemma=lemma,
            tag=tag,
            deps=deps,
            verb_inflection=verb_inflection,
        )
