from __future__ import annotations
import json
from datetime import datetime, timezone
from typing import Dict, Any, Set, Optional, List
from uuid import UUID, uuid4

# Framework / Project imports
from src.Instance.data_classes.phenomenon_keys import PhenomenonKey
from src.Framework.data_classes.entities.text_unit_data import TextUnit, MorphologyData
from src.Framework.utils.logger import logger


class LinguisticPhenomenom:
    """Represents a structural record of identified complex linguistic phenomena for a TextUnit.

    Contains optimized evaluation routines designed to parse morphological structures
    and identify language-specific grammatical markers (optimized for Portuguese structures)
    such as passive voice, complex adverbial layouts, topicalization, and non-infinitive variations.

    Attributes:
        id (UUID): Unique identifier matching this specific evaluation execution state.
        text_unit_id (UUID): Associated text segment entity identifier.
        created_at (datetime): Timezone-aware creation timestamp tracking record generation.
        passive_voice (bool): True if passive voice constructions are detected.
        non_sbj_verb (bool): True if inverted syntax sequences (e.g., Verb-Subject) are found.
        complex_adverbial_phrase (bool): True if advanced adverbial transitions are verified.
        reflexive_voice (bool): True if self-referencing clitic pronouns are tracked.
        topicalized (bool): True if fronted sentence element emphasis patterns are present.
        non_infinitive_verb (bool): True if complex finite verb inflections are encountered.
    """

    def __init__(
        self,
        id: UUID,
        text_unit_id: UUID,
        created_at: datetime,
        passive_voice: bool = False,
        non_sbj_verb: bool = False,
        complex_adverbial_phrase: bool = False,
        reflexive_voice: bool = False,
        topicalized: bool = False,
        non_infinitive_verb: bool = False,
    ):
        self.id = id
        self.text_unit_id = text_unit_id
        self.created_at = created_at

        # Linguistic Phenomenons identified - Portuguese Specific Structure
        self.passive_voice = passive_voice
        self.non_sbj_verb = non_sbj_verb
        self.complex_adverbial_phrase = complex_adverbial_phrase
        self.reflexive_voice = reflexive_voice
        self.topicalized = topicalized
        self.non_infinitive_verb = non_infinitive_verb

    # =========================================================================
    # CLASS SPECIFIC METHODS
    # =========================================================================
    @classmethod
    def check_for_phenomena(cls, text_unit: TextUnit) -> LinguisticPhenomenom:
        """Analyzes a TextUnit entity data layout to identify complex grammatical forms.

        Extracts underlying morphology token structures and pipes them sequentially through
        specialized internal static heuristics to build a categorized evaluation record.

        Args:
            text_unit: A populated TextUnit model object housing active morphology matrices.

        Returns:
            LinguisticPhenomenom: A populated analytics state entity. If morphology
            properties are completely empty, a blank fallback structure is generated.
        """
        morph = text_unit.morphology

        if morph is None:
            logger.info(
                f"LinguisticPhenomenonData: Failed to load morphology for {text_unit.id}"
            )
            return cls.new(text_unit_id=text_unit.id)

        return cls(
            id=uuid4(),
            text_unit_id=text_unit.id,
            created_at=datetime.now(timezone.utc),
            passive_voice=cls._check_passive_voice(morph),
            non_sbj_verb=cls._check_non_sbj_verb(morph),
            complex_adverbial_phrase=cls._check_complex_adverbial_phrase(
                morph, text_unit.original
            ),
            reflexive_voice=cls._check_reflexive_voice(morph),
            topicalized=cls._check_topicalization(morph),
            non_infinitive_verb=cls._check_non_infinitive_verb(morph),
        )

    def get_detected_phenomena(self) -> Set[PhenomenonKey]:
        """Gathers all traits classified as True within the instance.

        Returns:
            A set containing PhenomenonKey enumerators reflecting active boolean tags.
        """
        return {key for key in PhenomenonKey if getattr(self, key.value, False)}

    # =========================================================================
    #  STATE MUTATION & SERIALIZATION
    # =========================================================================
    def change_phenomena(self, phenomenon_name: str) -> None:
        """Toggles a designated boolean property status based on its string key name.

        Args:
            phenomenon_name: Target attribute label to modify.

        Raises:
            AttributeError: If the input name does not correspond to a valid boolean property.
        """
        attr_name = phenomenon_name.strip().lower()

        if hasattr(self, attr_name) and isinstance(getattr(self, attr_name), bool):
            current_value = getattr(self, attr_name)
            setattr(self, attr_name, not current_value)
            self.touch()
        else:
            raise AttributeError(
                f"'{attr_name}' is not a valid boolean phenomenon in this class."
            )

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LinguisticPhenomenom:
        """Factory constructor initializing an instance from structured dictionary map states.

        Args:
            data: Data map layout typically loaded from a serialized JSON file stream.

        Returns:
            LinguisticPhenomenom: A fully constructed data object matching history logs.
        """
        return cls(
            id=UUID(data["id"]),
            text_unit_id=UUID(data["text_unit_id"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            passive_voice=data.get("passive_voice", False),
            non_sbj_verb=data.get("non_sbj_verb", False),
            complex_adverbial_phrase=data.get("complex_adverbial_phrase", False),
            reflexive_voice=data.get("reflexive_voice", False),
            topicalized=data.get("topicalized", False),
            non_infinitive_verb=data.get("non_infinitive_verb", False),
        )

    @classmethod
    def new(cls, text_unit_id: UUID) -> LinguisticPhenomenom:
        """Factory constructor spinning up an unflagged instance tied to a TextUnit context.

        Args:
            text_unit_id: Unique relational ID linking back to the raw source segment.

        Returns:
            LinguisticPhenomenom: A fresh record containing empty boolean property fields.
        """
        return cls(
            id=uuid4(),
            text_unit_id=text_unit_id,
            created_at=datetime.now(timezone.utc),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "text_unit_id": str(self.text_unit_id),
            "created_at": self.created_at.isoformat(),
            "passive_voice": self.passive_voice,
            "non_sbj_verb": self.non_sbj_verb,
            "complex_adverbial_phrase": self.complex_adverbial_phrase,
            "reflexive_voice": self.reflexive_voice,
            "topicalized": self.topicalized,
            "non_infinitive_verb": self.non_infinitive_verb,
        }

    def __repr__(self) -> str:
        return (
            f"LinguisticPhenomenom(id={self.id!r}, text_unit_id={self.text_unit_id!r}, "
            f"passive_voice={self.passive_voice}, created_at={self.created_at!r})"
        )

    def __str__(self) -> str:
        return f"Linguistic Phenomenom - TextUnit: {self.text_unit_id}, ID: {self.id}"

    # =========================================================================
    #  LINGUISTIC PHENOMENOM DETECTION
    # =========================================================================
    @staticmethod
    def _check_passive_voice(morph_data: MorphologyData) -> bool:
        """Determines if a syntactic chunk contains a passive construction.

        Checks for either an explicit standard passive dependency (`nsubj:pass`) or a classic
        periphrastic verbal layout containing standard auxiliary stems followed closely
        by participial verbal modifiers.

        Args:
            morph_data: The target sentence token dictionary map to evaluate.

        Returns:
            True if passive formatting parameters match internal rules.
        """
        pos_tags = morph_data.get("pos_tags") or morph_data.get("tag") or []
        lemma = morph_data.get("lemma") or []
        deps = morph_data.get("deps") or []
        verb_inflection = morph_data.get("verb_inflection") or []

        n = len(pos_tags)
        auxiliares_passiva = {"ser", "estar", "ficar"}

        # 1. Procura por sujeito paciente (nsubjpass)
        if "nsubj:pass" in deps:
            return True

        # 2. Procura sequência: AUX (ser/estar/ficar) + VERB (particípio)
        for i in range(n):
            if pos_tags[i] == "AUX" and lemma[i] in auxiliares_passiva and i + 1 < n:
                if pos_tags[i + 1] == "VERB":
                    inflection = (
                        verb_inflection[i + 1] if i + 1 < len(verb_inflection) else ""
                    )
                    if isinstance(inflection, list) and "Part" in inflection:
                        return True
                    elif isinstance(inflection, str) and "Part" in inflection:
                        return True
        return False

    @staticmethod
    def _check_non_sbj_verb(morph_data: MorphologyData) -> bool:
        """Evaluates whether sentence syntax sequences match inverted layout patterns.

        Identifies cases where an explicit nominal subject (`nsubj`) is placed downstream
        following the main sentence dependency head root (`ROOT`).

        Args:
            morph_data: Structural token dictionary tracking baseline metrics.

        Returns:
            True if subject inversion conditions are present.
        """
        deps = morph_data.get("deps") or []
        pos_root = None
        pos_nsubj = None

        for i, dep in enumerate(deps):
            if dep == "ROOT":
                pos_root = i
            elif dep == "nsubj":
                pos_nsubj = i

        if pos_root is None or pos_nsubj is None:
            return False

        return pos_nsubj > pos_root

    @staticmethod
    def _check_complex_adverbial_phrase(
        morph_data: MorphologyData, texto_original: str
    ) -> bool:
        """Scans for multi-word or displaced adverbial clause elements.

        Evaluates syntax rules by searching for explicit adverbial clause relations (`advcl`),
        displaced logical connectors, structural marker links (`mark`), matching multi-word
        lexical subsets, or formal sentence-initial temporal modifiers.

        Args:
            morph_data: Structural metadata tracking grammar constraints.
            texto_original: Normalized baseline text characters used for sub-phrase lookups.

        Returns:
            True if any complex adverbial layout triggers matches.
        """
        deps = morph_data.get("deps") or []
        lemma = morph_data.get("lemma") or []
        pos_tags = morph_data.get("pos_tags") or []

        # 1. Orações Adverbiais Complexas
        if "advcl" in deps:
            return True

        # 2. Locuções Adverbiais Deslocadas
        locucoes_adverbiais = {
            "de repente",
            "em geral",
            "por exemplo",
            "de vez em quando",
            "em primeiro lugar",
            "por outro lado",
            "ao mesmo tempo",
            "de modo geral",
            "de certa forma",
            "de alguma maneira",
        }

        texto_lower = texto_original.lower().strip()
        for loc in locucoes_adverbiais:
            if texto_lower.startswith(loc):
                return True

        # 3. Adjuntos com MARK
        if "mark" in deps:
            return True

        # 4. Advérbios Longos ou Complexos
        adverbios_longos = {
            "rapidamente",
            "facilmente",
            "provavelmente",
            "possivelmente",
        }

        for i, pos in enumerate(pos_tags):
            if pos == "ADV" and i < len(lemma):
                if lemma[i] in adverbios_longos:
                    if i == 0 or (i > 0 and pos_tags[i - 1] in {"PUNCT", "CCONJ"}):
                        return True

        # 5. Conjunção Adverbial no início
        conj_adverbiais_inicio = {
            "quando",
            "enquanto",
            "embora",
            "apesar",
            "caso",
            "se",
        }
        if lemma and lemma[0] in conj_adverbiais_inicio:
            return True

        return False

    @staticmethod
    def _check_reflexive_voice(morph_data: MorphologyData) -> bool:
        """Determines if a pronominal element reflects reflexive verb properties.

        Scans for diagnostic expletive dependencies (`expl`), explicit reflexive pronoun stems
        functioning as objects, or structural pronoun markers that accompany
        pronominal verbal strings.

        Args:
            morph_data: Grammar token metadata object components.

        Returns:
            True if reflexive voice markers are successfully parsed.
        """
        deps = morph_data.get("deps") or []
        pos_tags = morph_data.get("pos_tags") or []
        lemma = morph_data.get("lemma") or []
        tag = morph_data.get("tag") or []

        pronomes_reflexivos = {
            "se",
            "me",
            "te",
            "nos",
            "vos",
            "si",
            "consigo",
            "vós",
            "nós",
        }

        # 1. Verifica dependência 'expl'
        for i, dep in enumerate(deps):
            if dep == "expl" and i < len(lemma):
                if lemma[i] in pronomes_reflexivos:
                    return True

        # 2. Verifica pronomes como objeto direto/indireto
        for dep, pos, lem in zip(deps, pos_tags, lemma):
            if dep in {"obj", "iobj"} and pos == "PRON" and lem in pronomes_reflexivos:
                return True

        # 3. Verifica verbos pronominais
        for i, t in enumerate(tag):
            if t == "PRON" and i < len(lemma) and lemma[i] in pronomes_reflexivos:
                if i + 1 < len(tag) and tag[i + 1].startswith("V"):
                    return True

        return False

    @staticmethod
    def _check_topicalization(morph_data: MorphologyData) -> bool:
        """Identifies fronted sentence variations that alter baseline constituent focus.

        Flags structures starting with non-standard modifiers (like standalone objects,
        oblique clauses, or nominal modifiers), fronted isolated adverbs followed by
        punctuation breaks, or instances where a subject follows a root verb.

        Args:
            morph_data: Target structural tokens tracking dependencies.

        Returns:
            True if topicalization style heuristics trigger successfully.
        """
        deps = morph_data.get("deps") or []
        pos_tags = morph_data.get("pos_tags") or []

        if not deps:
            return False

        primeiro_token_idx = 0
        for i, pos in enumerate(pos_tags):
            if pos != "PUNCT":
                primeiro_token_idx = i
                break

        if primeiro_token_idx >= len(deps):
            return False

        primeira_dep = deps[primeiro_token_idx]

        if primeira_dep in {"obj", "obl", "nmod"}:
            return True

        if primeira_dep == "advmod" and primeiro_token_idx == 0:
            if (
                len(pos_tags) > primeiro_token_idx + 1
                and pos_tags[primeiro_token_idx + 1] == "PUNCT"
            ):
                return True

        # 1. Sujeito após o verbo
        pos_root = None
        pos_nsubj = None
        for i, dep in enumerate(deps):
            if dep == "ROOT":
                pos_root = i
            elif dep == "nsubj":
                pos_nsubj = i

        if pos_root is not None and pos_nsubj is not None and pos_nsubj > pos_root:
            if deps[primeiro_token_idx] != "nsubj":
                return True

        return False

    @staticmethod
    def _check_non_infinitive_verb(morph_data: MorphologyData) -> bool:
        """Evaluates whether verb inflections use complex finite or mood properties.

        Screens specifically for grammatical configurations that introduce cognitive reading
        overhead, such as the synthetic future indicative (`Tense=Fut` with finite bounds),
        pluperfect indicative forms (`Tense=Pqp`), or imperative mood shifts (`Mood=Imp`).

        Args:
            morph_data: Morphology metadata mappings describing text constraints.

        Returns:
            True if complex mood or tense inflections match filtering properties.
        """
        verb_inflection = morph_data.get("verb_inflection") or []
        pos_tags = morph_data.get("pos_tags") or []

        for i, flexao in enumerate(verb_inflection):
            if not flexao or (i < len(pos_tags) and pos_tags[i] != "VERB"):
                continue
            # Futuro do presente com forma finita
            if "Tense=Fut" in flexao and "VerbForm=Fin" in flexao:
                return True
            # Preterio mais que perfeito
            if "Tense=Pqp" in flexao:
                return True
            # Imperativo
            if "Mood=Imp" in flexao:
                return True

        return False
