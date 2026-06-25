from enum import Enum

class PhenomenonKey(Enum):
    PASSIVE_VOICE = (
        "passive_voice", 
        "Converta construções de voz passiva (ex: 'foi feito por') para a voz ativa (ele fez tal coisa), mantendo o agente da ação claro."
    )
    NON_SBJ_VERB = (
        "non_sbj_verb", 
        "Identifique verbos onde o sujeito não está explícito ou é ambíguo e reestruture a frase para tornar o agente da ação claro. (ex: 'Levantou-se depressa' seria 'Se levantou depressa')"
    )
    COMPLEX_ADVERBIAL_PHRASE = (
        "complex_adverbial_phrase", 
        "Simplifique adjuntos adverbiais longos ou complexos, dividindo-os em conectores temporais ou causais mais diretos."
    )
    REFLEXIVE_VOICE = (
        "reflexive_voice", 
        "Identifique formas verbais reflexivas (ex: uso de 'se') e determine se podem ser simplificadas para uma forma ativa padrão sem perder o sentido."
    )
    TOPICALIZED = (
        "topicalized", 
        "Identifique frases onde o tópico foi movido para o início para ênfase e restaure a ordem padrão Sujeito-Verbo-Objeto para melhorar a clareza."
    )
    NON_INFINITIVE_VERB = (
        "non_infinitive_verb", 
        "Identifique locuções verbais complexas ou formas não infinitivas que possam ser substituídas por estruturas mais simples ou diretas."
    )

    def __init__(self, key_value: str, linguistic_prompt: str):
        self._value_ = key_value
        self.linguistic_prompt = linguistic_prompt

    @property
    def value(self):
        return self._value_