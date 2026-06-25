# LIA

Framework Python para adaptação e simplificação de textos em português brasileiro. O projeto extrai frases de PDFs, detecta fenômenos morfológicos, simplifica sintaticamente via LLM, identifica palavras difíceis com um modelo BERT treinado e gera explicações contextuais — exportando um PDF acessível com fonte OpenDyslexic.

---

## Por onde começar — Notebooks

Todo o fluxo principal é executado por notebooks Jupyter na pasta `LIA/`. Rode-os na ordem abaixo:

### 1. `simplification_pipeline.ipynb` — Pipeline completo

O notebook principal. Processa um livro PDF de ponta a ponta:

| Passo | O que faz |
|---|---|
| 1 — Extração | Lê o PDF e salva as frases em JSONL |
| 2 — Processamento | Normaliza e extrai morfologia com spaCy |
| 3 — Simplificação sintática | Detecta fenômenos morfológicos e simplifica com o LLM |
| 4 — Explicações lexicais | Edit Predictor (BERT) detecta palavras difíceis; LLM explica cada uma |
| 5 — Exportação | Gera PDF com OpenDyslexic e glosas inline |


O trecho livro simplificado pode ser encontrado aqui: LIA\src\Instance\data\pdf_output\Mariana.pdf
---

### 2. `test_word_explanation_pipeline.ipynb` — Teste do pipeline de explicações

Valida o passo 4 isoladamente, em três etapas progressivas:

1. **Detector isolado** — Edit Predictor classifica tokens como KEEP/MASK sem chamar o LLM
2. **Explainer isolado** — LLM explica apenas os spans detectados, sem reescrever a frase
3. **Pipeline integrado** — `TextSimplifier.get_word_explanations()` sobre um livro real

Use este notebook para verificar a qualidade das explicações ou depurar o modelo.

---

### 3. `test_sentences_simplifications.ipynb` — Re-simplificação manual

No passo 3, as frases modificadas pelo framework são expostas.

---

## Setup

```powershell
cd LIA
pip install -e .
pip install -r requirements.txt
python -m spacy download pt_core_news_lg
```

Crie o arquivo `LIA/.env`:

```text
MODEL_API_KEY=<chave-groq>
MODEL_NAME=llama-3.3-70b-versatile
MODEL_TEMP=0
MODEL_MAX_TOKENS=4096
```

O modelo Edit Predictor deve estar em:

```text
resources/train_word_explainer/models/edit_predictor_test/
```

---

## Arquitetura

```text
LIA/src/Framework   → contratos, entidades e fluxos genéricos
LIA/src/Instance    → implementações concretas (spaCy, Groq, léxicos, BERT)
resources/          → léxicos, datasets, corpus e modelos treinados
tests/              → testes por domínio funcional
```

### Entidades principais

| Entidade | Arquivo | Descrição |
|---|---|---|
| `TextUnit` | `entities/text_unit_data.py` | Frase com original, processado e morfologia |
| `ExplanationUnit` | `entities/explanation_data.py` | Explicação de uma palavra difícil vinculada a um TextUnit |
| `ComplexityResult` | `Entities/Complexity.py` | Score e nível de complexidade de uma frase |
| `MorphologyData` | `entities/text_unit_data.py` | TypedDict: pos_tags, lemma, deps, verb_inflection, tokens |

### Detecção de fenômenos morfológicos (passo 3)

`LinguisticPhenomenom` lê a morfologia do spaCy e aplica heurísticas para detectar 6 fenômenos. Frases sem nenhum fenômeno **não chegam ao LLM** — recebem `processed = original`.

| Fenômeno | Como é detectado |
|---|---|
| Voz passiva | `nsubj:pass` ou AUX (ser/estar/ficar) + VERB participial |
| Inversão sujeito-verbo | `nsubj` ocorre depois do `ROOT` na sequência de tokens |
| Locução adverbial complexa | `advcl`, `mark`, locuções no início, conjunção adverbial inicial |
| Voz reflexiva | `expl` com pronome reflexivo, ou pronome como `obj`/`iobj` |
| Topicalização | Primeiro token não-pontuação com dep `obj`, `obl` ou `nmod` |
| Verbo em forma complexa | `Tense=Fut+Fin` (futuro sintético), `Tense=Pqp` ou `Mood=Imp` |

### Features de complexidade

| Feature | Peso padrão | O que mede |
|---|---|---|
| `PortugueseFleschFeature` | 0.40 | Legibilidade adaptada ao português |
| `ContentDensityFeature` | 0.30 | Razão palavras de conteúdo / função |
| `LexicalRarityFeature` | 0.10 | Raridade por frequência no brWaC |
| `SimpleWordRatioFeature` | 0.20 | Proporção de palavras simples (Biderman) |

Perfil padrão: `DYSLEXIA_SUPPORT_PROFILE` (`LIA/src/Instance/processes/complexity/reader_profiles.py`).

---

## Pontos de Atenção

- **Caminhos de recursos:** use `resources/...` (raiz do repositório), não `LIA/resources/...`
- **`model_dir` no passo 4:** se não for passado ao `TextSimplifier`, `get_word_explanations` é pulado silenciosamente com log de erro
- **Thresholds são percentis nos builders** — não cortes absolutos de score
- **`feature.name` precisa estar em `ReaderProfile.weights`** — o scorer valida isso e falha se a chave estiver faltando
- **Frases sem fenômenos não chegam ao LLM** no passo 3 — use `fix_unchanged_simplifications.ipynb` para re-simplificá-las
- **`build_sentence_split_dataset.py` é legado** — usa caminhos antigos; prefira `build_scored_sentence_dataset.py`

---

## Construção de Léxicos e Corpus (scripts)

Esses scripts são pré-requisito para o scorer de complexidade:

```powershell
# Frequência de lemas (BrWaC)
python -m LIA.src.Instance.scripts.build_brwac_frequency `
  --input resources/lexical/raw/brwac.vert.gz `
  --output resources/lexical/brwac_frequency.csv `
  --only-content-words

# Lista de palavras simples (Biderman)
python -m LIA.src.Instance.scripts.build_simple_words_from_biderman `
  --input resources/lexical/raw/list_biderman.txt `
  --words-output resources/lexical/simple_words_biderman.txt `
  --expressions-output resources/lexical/simple_expressions_biderman.txt

# Dataset pontuado
python -m LIA.src.Instance.scripts.build_scored_sentence_dataset `
  --complex-corpus-file resources/datasets/obra_completa_machado_de_assis.pdf `
  --simple-corpus-file resources/datasets/adapt2kids_metrics.tsv `
  --reader-profile dyslexia --label-scope split
```

---

## Testes

```powershell
pytest                                 # todos os testes
pytest tests/tests_complexity_feature  # features de complexidade
pytest tests/tests_lexical             # léxicos
pytest tests/tests_dataset             # builders de dataset
```
