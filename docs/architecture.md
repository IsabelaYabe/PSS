# Arquitetura do Sistema — Abordagem 3: Warm Start + Refinement

## Diagrama de Classes

```mermaid
classDiagram

    %% ─── Pré-processamento (existente) ───────────────────────────────────────
    namespace PreProcessamento {
        class PDFCutter {
            -_output_dir : Path | None
            +cut(input_pdf, page_spec, output_filename, output_dir) Path
            -__parse_page_spec(page_spec, num_pages) list[int]
            -__sanitize_page_spec(page_spec) str
        }

        class PDFSentenceExtractor {
            +ABBREVIATIONS : list[str]
            +DOT_PLACEHOLDER : str
            -_output_dir : Path | None
            +extract(input_pdf, output_filename, output_dir) Path
            +extract_many(input_pdfs, output_dir) list[Path]
            +extract_sentences(input_pdf) list[str]
            -__normalize_pdf_linebreaks(text) list[str]
            -__split_into_sentences(block) list[str]
            -__protect_abbreviations(text) str
            -__is_heading(line, line_number) bool
        }

        class pdf_utils {
            <<module>>
            +validate_input_pdf(input_pdf) Path
            +build_output_path(input_pdf, output_dir, suffix, extension) Path
        }
    }

    %% ─── Construção de corpus ────────────────────────────────────────────────
    namespace ConstrucaoCorpus {
        class ComplexityScorer {
            -_freq_list : dict[str, float]
            +score(sentence: str) float
            -_flesch_pt(sentence) float
            -_avg_word_length(tokens) float
            -_lexical_freq_score(tokens) float
        }

        class CorpusBuilder {
            -_scorer : ComplexityScorer
            -_threshold : float
            +build(sentences: list[str]) tuple[list[str], list[str]]
            -_score_all(sentences) list[tuple[str, float]]
        }
    }

    %% ─── Geração de pseudo-rótulos ───────────────────────────────────────────
    namespace PseudoRotulos {
        class PseudoLabelGenerator {
            -_client : Anthropic
            -_model : str
            +generate(sentence, tokens) list[str]
            -_get_complex_words(sentence) list[str]
            -_to_km_labels(tokens, complex_words) list[str]
        }

        class CWIDataset {
            -_data : list[dict]
            +__len__() int
            +__getitem__(idx) dict
            +from_json(path) CWIDataset
        }
    }

    %% ─── Modelos neurais ─────────────────────────────────────────────────────
    namespace ModelosNeurais {
        class Discriminator {
            -bert : BertModel
            -classifier : Linear
            +forward(input_ids, attention_mask) Tensor
            +train_epoch(dx_loader, dy_loader, optimizer) float
            +freeze() void
        }

        class EditPredictor {
            -bert : BertModel
            -classifier : Linear
            +forward(input_ids, attention_mask) Tensor
            +predict_km(sentence, tokenizer) list[str]
            +train_supervised_only(dataset, optimizer) float
            +train_adversarial_only(dataset, discriminator, optimizer) float
            -_supervised_loss(logits, labels) Tensor
            -_adversarial_loss(logits, discriminator, input_ids) Tensor
        }
    }

    %% ─── Geração de definições ───────────────────────────────────────────────
    namespace GeracaoDefinicoes {
        class ContextualDefinitionGenerator {
            -_client : Anthropic
            -_model : str
            +generate(sentence, word) str
            -_build_prompt(sentence, word) str
        }
    }

    %% ─── Orquestrador principal ──────────────────────────────────────────────
    class LexicalReadingSupport {
        -_extractor : PDFSentenceExtractor
        -_edit_predictor : EditPredictor
        -_def_generator : ContextualDefinitionGenerator
        +process_pdf(pdf_path) list[SentenceResult]
        +process_sentence(sentence) SentenceResult
    }

    class SentenceResult {
        +sentence : str
        +tokens : list[str]
        +labels : list[str]
        +definitions : dict[str, str]
    }

    %% ─── Relações ────────────────────────────────────────────────────────────
    PDFCutter ..> PDFSentenceExtractor : produz PDF cortado
    PDFSentenceExtractor ..> pdf_utils : usa
    PDFCutter ..> pdf_utils : usa

    ComplexityScorer --> CorpusBuilder : usada por
    CorpusBuilder --> Discriminator : fornece Dx e Dy
    PDFSentenceExtractor --> CorpusBuilder : fornece frases

    PseudoLabelGenerator --> CWIDataset : gera labels K/M
    CWIDataset --> EditPredictor : dados de treino (Fase 1)
    Discriminator --> EditPredictor : loss adversarial (Fase 2)

    LexicalReadingSupport --> PDFSentenceExtractor : extrai frases
    LexicalReadingSupport --> EditPredictor : prevê K/M
    LexicalReadingSupport --> ContextualDefinitionGenerator : gera definições
    LexicalReadingSupport --> SentenceResult : retorna
```

---

## Diagrama de Fluxo

```mermaid
flowchart TD

    subgraph FASE1["Fase 1 — Construção do corpus"]
        A1[PDF Machado de Assis] --> B1[PDFCutter]
        B1 --> C1[PDFSentenceExtractor]
        C1 --> D1[frases complexas brutas]

        A2[PDF Monteiro Lobato /\nPorSimples] --> C2[PDFSentenceExtractor]
        C2 --> D2[frases simples brutas]

        D1 --> E1[ComplexityScorer]
        D2 --> E2[ComplexityScorer]
        E1 -->|score alto| F1[Dx_pt]
        E1 -->|score baixo| DESCARTA1[descartado]
        E2 -->|score baixo| F2[Dy_pt]
        E2 -->|score alto| DESCARTA2[descartado]
    end

    subgraph FASE2["Fase 2 — Treino do Discriminador"]
        F1 -->|label = 1| G[Discriminator]
        F2 -->|label = 0| G
        G --> H[Discriminador treinado\nbce loss]
        H --> H2[CONGELA pesos]
    end

    subgraph FASE3["Fase 3 — Geração de pseudo-rótulos K/M"]
        F1 --> I[PseudoLabelGenerator\nvia LLM]
        I --> J["'quais palavras são difíceis?'"]
        J --> K[labels K/M por token]
        K --> L[CWIDataset\ncom labels fixos]
    end

    subgraph FASE4A["Fase 4a — Warm Start: Treino Supervisionado 5 epochs"]
        L -->|supervisionado| M1[EditPredictor]
        M1 --> N1["Loss = L_supervised only"]
    end

    subgraph FASE4B["Fase 4b — Refinement: Treino Adversarial 20 epochs"]
        H2 -->|congelado| M2[EditPredictor]
        M2 --> N2["Loss = L_adversarial only"]
    end

    subgraph FASE5["Fase 5 — Inferência"]
        O[frase nova] --> N2
        N2 --> P{token = M?}
        P -->|sim| Q[ContextualDefinitionGenerator\nvia LLM]
        P -->|não| R[manter token]
        Q --> S[definição contextual]
        R --> T[SentenceResult]
        S --> T
    end

    FASE1 --> FASE2
    FASE1 --> FASE3
    FASE2 --> FASE4A
    FASE3 --> FASE4A
    FASE4A --> FASE4B
    FASE4B --> FASE5
```

---

## Legenda das fases

| Fase | O que acontece | Classes envolvidas | Duração |
|---|---|---|---|
| 1 | Lê PDFs, extrai frases, separa complexas/simples por métrica | `PDFCutter`, `PDFSentenceExtractor`, `ComplexityScorer`, `CorpusBuilder` | — |
| 2 | Treina discriminador para distinguir estilo complexo/simples | `Discriminator` | ~5-10 epochs |
| 3 | LLM anota quais tokens de cada frase complexa são difíceis | `PseudoLabelGenerator`, `CWIDataset` | 1 pass |
| 4a | **Warm Start:** Treina Edit Predictor SÓ com supervisão (K/M labels) | `EditPredictor` | **5 epochs** |
| 4b | **Refinement:** Treina Edit Predictor SÓ com adversarial (Discriminador) | `EditPredictor`, `Discriminador` congelado | **20 epochs** |
| 5 | Para frases novas, prevê K/M e gera definições para tokens M | `LexicalReadingSupport`, `ContextualDefinitionGenerator` | — |

---

## Por que Warm Start + Refinement?

### Problema com GAN puro (só adversarial)
```
Epoch 1: marca tudo como M → Discriminador diz "simples" → perfeito demais
Epoch 5: marca tudo como K → Discriminador diz "complexo" → insuficiente
Epoch 20: diverge → instável
```

### Solução: Warm Start
```
Epochs 1-5 (Fase 4a): Learn from LLM labels (K/M)
    ↓ modelo aprende padrão esperado

Epochs 6-25 (Fase 4b): Refine com adversarial (sem labels)
    ↓ modelo ajusta para enganar discriminador
    ↓ mas começa de um ponto estável
```

### Resultado
- ✅ Estabilidade do treino supervisionado
- ✅ Flexibilidade do adversarial
- ✅ Melhor convergência

---

## Código ilustrativo do treino

```python
# Preparar dados e modelos
dataset = CWIDataset.from_json("cwi_labels.json")  # com labels K/M
discriminator = Discriminator().load_pretrained()
discriminator.freeze()

edit_predictor = EditPredictor()
optimizer = torch.optim.Adam(edit_predictor.parameters(), lr=1e-5)

# ─── Fase 4a: Warm Start ───────────────────────────────────────────
print("=== FASE 4a: Warm Start (Supervisionado) ===")
for epoch in range(5):
    loss = edit_predictor.train_supervised_only(
        dataset=dataset,
        optimizer=optimizer
    )
    print(f"Epoch {epoch+1}/5 - Loss supervisionado: {loss:.4f}")

# ─── Fase 4b: Refinement ───────────────────────────────────────────
print("\n=== FASE 4b: Refinement (Adversarial) ===")
for epoch in range(20):
    loss = edit_predictor.train_adversarial_only(
        dataset=dataset,
        discriminator=discriminator,
        optimizer=optimizer
    )
    print(f"Epoch {epoch+6}/25 - Loss adversarial: {loss:.4f}")

# ─── Fase 5: Inferência ────────────────────────────────────────────
print("\n=== FASE 5: Inferência ===")
sentence = "O magistrado deferiu a liminar após análise preliminar."
result = support_system.process_sentence(sentence)
print(result)
```

---

## Resumo das mudanças

**O que MUDA:**
- ✅ `EditPredictor` agora tem **dois métodos de treino distintos**:
  - `train_supervised_only()` — Fase 4a
  - `train_adversarial_only()` — Fase 4b
- ✅ `Discriminator` tem `freeze()` para congelá-lo após treino

**O que NÃO muda:**
- ❌ `PseudoLabelGenerator` continua igual
- ❌ `Discriminator` treina normal na Fase 2
- ❌ `CWIDataset` continua com labels

**Benefício:**
- Melhor estabilidade no treino
- Melhor convergência
- Código mais limpo (separação clara entre fases)
