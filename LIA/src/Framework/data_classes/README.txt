De acordo com o modelo de Entidade Relacionamento estabelecido nos diagramas do Drawio, as classes de entidade ficam nesta pasta. Cada arquivo mapeia para uma entidade do domínio e define a estrutura de dados persistida em JSONL.

Arquivos e entidades principais:

Entities/Complexity.py
  - ComplexityLevel: enum com simple, intermediate e complex
  - ReaderProfile: perfil de leitor com pesos de features e thresholds de percentil
  - ComplexityResult: resultado de análise de uma sentença (score, level, scores por feature, perfil)

entities/text_unit_data.py
  - TextUnit: unidade textual persistida em JSONL com texto original, texto processado, embeddings e morfologia
  - MorphologyData: TypedDict com pos_tags, lemma, tag, deps e verb_inflection; na prática também carrega tokens

entities/explanation_data.py
  - ExplanationUnit: registro de explicação lexical com id, text_unit_id, word, explanation e created_at
  - Serializa e deserializa via to_dict() / from_dict()

entities/SentenceRecord.py
  - SentenceRecord: sentença extraída com metadados de origem, corpus e split

entities/AuthorData.py
  - AuthorData: dados de autor associados a livros

entities/BookData.py
  - BookData: metadados de livro (título, autor, idioma, caminho do PDF)

entities/CorpusDxDy.py
  - DxDyCorpus: corpus final com frases difíceis (dx_pt), fáceis (dy_pt) e descartes

Regra geral: novas entidades do domínio entram aqui. Tipos auxiliares específicos de uma camada Instance ficam em LIA/src/Instance/data_classes/.
