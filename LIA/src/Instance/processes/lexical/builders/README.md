# Lexical Builders

This package contains builders that transform raw lexical resources into standardized files used by the lexical package.

Builders are responsible for reading external or raw files, cleaning and normalizing entries, computing derived values, and saving outputs in predictable formats.

> **Note:** Configuration dataclasses (`BidermanSimpleWordsBuilderConfig`, `BidermanSimpleWordsBuildResult`, `BrwacFrequencyBuilderConfig`, `LemmaFrequencyEntry`) live in `src.Instance.data_classes.lexical_builders`. The builder classes themselves remain in this package.

## Purpose

The builders prepare lexical resources for the sentence complexity pipeline.

They should be used before running the default complexity feature setup, because the feature extractors expect standardized resource files.

## Package structure

```text
LIA/src/Instance/processes/lexical/builders/
├── biderman_simple_words_builder.py
├── brwac_frequency_builder.py
└── concreteness_lexicon_builder.py
```

## Builders

### `BidermanSimpleWordsBuilder`

File:

```text
biderman_simple_words_builder.py
```

Builds simple-word resources from Biderman's dictionary.

The input file is expected to contain one lexical item per row. The first column is read as the word or expression.

The builder separates entries into two outputs:

```text
simple_words_biderman.txt
simple_expressions_biderman.txt
```

Single alphabetic or hyphenated words are saved as simple words.

Examples of accepted simple words:

```text
abacate
abaixo-assinado
casa
```

Entries containing spaces are saved as simple expressions.

Examples:

```text
abaixo de
fim de semana
```

Default output paths used by the project:

```text
resources/lexical/simple_words_biderman.txt
resources/lexical/simple_expressions_biderman.txt
```

Example usage:

```python
from pathlib import Path

from src.Instance.processes.lexical.builders.biderman_simple_words_builder import (
    BidermanSimpleWordsBuilder,
)

builder = BidermanSimpleWordsBuilder()

result = builder.build(
    input_path=Path("resources/lexical/raw/list_biderman.txt"),
    words_output_path=Path("resources/lexical/simple_words_biderman.txt"),
    expressions_output_path=Path("resources/lexical/simple_expressions_biderman.txt"),
)

print(result.n_simple_words)
print(result.n_simple_expressions)
```

---

### `BrwacFrequencyBuilder`

File:

```text
brwac_frequency_builder.py
```

Builds a lemma frequency dictionary from the BrWaC corpus.

The builder reads a BrWaC vertical corpus file in compressed format:

```text
.vert.gz
```

It reconstructs sentences, processes them with spaCy, counts lemmas, and saves a frequency CSV.

Default output columns:

```text
lemma,count,fpm,zipf
```

Where:

```text
lemma
    Lowercased lemma extracted by spaCy.

count
    Absolute number of valid processed tokens.

fpm
    Frequency per million processed tokens.

zipf
    Log-scaled frequency computed as log10(fpm + 1.0).
```

Example usage:

```python
from pathlib import Path

from src.Instance.processes.lexical.builders.brwac_frequency_builder import (
    BrwacFrequencyBuilder,
)
from src.Instance.data_classes.lexical_builders import BrwacFrequencyBuilderConfig

config = BrwacFrequencyBuilderConfig(
    model_name="pt_core_news_lg",
    max_sentences=1000,
    batch_size=100,
    only_content_words=True,
)

builder = BrwacFrequencyBuilder(config=config)

builder.build(
    input_path=Path("resources/lexical/raw/brwac.vert.gz"),
    output_path=Path("resources/lexical/brwac_frequency.csv"),
)
```

The `only_content_words` option restricts counting to:

```text
NOUN
PROPN
VERB
ADJ
ADV
```

This is useful when the frequency lexicon is intended to support content-word complexity features.

Default output path used by the project:

```text
resources/lexical/brwac_frequency.csv
```

---

### `ConcretenessLexiconBuilder`

File:

```text
concreteness_lexicon_builder.py
```

Builds a standardized concreteness lexicon from a raw CSV file.

The default expected input columns are:

```text
palavra,m,dp
```

Where:

```text
palavra
    Word or lemma.

m
    Mean concreteness score.

dp
    Standard deviation.
```

The builder normalizes the word column, parses decimal values, assigns a concreteness label, and saves a standardized CSV.

Default output columns:

```text
lemma,concreteness_mean,concreteness_sd,label
```

The default threshold for the `concrete` label is:

```text
4.47
```

Scores below the threshold are labeled:

```text
abstract
```

Scores equal to or above the threshold are labeled:

```text
concrete
```

Example usage:

```python
from pathlib import Path

from src.Instance.processes.lexical.builders.concreteness_lexicon_builder import (
    ConcretenessLexiconBuilder,
    ConcretenessLexiconBuilderConfig,
)

config = ConcretenessLexiconBuilderConfig(
    word_column="palavra",
    mean_column="m",
    sd_column="dp",
    concrete_threshold=4.47,
)

builder = ConcretenessLexiconBuilder(config=config)

builder.build(
    input_path=Path("resources/lexical/raw/janczura_concreteness_raw.csv"),
    output_path=Path("resources/lexical/concreteness_janczura.csv"),
)
```

Default output path used by the project:

```text
resources/lexical/concreteness_janczura.csv
```

## Builder output flow

```text
raw lexical files
        ↓
builders
        ↓
standardized lexical files
        ↓
lexicon classes
        ↓
complexity feature extractors
```

Example:

```text
brwac.vert.gz
        ↓
BrwacFrequencyBuilder
        ↓
brwac_frequency.csv
        ↓
FrequencyLexicon
        ↓
LexicalRarityFeature
```

## Design decision

Builders are separated from lexicons.

A builder knows how to transform a raw resource.

A lexicon knows how to load and query a standardized resource.

This avoids coupling feature extractors to raw dataset formats.

## Error handling

Builders should fail early when required input files or columns are missing.

Common expected errors:

```text
FileNotFoundError
    Raised when the raw input file does not exist.

ValueError
    Raised when a CSV file has no header or required columns are missing.
```

## Testing

Recommended test location:

```text
tests/tests_lexical/
```

Suggested test files:

```text
test_biderman_simple_words_builder.py
test_brwac_frequency_builder.py
test_concreteness_lexicon_builder.py
```

The tests should verify:

* default configuration values;
* entry/result dataclasses;
* input validation;
* normalization;
* parsing;
* output file creation;
* CSV/TXT output format;
* skipped invalid rows;
* failure on missing files;
* builder behavior with small temporary input files.

For large resources such as BrWaC, tests should use tiny synthetic `.vert.gz` files instead of the real corpus.
