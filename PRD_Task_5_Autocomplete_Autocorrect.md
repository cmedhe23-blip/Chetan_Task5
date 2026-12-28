# PRD: Task 5 - Autocomplete & Autocorrect System

## 1. Overview
**Project Name:** Autocomplete & Autocorrect System  
**Task Number:** Task 5  
**Category:** Natural Language Processing (NLP)  
**Complexity Level:** Advanced  
**Estimated Duration:** 12-16 hours

## 2. Business Objective
Build an intelligent text prediction and correction system that:
1. **Autocomplete:** Suggests next-word completions based on user input (n-gram language models)
2. **Autocorrect:** Detects and corrects spelling errors using dictionary lookup and edit distance algorithms

This system mimics core features of smartphone keyboards and text editors, improving typing efficiency and accuracy.

## 3. Problem Statement
Develop two interconnected NLP systems:

### Part A: Autocomplete
Given a text prefix (e.g., "good"), predict the top 3 most likely next words using:
- Bigram language model (2-word context)
- Trigram language model (3-word context)
- Interpolated trigram model (combining unigram, bigram, trigram probabilities)

### Part B: Autocorrect
Given a misspelled word (e.g., "speling"), suggest the correct word ("spelling") using:
- Pre-built spell checker library (`pyspellchecker`)
- Custom corpus-based corrector with Damerau-Levenshtein edit distance

## 4. Dataset Specifications

### Source
- **Location:** `data/nltk_data/corpora/gutenberg/`
- **Origin:** Project Gutenberg classic literature
- **Books Used:** 6 texts (customizable)
  - `austen-emma.txt` (Jane Austen)
  - `shakespeare-hamlet.txt` (Shakespeare)
  - `melville-moby_dick.txt` (Melville)
  - `chesterton-brown.txt` (G.K. Chesterton)
  - `carroll-alice.txt` (Lewis Carroll)
  - `whitman-leaves.txt` (Walt Whitman)

### Corpus Statistics
- **Total Characters:** ~4.48 million
- **Total Words:** ~850,000 (approximate)
- **Unique Words:** ~25,000-30,000 (after lowercasing)
- **Language:** English (19th-century literary style)

### NLTK Data Requirements
- **Required Downloads:**
  - `nltk.download('gutenberg')`
  - `nltk.download('punkt')`
  - `nltk.download('stopwords')`

## 5. Success Criteria

### Autocomplete Metrics
1. **Recall@3:** ≥ 0.15 (15% of test samples have correct next word in top 3 predictions)
   - Target: Bigram ≈ 0.22, Interpolated Trigram ≈ 0.20
2. **Perplexity:** Lower is better (measure of model confidence)
3. **Qualitative:** Sensible suggestions for common phrases

### Autocorrect Metrics
1. **Accuracy:** ≥ 90% on custom test typo dataset (20-25 typos)
   - Target: `pyspellchecker` ≈ 94%, Custom corrector ≈ 85%
2. **Top-1 Correction Rate:** Correct word appears as first suggestion
3. **Edit Distance Accuracy:** Correct words within edit distance ≤ 2

### Qualitative Goals
- Interpretable model comparison (bigram vs. trigram vs. interpolated)
- Clear explanation of smoothing techniques (Laplace, interpolation)
- Real-world applicability demonstration

## 6. Technical Requirements

### Part A: Autocomplete System

#### 1. Data Preprocessing
- Load 6 Gutenberg texts
- Tokenize into words using NLTK `word_tokenize`
- Lowercase all tokens
- Optional: Remove stopwords and punctuation (experiment both ways)
- Split into train/test sets (90/10 or use sentence-level split)

#### 2. N-gram Model Building
Build three language models:

**A. Unigram Model:**
- Count word frequencies
- Calculate probabilities: P(word) = count(word) / total_words

**B. Bigram Model:**
- Build word pairs: (word_i, word_i+1)
- Calculate conditional probabilities: P(word_i+1 | word_i)
- Apply Laplace smoothing: P(w2|w1) = (count(w1, w2) + 1) / (count(w1) + V)
  - V = vocabulary size

**C. Trigram Model:**
- Build word triplets: (word_i, word_i+1, word_i+2)
- Calculate: P(word_i+2 | word_i, word_i+1)
- Apply Laplace smoothing

**D. Interpolated Trigram Model:**
- Combine unigram, bigram, trigram probabilities with weights:
  - P_interp(w3|w1,w2) = λ1·P(w3) + λ2·P(w3|w2) + λ3·P(w3|w1,w2)
  - Typical weights: λ1=0.1, λ2=0.3, λ3=0.6 (tune on validation set)

#### 3. Autocomplete Function
```python
def autocomplete(prefix, model, top_k=3):
    """
    Args:
        prefix (str): Input text (e.g., "the king")
        model: Trained n-gram model
        top_k (int): Number of suggestions
    Returns:
        list: Top-k next word predictions with probabilities
    """
    # Extract last 1-2 words from prefix based on model type
    # Look up conditional probabilities
    # Return top-k sorted by probability
```

#### 4. Evaluation
- Test on held-out sentences
- Calculate Recall@3: fraction where true next word is in top 3
- Calculate perplexity: exp(-mean(log P(word|context)))
- Compare bigram vs. trigram vs. interpolated models

### Part B: Autocorrect System

#### 1. Approach 1: pyspellchecker Library
- Install: `pip install pyspellchecker`
- Use `SpellChecker` with default English dictionary
- For each typo, get correction: `spell.correction(word)`

#### 2. Approach 2: Custom Corpus-Based Corrector
Build from scratch:

**A. Vocabulary Building:**
- Extract unique words from corpus (lowercase)
- Filter by frequency (optional: min_freq=2 to reduce noise)

**B. Edit Distance Function:**
- Implement Damerau-Levenshtein distance (allows 4 edits):
  1. Insertion (add character)
  2. Deletion (remove character)
  3. Substitution (replace character)
  4. Transposition (swap adjacent characters)
- Optimization: Use dynamic programming

**C. Candidate Generation:**
- For a misspelled word, generate all words in vocabulary within edit distance ≤ 2
- Filter to top 5 candidates

**D. Ranking:**
- Rank candidates by:
  1. Edit distance (lower is better)
  2. Word frequency in corpus (higher is better)
- Return top-1 or top-3 suggestions

#### 3. Test Dataset Creation
Create 20-25 intentional typos from corpus words:
```python
test_typos = [
    ("speling", "spelling"),
    ("recieve", "receive"),
    ("teh", "the"),
    ("occured", "occurred"),
    # ... 20 more
]
```

#### 4. Evaluation
- Accuracy: correct_top1 / total_typos
- Confusion matrix (if applicable)
- Compare `pyspellchecker` vs. custom corrector
- Analyze failure cases

## 7. Deliverables

### Code Artifacts
- [ ] Jupyter Notebook: `autocomplete_autocorrect.ipynb`
- [ ] Python environment compatible with `.venv`
- [ ] Modular functions for autocomplete and autocorrect
- [ ] Reusable n-gram model classes

### Documentation
- [ ] Model performance comparison tables
- [ ] Visualizations (10+ plots/tables):
  - Word frequency distribution (Zipf's law)
  - Bigram/trigram frequency heatmaps
  - Recall@3 comparison bar chart
  - Perplexity comparison
  - Autocorrect accuracy comparison
  - Confusion matrices for autocorrect
  - Edit distance distribution
- [ ] Example predictions showcase (10+ examples)

### Model Outputs
- [ ] Trained n-gram models (saved as pickle/json)
- [ ] Vocabulary and frequency dictionaries
- [ ] Test results CSV (predictions, ground truth, metrics)

## 8. Technical Stack

### Required Libraries
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.tokenize import word_tokenize
from collections import Counter, defaultdict
from spellchecker import SpellChecker
import pickle
import warnings
warnings.filterwarnings('ignore')
```

### Additional Installations
```bash
pip install pyspellchecker
python -m nltk.downloader gutenberg punkt stopwords
```

### Environment
- Python 3.8+
- Virtual environment (`.venv`)
- Jupyter Notebook/Lab

## 9. Constraints & Assumptions

### Constraints
- Use only 6 Gutenberg texts (no external corpora)
- N-gram models limited to trigrams (no 4-grams or higher)
- Edit distance ≤ 2 for autocorrect candidate generation
- No neural language models (GPT-style) or deep learning

### Assumptions
- Literary corpus is sufficient for general English autocomplete
- 19th-century language patterns transfer to modern English
- User typos are within edit distance ≤ 2
- Frequency-based ranking is reasonable for autocorrect

## 10. Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Sparse trigrams (low counts) | High | Medium | Use interpolation, Laplace smoothing |
| Corpus bias (archaic language) | Medium | Medium | Acknowledge limitation, consider modern corpus |
| Slow edit distance computation | Medium | Low | Optimize with caching, limit candidate search |
| Overfitting to corpus style | Medium | Low | Test on diverse modern sentences |
| Low recall@3 for trigrams | Medium | Medium | Use interpolated model, tune λ weights |

## 11. Implementation Phases

### Phase 1: Corpus Preparation (2-3 hours)
- Load Gutenberg texts
- Tokenization and preprocessing
- Build vocabulary
- Train/test split
- Exploratory analysis (word frequencies, Zipf's law)

### Phase 2: Autocomplete - N-gram Models (4-5 hours)
- Unigram model implementation
- Bigram model with Laplace smoothing
- Trigram model with Laplace smoothing
- Interpolated trigram model
- Autocomplete function implementation

### Phase 3: Autocomplete Evaluation (2-3 hours)
- Test set prediction generation
- Recall@3 calculation
- Perplexity calculation
- Model comparison and visualization
- Qualitative example showcase

### Phase 4: Autocorrect - pyspellchecker (1-2 hours)
- Library installation and setup
- Test typo dataset creation
- Corrections generation
- Accuracy evaluation

### Phase 5: Autocorrect - Custom Implementation (3-4 hours)
- Damerau-Levenshtein distance function
- Candidate generation (edit distance ≤ 2)
- Frequency-based ranking
- Corrections generation
- Accuracy evaluation

### Phase 6: Comparison & Synthesis (1-2 hours)
- Autocomplete model comparison summary
- Autocorrect method comparison
- Confusion matrices and failure analysis
- Final insights and recommendations

## 12. Acceptance Criteria

### Must Have
- ✅ All 3 n-gram models implemented (unigram, bigram, trigram)
- ✅ Interpolated trigram model implemented
- ✅ Autocomplete Recall@3 calculated (target: ≥0.15)
- ✅ Bigram model Recall@3 ≈ 0.22, Interpolated ≈ 0.20
- ✅ Both autocorrect methods implemented (pyspellchecker + custom)
- ✅ Autocorrect accuracy ≥ 90% for pyspellchecker
- ✅ Custom autocorrect accuracy ≥ 85%
- ✅ 20+ typos tested with confusion matrices
- ✅ Clear model comparison tables and visualizations

### Nice to Have
- 🎯 Interactive autocomplete demo widget (ipywidgets)
- 🎯 Real-time autocorrect demo
- 🎯 Context-aware autocorrect (using n-grams)
- 🎯 Beam search for autocomplete (top-k sequences)
- 🎯 Backoff smoothing (Katz backoff)
- 🎯 Extend to character-level models

## 13. Expected Results Reference
Based on target outcomes:

**Autocomplete:**
- Bigram Recall@3: 0.2240 (22.4%)
- Interpolated Trigram Recall@3: 0.1975 (19.75%)
- Example: "good" → ["night", "morning", "day"]

**Autocorrect:**
- `pyspellchecker` Accuracy: 94.3% (23/25 typos fixed)
- Custom Corrector Accuracy: 85.7% (20/25 typos fixed)
- Common failures: Rare proper nouns, archaic spellings

## 14. Key Insights to Validate
1. Bigram models often outperform trigrams due to data sparsity
2. Interpolation provides smoother probability estimates
3. Laplace smoothing is essential for unseen n-grams
4. Edit distance + frequency ranking is effective for autocorrect
5. `pyspellchecker` benefits from large pre-built dictionary
6. Corpus-based corrector is biased toward corpus vocabulary

## 15. Advanced Extensions (Optional)
- **Neural Language Models:** GPT-2 fine-tuning for autocomplete
- **Phonetic Autocorrect:** Soundex/Metaphone for homophones
- **Multi-lingual Support:** Extend to Spanish/French corpora
- **Real-time System:** Flask API for autocomplete/autocorrect
- **Evaluation Benchmarks:** Test on standard NLP datasets (Penn Treebank)

## 16. References & Resources
- [NLTK Gutenberg Corpus](https://www.nltk.org/book/ch02.html)
- [N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf) - Jurafsky & Martin
- [Damerau-Levenshtein Algorithm](https://en.wikipedia.org/wiki/Damerau%E2%80%93Levenshtein_distance)
- [pyspellchecker Documentation](https://pyspellchecker.readthedocs.io/)
- [Smoothing Techniques](https://nlp.stanford.edu/~wcmac/papers/20050421-smoothing-tutorial.pdf)

---

**Version:** 1.0  
**Last Updated:** December 28, 2026  
**Status:** Ready for Implementation  
**🔤 Focus:** N-gram modeling + edit distance algorithms
