# Deceptive Review Detection

## Project Overview

This project detects **semantic contradictions** in product reviews. By combining **sentiment analysis** and **semantic embeddings**, it identifies contradictory statements within a single review. This can help spot conflicting or potentially deceptive information in reviews.

Key features:

- Sentence tokenization using **NLTK**  
- Sentiment analysis with **VADER**  
- Semantic embeddings via **Sentence Transformers**  
- Contradiction detection using **cosine similarity** and polarity comparison  
- Evaluation with accuracy, precision, recall, and F1-score  

---

## Folder & File Structure

```
assignment-submission/
│
├── Part-1/
│   └── Part 1 - NLP Pipeline Design.pdf
│
├── Part-2/
│   ├── dataset.txt                  # JSON dataset of sample reviews
│   ├── semantic_detector.py         # Python script to detect contradictions
│   └── explanation.md               # Explanation of Part-2 implementation
│
├── Part-3/
│   └── Part 3 – No Label Psychological Manipulation Detection.pdf
│
├── Part-4/
│   └── Part 4 - System Design and Edge Cases.pdf
│
└── README.md                        # This file
```

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Deathbot545/Deceptive-Review-Detection.git
```

2. Navigate to the project folder:

```bash
cd assignment-submission/Part-2
```

3. Create a Python virtual environment (optional but recommended):

```bash
python -m venv venv
```

4. Activate the virtual environment:

- **Windows:**
```bash
venv\Scripts\activate
```

- **macOS/Linux:**
```bash
source venv/bin/activate
```

5. Install required Python dependencies:

```bash
pip install -r requirements.txt
```

6. Download NLTK resources:

```python
import nltk
nltk.download('punkt')
nltk.download('vader_lexicon')
```

---

## Run Locally

1. Make sure you are in the **Part-2** directory:

```bash
cd assignment-submission/Part-2
```

2. Run the semantic contradiction detector:

```bash
python semantic_detector.py
```

3. You will see output for each review, including:

- Sentence-level contradictions  
- Evaluation metrics (accuracy, precision, recall, F1-score)  

---

## Explanation of Files

| File | Description |
|------|-------------|
| `dataset.txt` | JSON file containing sample reviews with `id`, `text`, `has_contradiction`, and `contradiction_spans` |
| `semantic_detector.py` | Main Python script performing tokenization, embeddings, sentiment analysis, and contradiction detection |
| `explanation.md` | Detailed explanation of Part-2 methodology and design decisions |
| PDFs in other parts | Design documents, system analysis, and edge case explanations |

---

## Important Notes

- Ensure `dataset.txt` is valid JSON before running.  
- Tested on **Windows 11** with **Python 3.12**.  
- The system outputs results directly to the console.  
- No additional assets are required to run the Python script.  

---

## Acknowledgements

- [NLTK](https://www.nltk.org/) – Tokenization and sentiment analysis  
- [Sentence Transformers](https://www.sbert.net/) – Semantic embeddings  
- [Scikit-learn](https://scikit-learn.org/) – Cosine similarity and metrics  
