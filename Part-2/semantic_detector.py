import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import numpy as np
import json
import nltk

from nltk.sentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def ensure_nltk_resource(resource: str):
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split("/")[-1], quiet=True)

ensure_nltk_resource("tokenizers/punkt")
ensure_nltk_resource("tokenizers/punkt_tab/english")
ensure_nltk_resource("sentiment/vader_lexicon")



def load_dataset(path: str) -> List[Dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Invalid JSON in dataset file at line {e.lineno}, column {e.colno}"
        ) from e
    except FileNotFoundError:
        raise RuntimeError(f"Dataset file not found: {path}")


SAMPLE_REVIEWS = load_dataset("dataset.txt")


# =========================
# Data Structures
# =========================
@dataclass
class ContradictionResult:
    has_contradiction: bool
    confidence: float
    contradicting_pairs: List[Tuple[str, str]]
    explanation: str


# =========================
# Core Detector
# =========================
class SemanticContradictionDetector:
    """
    Detects semantic contradictions within a single document
    using sentence embeddings and sentiment polarity.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name, device="cpu")
        self.sentiment = SentimentIntensityAnalyzer()

    def preprocess(self, text: str) -> List[str]:
        return nltk.sent_tokenize(text)

    def extract_claims(self, sentences: List[str]) -> List[Dict[str, Any]]:
        embeddings = self.model.encode(sentences)
        claims = []

        for sent, emb in zip(sentences, embeddings):
            polarity = self.sentiment.polarity_scores(sent)["compound"]
            claims.append({
                "text": sent,
                "embedding": emb,
                "polarity": polarity
            })

        return claims

    def check_contradiction(self, claim_a: Dict, claim_b: Dict) -> Tuple[bool, float]:
        similarity = cosine_similarity(
            [claim_a["embedding"]],
            [claim_b["embedding"]]
        )[0][0]

        polarity_product = claim_a["polarity"] * claim_b["polarity"]

        if similarity > 0.6 and polarity_product < -0.05:
            confidence = min(1.0, similarity * abs(polarity_product))
            return True, confidence

        return False, 0.0

    def analyze(self, text: str) -> ContradictionResult:
        sentences = self.preprocess(text)
        claims = self.extract_claims(sentences)

        contradictions = []
        confidences = []

        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                is_contra, conf = self.check_contradiction(claims[i], claims[j])
                if is_contra:
                    contradictions.append(
                        (claims[i]["text"], claims[j]["text"])
                    )
                    confidences.append(conf)

        if contradictions:
            return ContradictionResult(
                has_contradiction=True,
                confidence=float(np.mean(confidences)),
                contradicting_pairs=contradictions,
                explanation="Detected semantically similar sentences with opposing sentiment."
            )

        return ContradictionResult(
            has_contradiction=False,
            confidence=0.0,
            contradicting_pairs=[],
            explanation="No significant semantic contradictions detected."
        )


# =========================
# Evaluation
# =========================
def evaluate(detector: SemanticContradictionDetector,
             test_data: List[Dict]) -> Dict[str, float]:

    tp = fp = tn = fn = 0

    for sample in test_data:
        result = detector.analyze(sample["text"])
        pred = result.has_contradiction
        actual = sample["has_contradiction"]

        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and not actual:
            tn += 1
        elif not pred and actual:
            fn += 1

    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-6, precision + recall)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# =========================
# Main Execution
# =========================
if __name__ == "__main__":
    detector = SemanticContradictionDetector()

    for review in SAMPLE_REVIEWS:
        result = detector.analyze(review["text"])
        print(f"Review {review['id']}: {result}")

    metrics = evaluate(detector, SAMPLE_REVIEWS)
    print(f"\nMetrics: {metrics}")
