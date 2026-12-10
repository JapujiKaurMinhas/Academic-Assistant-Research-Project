import numpy as np

_model = None

def get_semantic_model():
    """Lazy load embedding model with fallback so startup never fails."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"--- Warning: SemanticService fallback due to: {e} ---")
            from utils.text_chunker import TFIDFEmbeddingFallback
            _model = TFIDFEmbeddingFallback()
    return _model

def get_similarity_score(p1: str, p2: str):
    """Computes cosine similarity between two paragraphs."""
    try:
        model = get_semantic_model()
        embeddings = model.encode([p1, p2])
        if hasattr(embeddings, 'cpu'):
            embeddings = embeddings.cpu().numpy()
        e1, e2 = np.array(embeddings[0]), np.array(embeddings[1])
        dot = np.dot(e1, e2)
        n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
        if n1 > 0 and n2 > 0:
            return float(dot / (n1 * n2))
        return 0.0
    except Exception as e:
        print(f"Error computing semantic score: {e}")
        return 0.5

def analyze_semantic_meaning(p1: str, p2: str):
    """Determines if two paragraphs have the same semantic meaning."""
    score = get_similarity_score(p1, p2)
    
    # Heuristic for semantic meaning matching
    if score >= 0.85:
        match_level = "High Similarity / Same Meaning"
    elif score >= 0.65:
        match_level = "Moderate Similarity / Related Meaning"
    elif score >= 0.40:
        match_level = "Low Similarity / Potentially Related"
    else:
        match_level = "No Significant Semantic Relationship"
        
    return {
        "score": round(score, 4),
        "percentage": round(score * 100, 2),
        "match_level": match_level,
    }
