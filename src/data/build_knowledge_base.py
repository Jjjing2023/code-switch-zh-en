"""Helpers to load or build a small bilingual knowledge base for retrieval."""

import re
from pathlib import Path
from typing import Iterable, List, Set, Tuple

import pandas as pd
from sentence_transformers import SentenceTransformer


def load_knowledge_base(csv_path: Path) -> pd.DataFrame:
    """Load the knowledge base CSV with required columns: id,title,content.

    Optional columns: language, url, source.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge base not found at {csv_path}")
    df = pd.read_csv(csv_path)
    required_cols: Set[str] = {"id", "title", "content"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Knowledge base missing columns: {missing}")
    return df


def build_from_iterable(rows: Iterable[dict]) -> pd.DataFrame:
    """Create a DataFrame from iterable rows of dictionaries."""
    return pd.DataFrame(list(rows))


def save_knowledge_base(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist the knowledge base DataFrame to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters that might interfere with processing
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
    return text.strip()


def chunk_text(text: str, max_tokens: int = 300, min_tokens: int = 50) -> List[str]:
    """Split text into chunks of approximately max_tokens length.
    
    Args:
        text: Input text to chunk
        max_tokens: Maximum tokens per chunk (approximate)
        min_tokens: Minimum tokens per chunk (to avoid tiny fragments)
    
    Returns:
        List of text chunks
    """
    # Simple token approximation: 1 token ≈ 4 characters for mixed EN/ZH
    max_chars = max_tokens * 4
    min_chars = min_tokens * 4
    
    # If text is short enough, return as single chunk
    if len(text) <= max_chars:
        return [text] if len(text) >= min_chars else []
    
    chunks = []
    sentences = re.split(r'[.!?。！？]\s*', text)
    
    current_chunk = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If adding this sentence exceeds max_chars, save current chunk
        if current_chunk and len(current_chunk + sentence) > max_chars:
            if len(current_chunk) >= min_chars:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += (" " + sentence) if current_chunk else sentence
    
    # Don't forget the last chunk
    if current_chunk and len(current_chunk) >= min_chars:
        chunks.append(current_chunk.strip())
    
    return chunks


def detect_language(text: str) -> str:
    """Simple language detection based on character ranges."""
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    total_chars = chinese_chars + english_chars
    
    if total_chars == 0:
        return "other"
    
    chinese_ratio = chinese_chars / total_chars
    english_ratio = english_chars / total_chars
    
    if chinese_ratio > 0.6:
        return "zh"
    elif english_ratio > 0.6:
        return "en"
    else:
        return "mixed"


def process_documents(documents: List[dict], chunk_size: int = 300) -> List[dict]:
    """Process raw documents into knowledge base entries.
    
    Args:
        documents: List of dicts with keys: title, content, url (optional)
        chunk_size: Maximum tokens per chunk
    
    Returns:
        List of processed entries ready for knowledge base
    """
    processed_entries = []
    entry_id = 1
    
    for doc in documents:
        title = doc.get('title', 'Untitled')
        content = doc.get('content', '')
        url = doc.get('url', '')
        
        # Clean the content
        cleaned_content = clean_text(content)
        
        # Split into chunks
        chunks = chunk_text(cleaned_content, max_tokens=chunk_size)
        
        for i, chunk in enumerate(chunks):
            # Detect language for this chunk
            language = detect_language(chunk)
            
            # Create entry
            entry = {
                'id': entry_id,
                'title': f"{title} (part {i+1})" if len(chunks) > 1 else title,
                'language': language,
                'url': url,
                'content': chunk
            }
            
            processed_entries.append(entry)
            entry_id += 1
    
    return processed_entries


def build_embeddings(df: pd.DataFrame, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> Tuple[object, List[str]]:
    """Generate embeddings for all content in the knowledge base.
    
    Args:
        df: Knowledge base DataFrame
        model_name: SentenceTransformer model name
    
    Returns:
        Tuple of (embeddings_array, content_list)
    """
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    
    contents = df['content'].tolist()
    print(f"Generating embeddings for {len(contents)} passages...")
    
    embeddings = model.encode(contents, show_progress_bar=True)
    
    return embeddings, contents


def validate_knowledge_base(df: pd.DataFrame) -> bool:
    """Validate the knowledge base meets project requirements.
    
    Returns:
        True if valid, raises exception if not
    """
    # Check minimum size requirement
    if len(df) < 10000:
        raise ValueError(f"Knowledge base has {len(df)} entries, need at least 10,000")
    
    # Check required columns
    required_cols = {"id", "title", "content", "language"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Check for duplicates
    duplicates = df.duplicated(subset=['content']).sum()
    if duplicates > len(df) * 0.1:  # More than 10% duplicates
        print(f"Warning: {duplicates} duplicate entries found ({duplicates/len(df)*100:.1f}%)")
    
    # Check language distribution
    lang_counts = df['language'].value_counts()
    print("Language distribution:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} ({count/len(df)*100:.1f}%)")
    
    print(f"✓ Knowledge base validation passed: {len(df)} entries")
    return True


__all__ = [
    "load_knowledge_base", 
    "build_from_iterable", 
    "save_knowledge_base",
    "clean_text",
    "chunk_text", 
    "detect_language",
    "process_documents",
    "build_embeddings",
    "validate_knowledge_base"
]