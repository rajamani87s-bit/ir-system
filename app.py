import streamlit as st
import pandas as pd
import nltk
import re
import time
from collections import defaultdict, Counter
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import zipfile
import io

# Download required NLTK data
for resource, path in [('punkt_tab', 'tokenizers/punkt_tab'), ('stopwords', 'corpora/stopwords'),
                       ('wordnet', 'corpora/wordnet'), ('omw-1.4', 'corpora/omw-1.4')]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource)

# Initialize components
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

class IRSystem:
    def __init__(self):
        self.documents = []
        self.doc_names = []
        self.preprocessed_docs = []
        self.inverted_index = {}
        self.stemmed_docs = []
        self.lemmatized_docs = []
        self.biword_index = {}
        self.positional_index = {}
        
    def load_documents(self, uploaded_files):
        """Load documents from uploaded files"""
        self.documents = []
        self.doc_names = []
        
        for uploaded_file in uploaded_files:
            if uploaded_file.type == "text/plain":
                content = str(uploaded_file.read(), "utf-8")
                self.documents.append(content)
                self.doc_names.append(uploaded_file.name)
            elif uploaded_file.type == "application/zip":
                with zipfile.ZipFile(uploaded_file) as z:
                    for filename in z.namelist():
                        if filename.endswith('.txt'):
                            with z.open(filename) as f:
                                content = f.read().decode('utf-8')
                                self.documents.append(content)
                                self.doc_names.append(filename)
        
        return len(self.documents)
    
    def tokenize_text(self, text):
        """Basic tokenization"""
        tokens = word_tokenize(text.lower())
        return tokens
    
    def preprocess_text(self, text, remove_stopwords=True, handle_hyphens=True):
        """Apply preprocessing steps"""
        # Tokenization and lowercasing
        tokens = self.tokenize_text(text)
        
        # Handle hyphens
        if handle_hyphens:
            processed_tokens = []
            for token in tokens:
                if '-' in token and len(token) > 1:
                    # Split hyphenated words and keep both versions
                    parts = token.split('-')
                    processed_tokens.extend(parts)
                    processed_tokens.append(token.replace('-', ''))
                else:
                    processed_tokens.append(token)
            tokens = processed_tokens
        
        # Remove punctuation and non-alphabetic tokens
        tokens = [token for token in tokens if token.isalpha()]
        
        # Remove stop words
        if remove_stopwords:
            tokens = [token for token in tokens if token not in stop_words]
        
        return tokens
    
    def create_inverted_index(self, processed_docs):
        """Create inverted index from processed documents"""
        inverted_index = defaultdict(list)
        
        for doc_id, doc in enumerate(processed_docs):
            unique_terms = set(doc)
            for term in unique_terms:
                inverted_index[term].append(doc_id)
        
        return dict(inverted_index)
    
    def stem_documents(self):
        """Apply stemming to all documents"""
        self.stemmed_docs = []
        for doc in self.documents:
            tokens = self.preprocess_text(doc)
            stemmed_tokens = [stemmer.stem(token) for token in tokens]
            self.stemmed_docs.append(stemmed_tokens)
        return self.stemmed_docs
    
    def lemmatize_documents(self):
        """Apply lemmatization to all documents"""
        self.lemmatized_docs = []
        for doc in self.documents:
            tokens = self.preprocess_text(doc)
            lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
            self.lemmatized_docs.append(lemmatized_tokens)
        return self.lemmatized_docs
    
    def compare_stem_vs_lemma(self):
        """Compare stemming vs lemmatization using cosine similarity"""
        if not self.stemmed_docs or not self.lemmatized_docs:
            return None
        
        # Create text representations
        stemmed_texts = [' '.join(doc) for doc in self.stemmed_docs]
        lemmatized_texts = [' '.join(doc) for doc in self.lemmatized_docs]
        
        # Calculate TF-IDF vectors
        vectorizer_stem = TfidfVectorizer()
        vectorizer_lemma = TfidfVectorizer()
        
        tfidf_stem = vectorizer_stem.fit_transform(stemmed_texts)
        tfidf_lemma = vectorizer_lemma.fit_transform(lemmatized_texts)
        
        # Calculate average cosine similarity within collections
        cos_sim_stem = cosine_similarity(tfidf_stem)
        cos_sim_lemma = cosine_similarity(tfidf_lemma)
        
        # Get average similarity (excluding diagonal)
        n = len(self.documents)
        avg_sim_stem = (cos_sim_stem.sum() - n) / (n * (n - 1)) if n > 1 else 0
        avg_sim_lemma = (cos_sim_lemma.sum() - n) / (n * (n - 1)) if n > 1 else 0
        
        # Count unique terms
        unique_stem_terms = len(set(term for doc in self.stemmed_docs for term in doc))
        unique_lemma_terms = len(set(term for doc in self.lemmatized_docs for term in doc))
        
        return {
            'stemming': {
                'avg_similarity': avg_sim_stem,
                'unique_terms': unique_stem_terms,
                'vocabulary_size': len(vectorizer_stem.vocabulary_) if hasattr(vectorizer_stem, 'vocabulary_') else 0
            },
            'lemmatization': {
                'avg_similarity': avg_sim_lemma,
                'unique_terms': unique_lemma_terms,
                'vocabulary_size': len(vectorizer_lemma.vocabulary_) if hasattr(vectorizer_lemma, 'vocabulary_') else 0
            }
        }

def main():
    st.set_page_config(page_title="Information Retrieval System", layout="wide")
    
    st.title("📚 Information Retrieval System")
    st.markdown("---")
    
    # Initialize session state
    if 'ir_system' not in st.session_state:
        st.session_state.ir_system = IRSystem()
    
    ir_system = st.session_state.ir_system
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "Document Upload", 
        "Text Preprocessing", 
        "Phrase Query Processing", 
        "Dictionary Search", 
        "Tolerant Retrieval"
    ])
    
    if page == "Document Upload":
        st.header("📁 Document Upload and Viewing")
        
        uploaded_files = st.file_uploader(
            "Upload text files or a ZIP archive containing text files",
            type=['txt', 'zip'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            with st.spinner("Loading documents..."):
                num_docs = ir_system.load_documents(uploaded_files)
            
            st.success(f"✅ Loaded {num_docs} documents successfully!")
            
            if num_docs > 0:
                st.subheader("📄 Document Collection Overview")
                
                # Display document statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Documents", num_docs)
                with col2:
                    avg_length = np.mean([len(doc.split()) for doc in ir_system.documents])
                    st.metric("Avg Words per Doc", f"{avg_length:.1f}")
                with col3:
                    total_words = sum(len(doc.split()) for doc in ir_system.documents)
                    st.metric("Total Words", total_words)
                
                # Display individual documents
                st.subheader("📋 Document Contents")
                selected_doc = st.selectbox("Select document to view:", ir_system.doc_names)
                
                if selected_doc:
                    doc_index = ir_system.doc_names.index(selected_doc)
                    st.text_area(
                        f"Content of {selected_doc}:",
                        ir_system.documents[doc_index],
                        height=300,
                        disabled=True
                    )
    
    elif page == "Text Preprocessing":
        st.header("🔧 Text Preprocessing")
        
        if not ir_system.documents:
            st.warning("⚠️ Please upload documents first!")
            return
        
        st.subheader("Preprocessing Options")
        col1, col2 = st.columns(2)
        
        with col1:
            remove_stopwords = st.checkbox("Remove Stop Words", value=True)
            handle_hyphens = st.checkbox("Handle Hyphens", value=True)
        
        with col2:
            apply_stemming = st.checkbox("Apply Stemming", value=True)
            apply_lemmatization = st.checkbox("Apply Lemmatization", value=True)
        
        if st.button("🚀 Run Preprocessing"):
            with st.spinner("Processing documents..."):
                # Basic preprocessing
                ir_system.preprocessed_docs = []
                for doc in ir_system.documents:
                    processed = ir_system.preprocess_text(doc, remove_stopwords, handle_hyphens)
                    ir_system.preprocessed_docs.append(processed)
                
                # Create inverted index
                ir_system.inverted_index = ir_system.create_inverted_index(ir_system.preprocessed_docs)
                
                # Apply stemming and lemmatization if selected
                if apply_stemming:
                    ir_system.stem_documents()
                if apply_lemmatization:
                    ir_system.lemmatize_documents()
            
            st.success("✅ Preprocessing completed!")
            
            # Display results
            st.subheader("📊 Preprocessing Results")
            
            # Tokenization example
            st.write("**Sample Tokenization:**")
            if ir_system.documents:
                sample_text = ir_system.documents[0][:200] + "..."
                sample_tokens = ir_system.tokenize_text(sample_text)
                st.write(f"Original: {sample_text}")
                st.write(f"Tokens: {sample_tokens[:20]}...")
            
            # Inverted index sample
            st.write("**Inverted Index (Sample):**")
            index_sample = dict(list(ir_system.inverted_index.items())[:10])
            st.json(index_sample)
            
            # Stemming vs Lemmatization comparison
            if apply_stemming and apply_lemmatization:
                st.subheader("🔍 Stemming vs Lemmatization Comparison")
                
                comparison_results = ir_system.compare_stem_vs_lemma()
                if comparison_results:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Stemming Results:**")
                        st.metric("Unique Terms", comparison_results['stemming']['unique_terms'])
                        st.metric("Vocabulary Size", comparison_results['stemming']['vocabulary_size'])
                        st.metric("Avg Similarity", f"{comparison_results['stemming']['avg_similarity']:.4f}")
                    
                    with col2:
                        st.write("**Lemmatization Results:**")
                        st.metric("Unique Terms", comparison_results['lemmatization']['unique_terms'])
                        st.metric("Vocabulary Size", comparison_results['lemmatization']['vocabulary_size'])
                        st.metric("Avg Similarity", f"{comparison_results['lemmatization']['avg_similarity']:.4f}")
                    
                    # Provide recommendation
                    st.subheader("💡 Recommendation")
                    if comparison_results['stemming']['unique_terms'] < comparison_results['lemmatization']['unique_terms']:
                        st.info("**Stemming** is recommended for this dataset as it provides better term normalization (fewer unique terms) while maintaining semantic similarity.")
                    else:
                        st.info("**Lemmatization** is recommended for this dataset as it preserves more semantic meaning while providing good term normalization.")
            
            # Sample preprocessing effects
            if ir_system.preprocessed_docs:
                st.subheader("📝 Sample Preprocessing Effects")
                sample_original = ir_system.documents[0][:300]
                sample_processed = ' '.join(ir_system.preprocessed_docs[0][:50])
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Original Text:**")
                    st.text(sample_original)
                with col2:
                    st.write("**Processed Tokens:**")
                    st.text(sample_processed)
    
    elif page == "Phrase Query Processing":
        st.header("🔍 Phrase Query Processing")
        st.write("""
        Bi-Word, Positional Indexing, and Phrase Query Processing Implementation
        """)
    
    elif page == "Dictionary Search":
        st.header("🌳 Dictionary Search Structures")
        st.write("""
        B-Tree, Performance COmparision Implementation
        """)
    
    elif page == "Tolerant Retrieval":
        st.header("🔧 Tolerant Retrieval")
        st.write("""
        Tolerant Retrieval - Wildcard Queries, Spelling Correction, K-gram Index, and Phonetic Correction Implementation
        """)

if __name__ == "__main__":
    main()