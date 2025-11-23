# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


import numpy as np
import spacy
from sentence_transformers import SentenceTransformer

def score_bullets(bullets, paragraph, trans_model_name='all-MiniLM-L6-v2', prop = 0.2, use_full = False):
    """
    Computes a similarity score between a list of bullet points and a paragraph 
    by averaging the top 20% of cosine similarities for each bullet.

    Args:
        bullets (list of str): A list of bullet point strings.
        paragraph (str): A paragraph of text.
        trans_model_name (str): Sentence-BERT model to use.

    Returns:
        float: Average Cosine Similarity score.
    """
    if not bullets or not paragraph:
        return 0.0  # Return zero similarity if input is missing

    # Load the SentenceTransformer model
    sbert_model = SentenceTransformer(trans_model_name)

    if use_full:
        #Concatenate the bullets into a single string
        bullet_text = " ".join(bullets)
        bullet_embeddings = sbert_model.encode([bullet_text])
        paragraph_embeddings = sbert_model.encode([paragraph])
        similarity = np.dot(paragraph_embeddings, bullet_embeddings.T) / (
            np.linalg.norm(paragraph_embeddings) * np.linalg.norm(bullet_embeddings)
        )
        return similarity[0][0]
    else:

        # Use spaCy to split the paragraph into sentences
        nlp = spacy.load("en_core_web_sm")
        sentences = [sent.text.strip() for sent in nlp(paragraph).sents]

        if not sentences:
            return 0.0  # Return zero if sentence splitting fails

        # Compute embeddings for bullets
        bullet_embeddings = sbert_model.encode(bullets)
        
        # Compute embeddings for each sentence in the paragraph
        sentence_embeddings = sbert_model.encode(sentences)
        
        total_similarity = 0
        for bullet in bullet_embeddings:
            # Compute cosine similarity for this bullet across all sentences
            similarities = np.dot(sentence_embeddings, bullet) / (
                np.linalg.norm(sentence_embeddings, axis=1) * np.linalg.norm(bullet)
            )

            # Determine how many top similarities to consider (20% of sentences, at least 1)
            k = max(1, round(prop * len(sentences)))
            
            # Take the mean of the top 20% highest similarities
            top_k_sim = np.sort(similarities)[-k:]
            total_similarity += np.mean(top_k_sim)
        
        # Compute final mean similarity score across all bullets
        mean_similarity = total_similarity / len(bullets)
        
        return mean_similarity