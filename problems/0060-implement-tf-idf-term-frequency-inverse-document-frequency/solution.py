import numpy as np
from collections import Counter

def compute_tf_idf(corpus, query):
    """
    Compute TF-IDF scores for a query against a corpus of documents.
    
    :param corpus: List of documents, where each document is a list of words
    :param query: List of words in the query
    :return: List of lists containing TF-IDF scores for the query words in each document
    """
    N = len(corpus)
    tf = []
    for doc in corpus:
        c = Counter(doc)
        M = len(doc)
        for k in c.keys():
            c[k] = round(c[k]/M, 5)
        tf.append(c)

    all_words = []
    for doc in corpus:
        all_words += doc
    all_words = set(all_words)

    df = {}
    for w in all_words:
        df[w] = 0
        for doc in corpus:
            if w in doc:
                df[w] += 1

    idf = {}
    for w in all_words:
        idf[w] = round(np.log((N+1)/(df[w]+1)) + 1, 5)

    result = []
    for i in range(N):
        scores = []
        for w in query:
            if w not in all_words:
                scores.append(0.0)
            else:
                score = tf[i][w] * idf[w]
                scores.append(round(score, 5))
        result.append(scores)

    return result

