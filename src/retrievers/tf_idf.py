from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix, save_npz, load_npz
import os


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.index_path = index_path
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            load_path = 'tfidf_matrix.npz' if index_path is None else index_path
            if os.path.exists(load_path):
                 print(f"loading TF-IDF matrix from {load_path}")
                 self.tfidf_matrix = load_npz(load_path)
            else:
                self.tfidf_matrix = self.GetDocumentsTFIDFVectors()
                save_path = 'tfidf_matrix.npy' if index_path is None else index_path
                print(f"saving TF-IDF matrix to {save_path}")
                save_npz(save_path, self.tfidf_matrix)


    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        #raise NotImplementedError()
        text = text.lower()
        clean_text = ""
        for i in text:
            if i.isalnum():
                clean_text += i
            else:
                clean_text += " "
        # Tokens
        t = clean_text.split()
        return t
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        #raise NotImplementedError()
        query = self.PreprocessText(query)
        return list(set(query))


    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        #raise NotImplementedError()
        words = self.PreprocessText(document.GetText())
        return list(set(words))

    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        frequencyDict = {}

        for document in self.index.GetDocuments():
            wordlist = self.GetDocumentVocabulary(document)

            for word in wordlist:
                if word in frequencyDict:
                    frequencyDict[word] += 1
                else:
                    frequencyDict[word] = 1
        return frequencyDict
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        N = len(self.index.GetDocuments())
        frequencyDict = self.GetDocumentFrequencies()

        for word, frequency in frequencyDict.items():
            frequencyDict[word] = np.log(N/frequency)
        return frequencyDict

    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        words = self.PreprocessText(document.GetText())

        termdict = {}

        for word in words:
            if word in termdict:
                termdict[word] += 1
            else:
                termdict[word] = 1
        return termdict


    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        documents = self.index.GetDocuments()

        for docIndex, document in enumerate(documents):
            termCounts = self.GetDocumentTermCounts(document)
            maxCount = max(termCounts.values(), default=0)
            for term, count in termCounts.items():
                termIndex = self.term_to_index.get(term)
                tfidf_matrix[docIndex, termIndex] = count / maxCount * self.idf[term]

        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        for queryIndex, query in enumerate(queries):
            cleanQuery = self.PreprocessText(query)
            for term in self.GetQueryVocabulary(query):
                termIndex = self.term_to_index.get(term)
                if termIndex is not None:
                    query_vector[queryIndex, termIndex] = cleanQuery.count(term)


        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores