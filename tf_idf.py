from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix
import os
import torch


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.documents = documents
        self.index_path = index_path
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            #save D
            load_path = 'tfidf_matrix.npz' if index_path is None else index_path
            if os.path.exists(load_path):
                 print(f"loading TF-IDF matrix from {load_path}")
                 self.fidf_matrix = np.load(load_path, map_location=self.device)
            else:
                self.tfidf_matrix = self.GetDocumentsTFIDFVectors()
                save_path = 'tfidf_matrix.npz' if index_path is None else index_path
                print(f"saving TF-IDF matrix to {save_path}")
                np.save(save_path, self.tfidf_matrix)

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        # Make lowercase 
        text = text.lower()
        # unwanted charatcters # https://www.geeksforgeeks.org/python/python-string-isalnum-method/
        clean_text = ""
        for i in text:
            if i.isalnum():
                clean_text += i
            else:
                    clean_text += " "
        # Tokens
        t = clean_text.split()
        return t
        raise NotImplementedError()
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        # Token = clean text with PreprocessText
        t = self.PreprocessText(query)
        # make list from set(set can only have unique elements)
        all_unique_words = list(set(t))
        return all_unique_words
        raise NotImplementedError()

    def GetDocumentVocabulary(self, document_text:str) -> list[str]:
        """
        Returns all unique words in a document
        """
        if type(document_text) != str:
            raise ValueError("Document text is not a string")

        # make uniqe
        all_unique_words_in_document = self.GetQueryVocabulary(document_text)
        return all_unique_words_in_document
        raise NotImplementedError()
    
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
        Document_Frequencie = {}
        for e in self.documents:
            # uniqe
            for doc_text in e['text']:
                uniqe = self.GetDocumentVocabulary(doc_text)

                #Opdate dict
                for word in uniqe:
                    if word in Document_Frequencie:
                        Document_Frequencie[word] += 1
                    else:
                        Document_Frequencie[word] = 1

        return Document_Frequencie
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        # number of documents
        n_documents = len(self.documents)
        # Get Frequencie
        
        Frequencie = self.GetDocumentFrequencies()

        dict_terms_invese = {}
        for term, nq in Frequencie.items():
            # IDF: log(N/nq), n_(q_i) is number of documents were the word q_i is.
            # dict_terms_invese = np.log(n_documents/nq)
            dict_terms_invese[term] = np.log(n_documents/nq)
        return dict_terms_invese
        raise NotImplementedError()
    
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        # Make tokens
        terms = self.PreprocessText(document.text)
        
        # Count word = number of occurences
        dict_input_document = {}
        for i in terms:
            if i in dict_input_document:
                dict_input_document[i] += 1
            else:
                dict_input_document[i] = 1
        return dict_input_document
        raise NotImplementedError()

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

        return tfidf_matrix.tocsr()
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # TODO: add code
        # enumerate: https://www.geeksforgeeks.org/python/enumerate-in-python/ 
        for i , q in enumerate(queries):
            # make token
            t = self.PreprocessText(q)
            # terms in token
            for te in t:
                if te in self.term_to_index:
                    j = self.term_to_index[te]
                    query_vector[i, j] += 1

        #Conversion to CSR format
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
    