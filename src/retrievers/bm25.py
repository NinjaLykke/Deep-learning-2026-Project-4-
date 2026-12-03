from scipy.sparse import lil_matrix, save_npz, load_npz
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np
import os

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.bm25_idf = self.GetBM25InverseDocumentFrequencies()

        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Only run if we are in BM25 class
        if type(self) == BM25:
            load_path = 'bm25_matrix.npz' if index_path is None else index_path
            if os.path.exists(load_path):
                 print(f"loading BM25 matrix from {load_path}")
                 self.bm25_matrix = load_npz(load_path)
            else:
                self.bm25_matrix = self.GetDocumentsTFIDFVectorsBM25()
                save_path = 'bm25_matrix.npy' if index_path is None else index_path
                print(f"saving BM25 matrix to {save_path}")
                save_npz(save_path, self.bm25_matrix)
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())


    def GetBM25InverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        N = len(self.index.GetDocuments())
        frequencyDict = self.GetDocumentFrequencies()
    
        for word, frequency in frequencyDict.items():
            frequencyDict[word] = np.log((N+1)/(frequency+0.5))

        return frequencyDict

    def GetBM25TermFrequency(self, term_frequency, document_lenght, average_document_lenght):
        return (term_frequency * (self.k1 + 1))/(term_frequency + self.k1 * (1 - self.b + self.b * document_lenght/average_document_lenght))

    def GetDocumentBM25TFIDF(self, document, document_lenght, average_document_lenght):

        termCount = self.GetDocumentTermCounts(document)
        BM25_tfidf_document_dict = {}

        for term, frequency in termCount.items():
            termIndex = self.term_to_index[term]
            termFrequencyBM25 = self.GetBM25TermFrequency(frequency, document_lenght, average_document_lenght)
            BM25_tfidf_document_dict[termIndex] = self.bm25_idf[term] * termFrequencyBM25

        return BM25_tfidf_document_dict

    def GetDocumentsTFIDFVectorsBM25(self):
        documents = self.index.GetDocuments()
        documentLenghts, averageDocumentLenght = self.GetDocumentLengths()

        # Initialize a sparse matrix
        n_documents = len(documents)
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        for documentIndex, document in enumerate(documents):
            BM25_tfidf_document_dict = self.GetDocumentBM25TFIDF(
                document, 
                documentLenghts[document], 
                averageDocumentLenght
            )

            for termIndex, tfidf in BM25_tfidf_document_dict.items():
                tfidf_matrix[documentIndex,termIndex] = tfidf

        return tfidf_matrix.tocsr()

    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores