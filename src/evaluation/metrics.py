from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / query.getNumberOfRelevantDocuments()
    #return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]):
    return sum(relevancies) / len(relevancies)

def calculateMRR(relevancies: list[bool]):
    for rank, relevancy in enumerate(relevancies, start=1):
        if relevancy:
            return 1 / rank
    return 0


def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None, 'precision': None, 'MRR': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_mrr = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_mrr += calculateMRR(relevancies[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['MRR'] = total_mrr / n_queries
    return scores