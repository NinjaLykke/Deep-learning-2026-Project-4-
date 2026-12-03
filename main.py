import hydra
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ## Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    # test_queries =  [Query(corpus.test['question'][idx], 
    #                        id=corpus.test['query_id'][idx], 
    #                        relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
    #                        ) 
    #                     for idx in range(corpus.test.num_rows)
    #                 ]
    
    ### Initialize chosen method(just comment/uncomment methods)
    # tf_idf = TFIDF(documents=corpus.all_documents)
    # bm_25 = BM25(documents=corpus.all_documents)
    dpr = DPR(cfg, documents=corpus.all_documents, checkpoint_path=f'{cfg.base_path}/weights/checkpoint.pt')
    
    ### Retrieve top-k relevant queries for method
    ### To save on memory do it in batches
    val_relevancies = []
    batch_size = 32

    for start in range(0, len(val_queries), batch_size):
        batch = val_queries[start: start + batch_size]
        val_relevancies.extend(retrieveQueryAndGetRelevancies(dpr, batch, k=cfg.top_k))
        print(start)

    ### Evaluate
    val_scores = Evaluate(val_relevancies, val_queries)

    print(f'Val results: {val_scores}')
    

if __name__ == '__main__':
    main()