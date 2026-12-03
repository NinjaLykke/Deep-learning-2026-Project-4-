from src.retrievers.models.encoder import TransformerEncoder
from transformers import BertTokenizer
from src.retrievers.base_retriever import Retriever
import torch

pretrained_model = "prajjwal1/bert-small"

class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None, checkpoint_path: str = "weights/checkpoint_fiqa.pt"):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(self.device)
        self.batch_size = self.cfg.model.batch_size

        self.tokenizer = BertTokenizer.from_pretrained(pretrained_model)

        self.query_encoder = self._make_encoder()
        self.document_encoder = self._make_encoder()

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        
        self.query_encoder.load_state_dict(checkpoint["query_encoder"])
        self.document_encoder.load_state_dict(checkpoint["document_encoder"])

        self.query_encoder.to(self.device)
        self.document_encoder.to(self.device)

        super().__init__(documents, index_path)

        self.document_vectors = self._encode_documents(self.index.GetDocuments())

    def _make_encoder(self):
        encoder_arg = {
                "vocab_size": self.tokenizer.vocab_size,
                "max_seq_len": self.cfg.model.max_seq_len, 
                "n_layers": self.cfg.model.n_layers, 
                "n_heads": self.cfg.model.n_heads, 
                "emb_dim": self.cfg.model.emb_dim, 
                "feed_forward_dim": self.cfg.model.feed_forward_dim, 
                "pooling_type": self.cfg.model.pooling_type, 
                "dropout": self.cfg.model.dropout, 
                "padding_idx": self.tokenizer.pad_token_id,
                "hidden_dim": self.cfg.model.hidden_dim, 
            }
        return TransformerEncoder(**encoder_arg)

    def _tokenize(self, text):
        return self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.cfg.model.max_seq_len,
            return_tensors="pt"
        )
    
    def _encode_documents(self, documents):
        # evaluation mode to avoid dropouts
        self.document_encoder.eval()

        tokenized_vectors = []

        # saves compute to use no_grad()
        with torch.no_grad():
            for start in range(0, len(documents), self.batch_size):
                batch = documents[start : start + self.batch_size]
                tokens = self._tokenize([document.GetText() for document in batch])

                # important .to(device) for gpu speeds
                tokenized_vectors.append(self.document_encoder(tokens["input_ids"].to(self.device), 
                                                          tokens["attention_mask"].to(self.device)))

        return torch.cat(tokenized_vectors, dim=0)

    def CalculateScores(self, queries: list[str]):
        self.query_encoder.eval()

        tokenized_vectors = []

        with torch.no_grad():
            for start in range(0, len(queries), self.batch_size):
                batch = queries[start : start + self.batch_size]
                tokens = self._tokenize(batch)

                tokenized_vectors.append(self.query_encoder(tokens["input_ids"].to(self.device), 
                                                            tokens["attention_mask"].to(self.device)))

            tokenized_vectors = torch.cat(tokenized_vectors, dim=0)
            scores = tokenized_vectors @ self.document_vectors.T
        return scores.cpu().numpy()

