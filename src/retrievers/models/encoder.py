import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
# to initialize pretrained weights
from transformers import BertModel, BertConfig

#Multi-Head Self-Attention (MHSA)
class MHSA(nn.Module):
    def __init__(self, n_heads: int, emb_dim: int, dropout: float):
        super().__init__()

        assert emb_dim % n_heads == 0, "emb_dim not divisible by n_heads"

        self.capture_attention = False
        self.last_attention = None

        self.emb_dim = emb_dim
        self.n_heads = n_heads
        #Dimension for each individual head
        self.d_k = emb_dim//n_heads
        #values 
        self.V_h = nn.Linear(emb_dim, emb_dim)
        #queries
        self.Q_h = nn.Linear(emb_dim, emb_dim)
        #keys
        self.K_h = nn.Linear(emb_dim, emb_dim)
        #back to the overall model dimension
        self.O = nn.Linear(emb_dim, emb_dim)
        #dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        batch_size, seq_len, _ = x.shape
        #view: Transform tensor to divide embedding dimension -> $h$ heads.
        #transpose: Swap seq_len and n_heads
        #values 
        V = self.V_h(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        #queries
        Q = self.Q_h(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        #keys
        K = self.K_h(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        #(Q*K^T)/sqrt(d_k)
        Sa = torch.matmul(Q,K.transpose(-2, -1))/sqrt(self.d_k)

        #mask helps softmax
        if mask is not None:
            Sa = Sa.masked_fill(mask[:, None, None, :] == 0, -1e9)
        #Attention weights
        attention_w = F.softmax(Sa, dim=-1)
        if self.capture_attention:
            self.last_attention = attention_w.detach().cpu()
        attention_w = self.dropout(attention_w)

        #Weighted sum Values
        SaX = torch.matmul(attention_w, V)
        SaX = SaX.transpose(1, 2).contiguous().view(batch_size, seq_len, self.emb_dim)

        return self.O(SaX)

#Position-wise Feed-Forward Network(MLP): FFN(x) = max(0, xW1 + b1)W2 + b2
class FFN(nn.Module):
    def __init__(self, emb_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        #Fully Connected layer 1
        self.FC1 = nn.Linear(emb_dim, feed_forward_dim)
        #Fully Connected layer 2
        self.FC2 = nn.Linear(feed_forward_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #ReLU activation in between
        return self.FC2(F.gelu(self.FC1(x)))
    
#Transformer layers (MHSA and FFN)
class Transformer_layers(nn.Module):
    def __init__(self, emb_dim: int, n_heads: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        #Multi-Head Self-Attention
        self.MHSA = MHSA(n_heads=n_heads, emb_dim=emb_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(emb_dim, eps=1e-12)
        #Position-wise Feed-Forward Network
        self.FFN = FFN(emb_dim, feed_forward_dim, dropout)
        self.norm2 = nn.LayerNorm(emb_dim, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        #update token representation
        #Multi-Head Self-Attention
        MHSA_out = self.MHSA(x, mask=mask)
        x = self.norm1(x + self.dropout(MHSA_out))
        #Position-wise Feed-Forward Network
        FFN_out = self.FFN(x)
        x = self.norm2(x + self.dropout(FFN_out))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, n_layers: int, n_heads: int, emb_dim: int, feed_forward_dim: int, pooling_type: str, dropout: float, padding_idx: int, hidden_dim: int):
        super().__init__()

        assert pooling_type in ["cls", "mean", "max"], "pooling type is wrong"

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.feed_forward_dim = feed_forward_dim
        self.pooling_type = pooling_type
        self.dropout = dropout
        self.padding_idx = padding_idx
        self.hidden_dim = hidden_dim

        self.setup_model()

    def setup_model(self):
        self.token_embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.emb_dim,
            padding_idx=self.padding_idx
        )

        self.position_embedding = nn.Embedding(
            num_embeddings=self.max_seq_len,
            embedding_dim=self.emb_dim
        )

        self.token_type_embedding = nn.Embedding(
            num_embeddings=2,
            embedding_dim=self.emb_dim
        )
        self.embedding_layer_norm = nn.LayerNorm(self.emb_dim, eps=1e-12)
        self.embedding_dropout = nn.Dropout(self.dropout)

        self.model = nn.ModuleList([
            Transformer_layers(
                emb_dim=self.emb_dim,
                n_heads=self.n_heads,
                feed_forward_dim=self.feed_forward_dim,
                dropout=self.dropout
            )
            for _ in range(self.n_layers)
        ])

        # map pooled to DPR vector
        self.projection = nn.Linear(self.emb_dim, self.hidden_dim)
 
    def pool(self, x: torch.Tensor, mask: torch.Tensor):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.pooling_type == 'cls':
            #classification token pooling
            #very first token vector s.221
            return x[:, 0, :]

        # calculate valid tokens to use for mean pooling and max
        valid = mask.bool().unsqueeze(-1)
        
        if self.pooling_type == 'max':
            #max pooling aggregation s. 258

            x = x.masked_fill(~valid, -torch.inf)
            return x.max(dim=1).values
        
        if self.pooling_type == 'mean':
            #mean pooling aggeration s.257
            x = x * valid

            return x.sum(dim=1) / valid.sum(dim=1)

    def load_pretrained_weights(self, model_name = "prajjwal1/bert-small"):
        config = BertConfig.from_pretrained(model_name)
        pretrained_model_state_dict = BertModel.from_pretrained(model_name, config=config).state_dict()

        with torch.no_grad():
            # copy the base case embeddings
            embedding_weights_map = {
                "embeddings.word_embeddings.weight" : self.token_embedding.weight,
                "embeddings.position_embeddings.weight" : self.position_embedding.weight,
                "embeddings.token_type_embeddings.weight" : self.token_type_embedding.weight,
                "embeddings.LayerNorm.weight" : self.embedding_layer_norm.weight,
                "embeddings.LayerNorm.bias" : self.embedding_layer_norm.bias,
            }
            for pretrained_model_state_name, target in embedding_weights_map.items():
                target.copy_(pretrained_model_state_dict[pretrained_model_state_name])

            # helper function for copying to the layers
            def copy(target, name):
                     target.load_state_dict({
                         key: pretrained_model_state_dict[f"{name}.{key}"]
                         for key in ("weight", "bias")
                     })

            for i, layer in enumerate(self.model):
                layer_str = f"encoder.layer.{i}."
                for target, layer_name in [
                    (layer.MHSA.Q_h, "attention.self.query"),
                    (layer.MHSA.K_h, "attention.self.key"),
                    (layer.MHSA.V_h, "attention.self.value"),
                    (layer.MHSA.O, "attention.output.dense"),
                    (layer.norm1, "attention.output.LayerNorm"),
                    (layer.FFN.FC1, "intermediate.dense"),
                    (layer.FFN.FC2, "output.dense"),
                    (layer.norm2, "output.LayerNorm"),
                ]:
                    copy(target, layer_str + layer_name)



    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Run a forward pass on the model
        """
        batch_size, seq_len = input_ids.shape

        assert seq_len <= self.max_seq_len, "too long sequence"

        if mask is None:
            mask = torch.ones_like(input_ids)

        # positions for the positional embedding
        token_positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size,seq_len)

        token_type_ids = torch.zeros_like(input_ids)

        x = self.token_embedding(input_ids) + self.position_embedding(token_positions) + self.token_type_embedding(token_type_ids)
        x = self.embedding_layer_norm(x)
        x = self.embedding_dropout(x)

        for layer in self.model:
            x = layer(x, mask)

        pooled = self.pool(x, mask)
        return self.projection(pooled)