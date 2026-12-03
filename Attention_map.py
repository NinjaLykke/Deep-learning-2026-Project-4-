import torch
import matplotlib.pyplot as plt
from transformers import BertTokenizer
from src.retrievers.models.encoder import TransformerEncoder
import hydra

# random query and load checkpoint from squad
QUERY = "What is the capital of France?"
CHECKPOINT = "weights/checkpoint_Squad_5.pt"  

tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-small")

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):

    encoder_arg = {
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": cfg.model.max_seq_len, 
            "n_layers": cfg.model.n_layers, 
            "n_heads": cfg.model.n_heads, 
            "emb_dim": cfg.model.emb_dim, 
            "feed_forward_dim": cfg.model.feed_forward_dim, 
            "pooling_type": cfg.model.pooling_type, 
            "dropout": cfg.model.dropout, 
            "padding_idx": tokenizer.pad_token_id,
            "hidden_dim": cfg.model.hidden_dim, 
        }

    encoder = TransformerEncoder(**encoder_arg)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    encoder.load_state_dict(checkpoint["query_encoder"])

    #avoid sudden dropout
    encoder.eval()

    # activate weight capturing
    for layer in encoder.model:
        layer.MHSA.capture_attention = True

    tokens = tokenizer(QUERY, return_tensors="pt", truncation=True, max_length=512)

    encoder(
            tokens["input_ids"],
            tokens["attention_mask"],
            )

    labels = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0])
    attention = encoder.model[0].MHSA.last_attention[0, 0].numpy()

    plt.imshow(attention, cmap="viridis")
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Key token")
    plt.ylabel("Query token")
    plt.title("Layer 1, Head 1")
    plt.colorbar(label="Attention")
    plt.tight_layout()
    plt.savefig("attention_map.png")
    plt.show()

main()