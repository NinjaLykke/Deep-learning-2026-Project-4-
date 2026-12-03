import hydra
import torch
import os
import random

from transformers import BertTokenizer
from torch.utils.data import DataLoader

from src.data_utils.corpus import Corpus
from src.retrievers.models.encoder import TransformerEncoder
from src.training.trainer import Trainer

pretrained_model = "prajjwal1/bert-small"

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')

    tokenizer = BertTokenizer.from_pretrained(pretrained_model)
    batch_size = cfg.model.batch_size
    target_epochs = 10

    #make checkpoint dir for saving if it doesnt exist
    os.makedirs(f'{cfg.base_path}/weights', exist_ok=True)
    checkpoint_path = f'{cfg.base_path}/weights/checkpoint.pt'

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

    # helper function
    def batch_tokenize(batch):
        questions, answers = zip(*batch)
        answer = [random.choice(answer_) for answer_ in answers]

        query_batch = tokenizer(
            list(questions),
            padding=True,
            truncation=True,
            max_length=cfg.model.max_seq_len,
            return_tensors="pt"
        )

        doc_batch = tokenizer(
            answer,
            padding=True,
            truncation=True,
            max_length=cfg.model.max_seq_len,
            return_tensors="pt"
        )
        return query_batch, doc_batch

    # The query, document training pairs

    training_pairs = [(corpus.train["question"][idx], corpus.train["text"][idx])
                      for idx in range(corpus.train.num_rows)]

    train_loader = DataLoader(
        training_pairs,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=batch_tokenize
    )

    query_encoder = TransformerEncoder(**encoder_arg)
    document_encoder = TransformerEncoder(**encoder_arg)


    # check if checkpoint.pt exists in /weights meaning training should continue from there
    checkpoint_exist = os.path.exists(checkpoint_path)

    if checkpoint_exist:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        query_encoder.load_state_dict(checkpoint["query_encoder"])
        document_encoder.load_state_dict(checkpoint["document_encoder"])

        finished_epochs = checkpoint["epochs"]

    # if checkpoint.pt doesnt exist initialize from pretrained weights and fine tune
    else:
        query_encoder.load_pretrained_weights()
        document_encoder.load_pretrained_weights()

        finished_epochs = 0


    trainer = Trainer(
        query_encoder=query_encoder,
        document_encoder=document_encoder,
        learning_rate=2e-5,
        weight_decay=0.01
    )

    # sanity check that it runs on cuda
    print(f"device: {trainer.device}")

    if checkpoint_exist:
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])

    assert (target_epochs - finished_epochs) >= 0, "target epoch less than finished"

    epoch_loss = trainer.train(train_load=train_loader, epochs=target_epochs - finished_epochs)

    torch.save({
        "epochs": target_epochs,
        "query_encoder": trainer.query_encoder.state_dict(),
        "document_encoder": trainer.document_encoder.state_dict(),
        "optimizer": trainer.optimizer.state_dict()
    }, checkpoint_path)

    print(f'saved checkpoint to {checkpoint_path}, total epochs ran: {target_epochs}')

    return epoch_loss


if __name__ == '__main__':
    main()