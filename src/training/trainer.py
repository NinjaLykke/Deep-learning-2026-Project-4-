import torch
import torch.nn as nn
from src.training.loss import DPRLoss

class Trainer:
    def __init__(self, query_encoder, document_encoder, learning_rate, weight_decay):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = DPRLoss()

        self.query_encoder = query_encoder.to(self.device)
        self.document_encoder = document_encoder.to(self.device)

        params = (list(self.query_encoder.parameters()) + list(self.document_encoder.parameters()))

        self.optimizer = torch.optim.AdamW(params=params, lr=learning_rate, weight_decay=weight_decay)
        
    def encode_batch(self, encoder, batch):

        return encoder(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))

    def train(self, train_load, epochs = 1):
        epoch_loss = []

        for epoch in range(epochs):
            self.query_encoder.train()
            self.document_encoder.train()

            total_loss = 0
            total_data = 0

            for query_batch, doc_batch in train_load:
                query_vec = self.encode_batch(self.query_encoder, query_batch)
                doc_vec = self.encode_batch(self.document_encoder, doc_batch)

                assert query_vec.shape[0] == doc_vec.shape[0], "query_vec and doc_vec mismatch dim"

                batch_size = query_vec.shape[0]

                batch_loss = self.criterion(query_vec, doc_vec)
                batch_loss_mean = batch_loss.mean()

                self.optimizer.zero_grad()
                batch_loss_mean.backward()
                self.optimizer.step()

                total_loss += batch_loss_mean.sum().item() * batch_size
                total_data += batch_size

            mean_loss = total_loss / total_data
            epoch_loss.append(mean_loss)

            print(f"Epoch {epoch + 1}/{epochs}, loss: {mean_loss:.4f}")
            
        return epoch_loss