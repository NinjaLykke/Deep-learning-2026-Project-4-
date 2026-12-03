import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """

        scores = queries @ documents.T

        target = torch.arange(scores.size(0), device=scores.device)

        return torch.nn.functional.cross_entropy(scores, target, reduction="none")

        # direct implementation
        # scores = queries @ documents.T

        # diag_scores = scores.diagonal()

        # denominator = torch.exp(scores).sum(dim=1)

        # loss = torch.exp(diag_scores)/denominator
        # loss = -torch.log(loss)
        # return loss

        # more numerically stable version using log calculation rules
        # scores = queries @ documents.T
        # denominator = torch.logsumexp(scores, dim=1)
        # return denominator - scores.diagonal()