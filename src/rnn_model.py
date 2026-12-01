"""GRU for the RNN experiment (#81).

A GRU reads the season sequence (oldest first); its last hidden state is joined with the non-stat inputs and
passed through one hidden layer to the same two heads as the network (nn_model.ContractMLP):
  - aav head:   1 output, log AAV share of the luxury-tax threshold (D-19)
  - years head: 5 logits, contract length class 1 / 2 / 3 / 4-5 / 6+
The loss is nn_model.combined_loss, unchanged.
"""
import torch
from torch import nn


class ContractGRU(nn.Module):
    def __init__(self, n_seq: int, n_static: int, gru_hidden: int = 32, head_hidden: int = 32,
                 dropout: float = 0.3, n_buckets: int = 5):
        super().__init__()
        self.gru = nn.GRU(n_seq, gru_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(gru_hidden + n_static, head_hidden), nn.ReLU(), nn.Dropout(dropout))
        self.aav_head = nn.Linear(head_hidden, 1)
        self.years_head = nn.Linear(head_hidden, n_buckets)

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """seq (batch, seq_len, n_seq), static (batch, n_static) -> (log share [batch], logits [batch, n_buckets])."""
        _, h = self.gru(seq)
        z = self.head(torch.cat([h[-1], static], dim=1))
        return self.aav_head(z).squeeze(-1), self.years_head(z)
