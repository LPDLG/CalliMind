"""Visual feature resampling with learned latent queries."""

import torch
from torch import nn
from einops import repeat
from .attention import PerceiverAttention
from .feed_forward import FeedForward


class PerceiverResampler(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=6,
        dim_head=64,
        heads=8,
        num_learns=3,
        ff_mult=4,
    ):
        super().__init__()
        self.learns = nn.Parameter(torch.randn(num_learns, dim))

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                        FeedForward(dim=dim, mult=ff_mult),
                    ]
                )
            )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): image features
                shape (b, 256, 4096)
        Returns:
            shape (b, 3, 4096) where 3 is self.num_learns
        """
        b, n, d = x.shape


        learns = repeat(self.learns, "n d -> b n d", b=b)


        for attn, ff in self.layers:

            learns = attn(x, learns) + learns
            learns = ff(learns) + learns

        return self.norm(learns)
