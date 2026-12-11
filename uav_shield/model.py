"""UAV-Shield: Frozen-backbone position-aware multiscale prototype memory."""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .spectral_shield import spectral_lowpass


class UAVShield(nn.Module):
    """Training-free position-aware prototype memory detector for aerial VAD.

    Default hyperparameters match the paper configuration across all four benchmarks:
        cutoff=0.40, grid_size=32, gamma=0.20, mem_size=10240, k_nn=3, topk=20.
    """

    def __init__(
        self,
        cutoff: float = 0.40,
        grid_size: int = 32,
        gamma: float = 0.20,
        mem_size: int = 10240,
        k_nn: int = 3,
        topk: int = 20,
        weights_path: Optional[str] = None,
        pretrained: bool = True,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.cutoff = cutoff
        self.grid_size = grid_size
        self.gamma = gamma
        self.mem_size = mem_size
        self.k_nn = k_nn
        self.topk = topk
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.encoder = timm.create_model(
            "pvt_v2_b2",
            pretrained=(pretrained and weights_path is None),
            features_only=True,
            out_indices=(1, 2, 3),  # Stages 2, 3, 4: channels 128, 320, 512
        )
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.encoder.load_state_dict(state, strict=False)

        self.encoder.to(self.device).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size, device=self.device),
            torch.linspace(-1.0, 1.0, grid_size, device=self.device),
            indexing="ij",
        )
        pos = torch.stack([yy, xx], dim=-1).reshape(1, grid_size * grid_size, 2) * gamma
        self.register_buffer("pos_embed", pos)
        self.register_buffer("memory_bank", torch.empty(0, 962, device=self.device))

    def extract_descriptors(self, imgs: torch.Tensor) -> torch.Tensor:
        """Extract position-aware unit-norm patch descriptors Z in R^(B x G^2 x 962)."""
        x = spectral_lowpass(imgs, self.cutoff)
        f2, f3, f4 = self.encoder(x)
        g = (self.grid_size, self.grid_size)
        aligned = torch.cat(
            [
                F.adaptive_avg_pool2d(f2.float(), g),
                F.interpolate(f3.float(), size=g, mode="bilinear", align_corners=False),
                F.interpolate(f4.float(), size=g, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        pooled = F.avg_pool2d(aligned, kernel_size=3, stride=1, padding=1)
        app = F.normalize(pooled, p=2, dim=1)
        app = app.permute(0, 2, 3, 1).reshape(imgs.shape[0], self.grid_size ** 2, 960)
        pos = self.pos_embed.expand(imgs.shape[0], -1, -1)
        return F.normalize(torch.cat([app, pos], dim=-1), p=2, dim=-1)

    @torch.no_grad()
    def build_memory_bank(self, batches: List[torch.Tensor], seed: int = 42) -> torch.Tensor:
        """Construct the fixed normal prototype bank M in R^(K_mem x 962)."""
        chunks = []
        for batch in batches:
            z = self.extract_descriptors(batch.to(self.device))
            chunks.append(z.reshape(-1, 962))
        pool = torch.cat(chunks, dim=0)
        torch.manual_seed(seed)
        perm = torch.randperm(pool.shape[0], device=self.device)[: self.mem_size]
        self.memory_bank = pool[perm].contiguous()
        return self.memory_bank

    def forward(self, imgs: torch.Tensor):
        """Return raw frame anomaly scores e_t (B,) and patch distance maps (B, G, G)."""
        if self.memory_bank.numel() == 0:
            raise RuntimeError("Memory bank is empty. Call build_memory_bank() first.")
        z = self.extract_descriptors(imgs)
        sim = torch.matmul(z, self.memory_bank.t())  # (B, G^2, K_mem)
        knn_sim = sim.topk(self.k_nn, dim=-1).values.mean(dim=-1)
        patch_dist = 1.0 - knn_sim  # (B, G^2)
        frame_score = patch_dist.topk(self.topk, dim=1).values.mean(dim=1)  # (B,)
        patch_map = patch_dist.view(imgs.shape[0], self.grid_size, self.grid_size)
        return frame_score, patch_map
