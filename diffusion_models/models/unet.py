"""UNet architecture for diffusion models."""
import torch
import torch.nn as nn
import math


class TimeEmbedding(nn.Module):
    """Sinusoidal time step embedding (Transformer-style positional encoding)."""

    def __init__(self, dim):
        """
        Args:
            dim: Embedding dimension
        """
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Create sinusoidal embeddings for timesteps.

        Args:
            t: Time steps (batch_size,) - integer timesteps from 0 to T

        Returns:
            Embeddings (batch_size, dim)
        """
        device = t.device
        half_dim = self.dim // 2

        # Frequency schedule: 10000^(2i/d)
        # We compute: log(10000) / log(e) = log(10000)
        # frequencies = 10000^(-2i/d) for i in [0, half_dim)
        freqs = torch.exp(
            torch.arange(half_dim, dtype=torch.float32, device=device)
            * -(math.log(10000.0) / half_dim)
        )

        # t becomes (batch_size, 1), freqs is (half_dim,)
        # t * freqs will be (batch_size, half_dim)
        t = t.float().unsqueeze(1) * freqs.unsqueeze(0)

        # Concatenate sin and cos embeddings
        # (batch_size, half_dim + half_dim) = (batch_size, dim)
        emb = torch.cat([torch.sin(t), torch.cos(t)], dim=-1)

        return emb


class ResidualBlock(nn.Module):
    """Residual block with time conditioning."""

    def __init__(self, in_channels, out_channels, time_emb_dim):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            time_emb_dim: Dimension of time embedding
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # First convolution block
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Time embedding projection
        # Projects time embedding to a bias that's added to the first conv output
        self.time_emb_proj = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.SiLU(),  # Swish activation
        )

        # Second convolution block
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Skip connection projection (if in_channels != out_channels)
        if in_channels != out_channels:
            self.skip_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_proj = None

    def forward(self, x, time_emb):
        """
        Args:
            x: Input tensor (batch_size, in_channels, height, width)
            time_emb: Time embedding (batch_size, time_emb_dim)

        Returns:
            Output tensor (batch_size, out_channels, height, width)
        """
        # Store residual for skip connection
        residual = x

        # First conv block: norm -> activation -> conv
        h = self.norm1(x)
        h = torch.nn.functional.silu(h)  # SiLU activation
        h = self.conv1(h)

        # Add time conditioning to the first conv output
        # time_emb_proj has shape (batch_size, out_channels)
        # We need to reshape it to (batch_size, out_channels, 1, 1) for broadcasting
        time_emb_proj = self.time_emb_proj(time_emb)
        time_emb_proj = time_emb_proj.view(time_emb_proj.shape[0], -1, 1, 1)
        h = h + time_emb_proj

        # Second conv block: norm -> activation -> conv
        h = self.norm2(h)
        h = torch.nn.functional.silu(h)
        h = self.conv2(h)

        # Skip connection
        if self.skip_proj is not None:
            residual = self.skip_proj(residual)

        return h + residual


class AttentionBlock(nn.Module):
    """Multi-head self-attention block for feature refinement."""

    def __init__(self, channels, num_heads=8):
        """
        Args:
            channels: Number of channels
            num_heads: Number of attention heads
        """
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        assert (
            channels % num_heads == 0
        ), f"channels ({channels}) must be divisible by num_heads ({num_heads})"

        # Layer normalization
        self.norm = nn.GroupNorm(32, channels)

        # Query, key, value projections
        self.qkv = nn.Linear(channels, channels * 3)

        # Output projection
        self.out_proj = nn.Linear(channels, channels)

        # Scale factor for attention
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        """
        Args:
            x: Input tensor (batch_size, channels, height, width)

        Returns:
            Output tensor (batch_size, channels, height, width)
        """
        batch_size, channels, height, width = x.shape

        # Normalize
        h = self.norm(x)

        # Reshape to sequence: (batch, channels, height, width) -> (batch, height*width, channels)
        h = h.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)

        # Compute query, key, value
        qkv = self.qkv(h)
        qkv = qkv.reshape(batch_size, height * width, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention: (Q @ K^T / sqrt(d_k)) @ V
        # q: (batch, num_heads, seq_len, head_dim)
        # k: (batch, num_heads, seq_len, head_dim)
        # v: (batch, num_heads, seq_len, head_dim)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (batch, num_heads, seq_len, seq_len)
        attn = torch.softmax(scores, dim=-1)  # (batch, num_heads, seq_len, seq_len)

        # Apply attention to values
        context = torch.matmul(attn, v)  # (batch, num_heads, seq_len, head_dim)

        # Merge heads
        context = context.permute(0, 2, 1, 3).reshape(
            batch_size, height * width, channels
        )

        # Output projection
        out = self.out_proj(context)

        # Residual connection
        h = h + out

        # Reshape back to spatial: (batch, height*width, channels) -> (batch, channels, height, width)
        h = h.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)

        return x + h  # Skip connection from input


class UNet(nn.Module):
    """
    UNet architecture for diffusion models.

    Structure:
    - Time embedding
    - Input projection
    - Encoder (downsampling with residual blocks)
    - Bottleneck
    - Decoder (upsampling with residual blocks and skip connections)
    - Output projection
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dims,
        time_emb_dim=128,
        num_heads=8,
        num_residual_blocks=2,
        attention_at_resolutions=(16, 8),
    ):
        """
        Args:
            in_channels: Number of input channels (e.g., 3 for RGB images)
            out_channels: Number of output channels (same as input for noise prediction)
            hidden_dims: List of channel dimensions for each level (e.g., [64, 128, 256, 512])
            time_emb_dim: Dimension of time embedding (default 128)
            num_heads: Number of attention heads (default 8)
            num_residual_blocks: Number of residual blocks per level (default 2)
            attention_at_resolutions: Spatial resolutions where to apply attention (default (16, 8))
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dims = hidden_dims
        self.time_emb_dim = time_emb_dim
        self.num_residual_blocks = num_residual_blocks
        self.attention_at_resolutions = attention_at_resolutions

        # Time embedding
        self.time_embedding = TimeEmbedding(time_emb_dim)
        # Project time embedding for use in residual blocks
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        # Input projection: project from in_channels to first hidden dim
        self.input_proj = nn.Conv2d(in_channels, hidden_dims[0], kernel_size=3, padding=1)

        # Encoder (downsampling)
        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()

        in_dim = hidden_dims[0]
        for i, out_dim in enumerate(hidden_dims[1:], 1):
            # Add residual blocks at this level
            level_blocks = nn.ModuleList()
            for _ in range(num_residual_blocks):
                level_blocks.append(ResidualBlock(in_dim, out_dim, time_emb_dim))
                in_dim = out_dim

                # Add attention if at a specified resolution
                # This is a simplified version - resolution depends on image size
                if i < len(hidden_dims) - 1:  # Not at the last level
                    level_blocks.append(AttentionBlock(out_dim, num_heads))

            self.encoder.append(level_blocks)

            # Downsampling: stride 2 convolution
            self.downsample.append(
                nn.Conv2d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)
            )

        # Bottleneck (at the deepest level)
        self.bottleneck = nn.ModuleList()
        for _ in range(num_residual_blocks):
            self.bottleneck.append(ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim))
            self.bottleneck.append(AttentionBlock(hidden_dims[-1], num_heads))

        # Decoder (upsampling)
        self.decoder = nn.ModuleList()
        self.upsample = nn.ModuleList()

        # Traverse hidden_dims in reverse (skip the last one since it's used in bottleneck)
        for i, out_dim in enumerate(reversed(hidden_dims[:-1])):
            # Each level gets input from upsampling + skip connection
            # So input dim is 2 * current dim (before this level)
            prev_dim = hidden_dims[-(i + 1)]

            # Upsampling
            self.upsample.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(prev_dim, out_dim, kernel_size=3, padding=1),
                )
            )

            # Residual blocks at this level
            level_blocks = nn.ModuleList()
            in_dim = out_dim + (hidden_dims[-(i + 2)] if i < len(hidden_dims) - 1 else out_dim)
            for _ in range(num_residual_blocks):
                level_blocks.append(ResidualBlock(in_dim, out_dim, time_emb_dim))
                in_dim = out_dim

                # Add attention
                if i < len(hidden_dims) - 1:
                    level_blocks.append(AttentionBlock(out_dim, num_heads))

            self.decoder.append(level_blocks)

        # Output projection
        self.output_norm = nn.GroupNorm(32, hidden_dims[0])
        self.output_proj = nn.Conv2d(hidden_dims[0], out_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        """
        Args:
            x: Input tensor (batch_size, in_channels, height, width)
            t: Time steps (batch_size,)

        Returns:
            Output tensor (batch_size, out_channels, height, width)
        """
        # Get time embedding
        t_emb = self.time_embedding(t)  # (batch_size, time_emb_dim)
        t_emb = self.time_mlp(t_emb)  # (batch_size, time_emb_dim)

        # Input projection
        h = self.input_proj(x)  # (batch, hidden_dims[0], H, W)

        # Encoder with skip connections
        skip_connections = [h]
        for level_idx, level_blocks in enumerate(self.encoder):
            for block in level_blocks:
                if isinstance(block, ResidualBlock):
                    h = block(h, t_emb)
                else:  # AttentionBlock
                    h = block(h)
            skip_connections.append(h)

            # Downsample
            h = self.downsample[level_idx](h)

        # Bottleneck
        for block in self.bottleneck:
            if isinstance(block, ResidualBlock):
                h = block(h, t_emb)
            else:  # AttentionBlock
                h = block(h)

        # Decoder with skip connections
        for level_idx, level_blocks in enumerate(self.decoder):
            # Upsample
            h = self.upsample[level_idx](h)

            # Concatenate skip connection from encoder
            skip = skip_connections[-(level_idx + 2)]
            h = torch.cat([h, skip], dim=1)

            # Apply residual blocks
            for block in level_blocks:
                if isinstance(block, ResidualBlock):
                    h = block(h, t_emb)
                else:  # AttentionBlock
                    h = block(h)

        # Output projection
        h = self.output_norm(h)
        h = torch.nn.functional.silu(h)
        out = self.output_proj(h)

        return out
