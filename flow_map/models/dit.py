from pathlib import Path
from torch import Tensor
from torch.nn.attention.flex_attention import (
    BlockMask,
    flex_attention,
    FlexKernelOptions,
)
import math
import typing

import einops
import flash_attn

import flash_attn.layers.rotary
import huggingface_hub
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from importlib.util import find_spec

HAS_FLASH_4 = find_spec("flash_attn.cute") is not None
env_val = os.getenv("DIT_USE_COMPILE", "0").lower()
USE_COMPILE = env_val in ["1", "true", "yes", "on"]
print(f"DIT: {USE_COMPILE=} {HAS_FLASH_4=}")

if USE_COMPILE:
    torch_compile_deco = torch.compile(
        model=None,
        mode=None,
        dynamic=False,
        # options={"max_autotune": True, "triton.cudagraphs": False},
        options={
            "epilogue_fusion": True,
            "max_autotune": True,
            "shape_padding": False,
            "triton.cudagraphs": False,
            "coordinate_descent_tuning": True,
        },
    )
    jit_deco = lambda x: x
else:
    torch_compile_deco = lambda x: x
    jit_deco = torch.compile(
        model=None,
        mode=None,
        dynamic=False,
        # options={"max_autotune": True, "triton.cudagraphs": False},
        options={
            "epilogue_fusion": True,
            "max_autotune": True,
            "shape_padding": True,
            "triton.cudagraphs": False,
            "coordinate_descent_tuning": True,
        },
    )
    # jit_deco = torch.jit.script

# Flags required to enable jit fusion kernels
torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_cpu(True)
torch._C._jit_override_can_fuse_on_gpu(True)


def bias_dropout_add_scale(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
    training: bool,
) -> torch.Tensor:
    if bias is not None:
        out = scale * F.dropout(x + bias, p=prob, training=training)
    else:
        out = scale * F.dropout(x, p=prob, training=training)

    if residual is not None:
        out = residual + out
    return out


def get_bias_dropout_add_scale(training):
    def _bias_dropout_add(x, bias, scale, residual, prob):
        return bias_dropout_add_scale(x, bias, scale, residual, prob, training)

    return _bias_dropout_add


# function overload
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


@jit_deco
def bias_dropout_add_scale_fused_train(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
) -> torch.Tensor:
    return bias_dropout_add_scale(x, bias, scale, residual, prob, True)


@jit_deco
def bias_dropout_add_scale_fused_inference(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
) -> torch.Tensor:
    return bias_dropout_add_scale(x, bias, scale, residual, prob, False)


@jit_deco
def modulate_fused(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return modulate(x, shift, scale)


class Rotary(torch.nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x, seq_dim=1):
        seq_len = x.shape[seq_dim]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(x.shape[seq_dim], device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            # dims are: batch, seq_len, qkv, head, dim
            self.cos_cached = emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
            self.sin_cached = emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
            # This makes the transformation on v an identity.
            self.cos_cached[:, :, 2, :, :].fill_(1.0)
            self.sin_cached[:, :, 2, :, :].fill_(0.0)

        return self.cos_cached, self.sin_cached


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# def split_and_apply_rotary_pos_emb(
#     qkv,
#     rotary_cos_sin,
# ):
#     with torch.amp.autocast(device_type=qkv.device.type, enabled=False):
#         cos, sin = rotary_cos_sin
#         cos = cos.to(qkv.dtype)
#         sin = sin.to(qkv.dtype)
#         cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
#         sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]
#         q, k, v = qkv.chunk(3, dim=2)
#         q = flash_attn.layers.rotary.apply_rotary_emb_torch(q.squeeze(dim=2), cos, sin)
#         k = flash_attn.layers.rotary.apply_rotary_emb_torch(k.squeeze(dim=2), cos, sin)
#         v = v.squeeze(dim=2)
#     return q, k, v


def apply_rotary_pos_emb(qkv, cos, sin, use_flash=True):
    cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]

    if use_flash:
        return flash_attn.layers.rotary.apply_rotary_emb_qkv_(qkv, cos, sin)
    else:
        q, k, v = qkv.unbind(dim=2)

        def apply_rotary(x, cos, sin):

            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)

            return x * cos + rotate_half(x) * sin

        q_rotated = apply_rotary(q, cos, sin)
        k_rotated = apply_rotary(k, cos, sin)

        return torch.stack([q_rotated, k_rotated, v], dim=2)


def regular_attention_multi_headed(q, k, v, tq=None, tk=None, tv=None):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        attention_output = F.scaled_dot_product_attention(
            query=q.transpose(1, 2),
            key=k.transpose(1, 2),
            value=v.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )
    # [batch_size, seq_len, num_heads, head_dim]
    attention_output = attention_output.transpose(1, 2)
    return einops.rearrange(attention_output, "b s h d -> b s (h d)")


class LearnableLossWeighting(nn.Module):
    def __init__(self, cond_dim, is_flow=True, hidden_dim=128):
        super().__init__()

        self.s_embed = TimestepEmbedder(cond_dim)
        if not is_flow:
            self.t_embed = TimestepEmbedder(cond_dim)
        else:
            self.t_embed = None

        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Initialize the last layer to zero so that initially e^-w = 1
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, s, t=None):
        emb = self.s_embed(s)
        if t is not None and self.t_embed is not None:
            emb_t = self.t_embed(t)
            emb = emb + emb_t
        return self.mlp(emb).squeeze(-1)


#################################################################################
#                                  Layers                                       #
#################################################################################
class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight


def residual_linear(x, W, x_skip, residual_scale):
    """x_skip + residual_scale * W @ x"""
    dim_out, dim_in = W.shape[0], W.shape[1]
    return torch.addmm(
        x_skip.view(-1, dim_out), x.view(-1, dim_in), W.T, alpha=residual_scale
    ).view(*x.shape[:-1], dim_out)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    @jit_deco
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class SquaredReLU(nn.Module):
    """
    Squared ReLU activation function: f(x) = max(0, x)^2
    """

    def forward(self, x):
        return torch.pow(torch.relu(x), 2)


class TimestepEmbedderSquaredReLU(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            SquaredReLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    @jit_deco
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations.

    Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, cond_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, cond_size)
        self.num_classes = num_classes

        # TODO think of initializing with 0.02 std deviation like in original DiT paper

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core Model                                    #
#################################################################################


class DDiTBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        adaLN,
        cond_dim=None,
        mlp_ratio=4,
        dropout=0.1,
        partial_attention_mask: BlockMask | None = None,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.adaLN = adaLN
        self.softcap = 50
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )
        self.dropout2 = nn.Dropout(dropout)
        self.dropout = dropout
        self.partial_attention_mask = partial_attention_mask
        if self.partial_attention_mask is not None:
            comp_att = torch.compile(flex_attention, dynamic=False)

            # noinspection PyArgumentList
            @torch.compiler.disable(reason="it crashes...")
            def flex(q, k, v):
                return comp_att(
                    q,
                    k,
                    v,
                    block_mask=self.partial_attention_mask,
                    # kernel_options=FlexKernelOptions(
                    #     BACKEND="FLASH" if HAS_FLASH_4 else "AUTO",
                        # BLOCK_M=256,
                        # BLOCK_N=256,
                    # ),
                )

            self.flex_attn = flex
        else:
            self.flex_attn = None

        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def _get_bias_dropout_scale(self):
        return (
            bias_dropout_add_scale_fused_train
            if self.training
            else bias_dropout_add_scale_fused_inference
        )

    def custom_sdpa(self, q, k, v, softcap=-1.0):
        B, H, S, D = q.shape
        q = q / (D**0.5)
        attn_weights = torch.einsum("bhid,bhjd->bhij", q, k)  # (B, H, S, S)
        if softcap > 0.0:
            attn_weights = softcap * torch.tanh(attn_weights / softcap)
        attn_probs = torch.softmax(attn_weights, dim=-1)  # F.softmax
        output = torch.einsum("bhij,bhjd->bhid", attn_probs, v)  # (B, H, S, D)
        return output

    def forward(
        self,
        x,
        rotary_cos_sin=None,
        c=None,
        seqlens=None,
        exclude_last_token=False,
        use_jvp_attn=False,
    ):

        x_skip = x
        x = self.norm1(x)

        if self.adaLN:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
            )
            x = modulate_fused(x, shift_msa, scale_msa)

        qkv = self.attn_qkv(x)
        qkv = einops.rearrange(
            qkv, "b s (three h d) -> b s three h d", three=3, h=self.n_heads
        )
        with torch.amp.autocast(enabled=False, device_type="cuda"):
            cos, sin = rotary_cos_sin
            qkv = apply_rotary_pos_emb(
                qkv, cos.to(qkv.dtype), sin.to(qkv.dtype), use_flash=not use_jvp_attn
            )

        if use_jvp_attn:  # custom attention for JVP support
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            x = self.custom_sdpa(q, k, v, softcap=self.softcap)
            x = x.transpose(1, 2)
        elif self.partial_attention_mask is not None:
            assert self.flex_attn is not None
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            x = self.flex_attn(q, k, v)
            x = x.transpose(1, 2)  # ty:ignore[unresolved-attribute]
        else:
            x = flash_attn.flash_attn_qkvpacked_func(
                qkv,
                0.0,
                causal=False,
                softcap=self.softcap,
            )

        x = einops.rearrange(
            x,
            "b s h d -> b s (h d)",
        )

        x = self._epi(gate_mlp, gate_msa, scale_mlp, shift_mlp, x, x_skip)
        return x

    # @jit_deco
    def _epi(
        self, gate_mlp, gate_msa, scale_mlp, shift_mlp, x: Tensor, x_skip
    ) -> Tensor:
        bias_dropout_scale_fn = self._get_bias_dropout_scale()
        if self.adaLN:
            x = bias_dropout_scale_fn(
                self.attn_out(x), None, gate_msa, x_skip, self.dropout
            )
            x = bias_dropout_scale_fn(
                self.mlp(modulate_fused(self.norm2(x), shift_mlp, scale_mlp)),
                None,
                gate_mlp,
                x,
                self.dropout,
            )
        else:
            scale = torch.ones(1, device=x.device, dtype=x.dtype)
            x = bias_dropout_scale_fn(
                self.attn_out(x), None, scale, x_skip, self.dropout
            )
            x = bias_dropout_scale_fn(
                self.mlp(self.norm2(x)), None, scale, x, self.dropout
            )
        return x


class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        if x.ndim == 2:
            return self.embedding[x]
        assert x.ndim == 3
        return torch.einsum("blv,ve->ble", x, self.embedding).to(x.dtype)


class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim, adaLN, bias: bool = True):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels, bias=bias)
        self.linear.weight.data.zero_()
        if self.linear.bias is not None:
            self.linear.bias.data.zero_()
        self.adaLN = adaLN
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    @jit_deco
    def forward(self, x, c):
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
            x = modulate_fused(x, shift, scale)
        x = self.linear(x)
        return x


class DIT(nn.Module, huggingface_hub.PyTorchModelHubMixin):
    def __init__(self, config, vocab_size: int):
        super().__init__()
        if type(config) == dict:
            config = omegaconf.OmegaConf.create(config)
        self.causal = config.algo.causal_attention
        self.adaLN = not self.causal
        self.config = config
        self.vocab_size = vocab_size
        dim = config.model.hidden_size
        cond_dim = config.model.cond_dim
        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        if not self.causal:
            self.sigma_map = TimestepEmbedder(cond_dim)
        if "flm" in self.config.algo.name or "fmlm" in self.config.algo.name:
            if self.config.algo.double_temb:
                self.sigma_map_prime = TimestepEmbedder(cond_dim)
            else:
                self.sigma_map_prime = None
        self.rotary_emb = Rotary(dim // config.model.n_heads)

        if getattr(config.algo, "learnable_loss_weighting", False):
            self.learnable_loss_weighting = LearnableLossWeighting(cond_dim=cond_dim)

        blocks = []
        for _ in range(config.model.n_blocks):
            if self.causal:
                block = DDiTBlockCausal(
                    dim=dim, n_heads=config.model.n_heads, dropout=config.model.dropout
                )
            else:
                block = DDiTBlock(
                    dim=dim,
                    n_heads=config.model.n_heads,
                    cond_dim=cond_dim,
                    adaLN=self.adaLN,
                    dropout=config.model.dropout,
                )
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)

        self.output_layer = DDiTFinalLayer(
            hidden_size=dim,
            out_channels=vocab_size,
            cond_dim=cond_dim,
            adaLN=self.adaLN,
        )

        self.sigma = 1e-5
        self.scale_by_sigma = config.model.scale_by_sigma
        if "is_di4c" in config:
            self.is_di4c = config.is_di4c
        else:
            self.is_di4c = config.is_di4c = False

        if "is_di4c_deterministic" in config:
            self.is_di4c_deterministic = config.is_di4c_deterministic
        else:
            self.is_di4c_deterministic = config.is_di4c_deterministic = False

        if self.is_di4c:
            print("Using Di4C")
            # Added for Di4C:
            self.latent_feature_dim = 128
            self.latent_projection = nn.Sequential(
                nn.Linear(
                    in_features=self.latent_feature_dim,
                    out_features=self.latent_feature_dim * 4,
                ),
                nn.GELU(),
                nn.Linear(self.latent_feature_dim * 4, config.model.hidden_size),
            )

    def _get_bias_dropout_scale(self):
        if self.training:
            return bias_dropout_add_scale_fused_train
        else:
            return bias_dropout_add_scale_fused_inference

    @torch_compile_deco
    def forward(self, x, sigma, sigma_prime=None, use_jvp_attn=False):
        x = self.vocab_embed(x)

        if self.causal:
            t_cond = None
        else:
            t_emb = self.sigma_map(sigma)
            if sigma_prime is not None:
                if self.sigma_map_prime is not None:
                    t_prime_emb = self.sigma_map_prime(sigma_prime)
                else:
                    t_prime_emb = self.sigma_map(sigma_prime)
                t_emb = t_emb + t_prime_emb

            t_cond = F.silu(t_emb)

        rotary_cos_sin = self.rotary_emb(x)

        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            for i in range(len(self.blocks)):
                x = self.blocks[i](
                    x,
                    rotary_cos_sin,
                    c=t_cond,
                    seqlens=None,
                    exclude_last_token=self.is_di4c,
                    use_jvp_attn=use_jvp_attn,
                )
            x = self.output_layer(x, c=t_cond)

        return x


class RotaryFixed3D(torch.nn.Module):
    def __init__(self, dim, shape: tuple[int, int, int], base=1_000):
        super().__init__()
        assert dim % 8 == 0, f"{dim=} not divisible by 8"
        per_axis_dim = dim // 4
        inv_freq = 1.0 / (
            base ** (torch.arange(0, per_axis_dim, 2).float() / per_axis_dim)
        )
        self.seq_len = shape[0] * shape[1] * shape[2]
        self.shape = shape

        t3d = torch.cartesian_prod(
            torch.arange(shape[0]), torch.arange(shape[1]), torch.arange(shape[2])
        )
        t_norope = torch.zeros(self.seq_len, 1)
        t = torch.cat((t3d, t_norope), dim=-1)
        freqs = torch.einsum("id,j->ijd", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).view(self.seq_len, dim)
        # dims are: batch, seq_len, qkv, head, dim
        self.register_buffer(
            "cos", emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
        )
        self.register_buffer(
            "sin", emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
        )

        # This makes the transformation on v an identity.
        self.cos[:, :, 2, :, :].fill_(1.0)
        self.sin[:, :, 2, :, :].fill_(0.0)

    def forward(self, x, seq_dim=1):
        seq_len = x.shape[seq_dim]
        assert seq_len == self.seq_len, f"length {x.shape} does not match {self.shape=}"
        return self.cos.to(x), self.sin.to(x)


class _Seq2Conv(nn.Module):
    def __init__(self, fixed_shape: tuple[int, int, int]):
        super().__init__()
        self.fixed_shape = fixed_shape

    def forward(self, x):
        return einops.rearrange(
            x,
            "b (t h w) d -> b d t h w",
            t=self.fixed_shape[0],
            h=self.fixed_shape[1],
            w=self.fixed_shape[2],
        )


class _Conv2Seq(nn.Module):
    def __init__(self, fixed_shape: tuple[int, int, int]):
        super().__init__()
        self.fixed_shape = fixed_shape

    def forward(self, x):
        return einops.rearrange(
            x,
            "b d t h w -> b (t h w) d ",
            t=self.fixed_shape[0],
            h=self.fixed_shape[1],
            w=self.fixed_shape[2],
        )


class DDiTConv3DBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        adaLN,
        cond_dim=None,
        mlp_ratio=4,
        dropout=0.1,
        fixed_shape: tuple[int, int, int] = (80, 32, 32),
        space_kernel: tuple[int, int, int] = (5, 5, 5),
        time_kernel: tuple[int, int, int] = (9, 3, 3),
        n_agents: int = 32,
        n_actions: int = 5,
        partial_attention_mask: BlockMask | None = None,
        cond_mask: bool = True,
    ):
        assert dim % n_heads == 0
        super().__init__()
        self.attention = DDiTBlock(
            dim, n_heads, adaLN, cond_dim, mlp_ratio, dropout, partial_attention_mask
        )
        if cond_mask:
            self.mask_embed = nn.Linear(2 + n_actions * n_agents, dim)
        else:
            self.mask_embed = None
        self.conv = nn.Sequential(
            LayerNorm(dim),
            _Seq2Conv(fixed_shape),
            nn.Conv3d(dim, dim, space_kernel, padding="same", groups=n_heads),
            nn.GELU(approximate="tanh"),
            _Conv2Seq(fixed_shape),
            nn.Linear(dim, dim),
            LayerNorm(dim),
            nn.Dropout(dropout),
            _Seq2Conv(fixed_shape),
            nn.GELU(approximate="tanh"),
            nn.Conv3d(dim, dim, time_kernel, padding="same", groups=n_heads),
            _Conv2Seq(fixed_shape),
        )

    def forward(
        self,
        x: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        c: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        if self.mask_embed is not None:
            x = x + self.mask_embed(valid_mask)
        x = self.attention(x, rotary_cos_sin, c, None, False, False)
        x = x + self.conv(x)
        return x


class DITPlanner(nn.Module, huggingface_hub.PyTorchModelHubMixin):
    def __init__(self, config):
        super().__init__()
        if isinstance(config, dict):
            config = omegaconf.OmegaConf.create(config)
        assert not config.algo.causal_attention

        self.config = config
        fixed_shape = config.model.fixed_shape
        dim = config.model.hidden_size
        cond_dim = config.model.cond_dim
        self.vocab_dim = config.model.n_agents * config.model.n_actions
        self.vocab_embed = EmbeddingLayer(dim, self.vocab_dim)
        self.sigma_map = TimestepEmbedder(cond_dim)
        if self.config.algo.double_temb:
            self.sigma_map_prime = TimestepEmbedder(cond_dim)
        else:
            self.sigma_map_prime = None
        n_tokens = fixed_shape[0] * fixed_shape[1] * fixed_shape[2]
        ex_x = torch.empty((1, n_tokens, self.vocab_dim))
        rot_cos, rot_sin = RotaryFixed3D(dim // config.model.n_heads, fixed_shape)(ex_x)
        self.register_buffer("rot_cos", rot_cos)
        self.register_buffer("rot_sin", rot_sin)
        pos_emb = torch.cat(
            RotaryFixed3D(dim // 2, fixed_shape)(ex_x),
            dim=-1,
        )
        pos_emb = pos_emb[0, :, 0, 0, :]
        assert pos_emb.shape == (n_tokens, dim), f"{pos_emb.shape=}"
        self.register_buffer("pos_emb", pos_emb)

        if getattr(config.algo, "learnable_loss_weighting", False):
            self.learnable_loss_weighting = LearnableLossWeighting(cond_dim=cond_dim)

        if config.model.get("partial_attention", False):
            partial_attention_mask = self._make_mask(config.model.n_heads, fixed_shape)
        else:
            partial_attention_mask = None

        blocks = [
            DDiTConv3DBlock(
                dim=dim,
                n_heads=config.model.n_heads,
                cond_dim=cond_dim,
                adaLN=True,
                dropout=config.model.dropout,
                fixed_shape=fixed_shape,
                space_kernel=config.model.space_kernel,
                time_kernel=config.model.time_kernel,
                n_actions=config.model.n_actions,
                n_agents=config.model.n_agents,
                partial_attention_mask=partial_attention_mask,
                # We add the mask in the first block, or in all blocks if c_m_f not set.
                cond_mask=(i == 0) or (not config.model.get("cond_mask_first", False)),
            )
            for i in range(config.model.n_blocks)
        ]
        self.blocks = nn.ModuleList(blocks)

        self.output_layer = DDiTFinalLayer(
            hidden_size=dim,
            out_channels=self.vocab_dim,
            cond_dim=cond_dim,
            adaLN=True,
        )

        self.sigma = 1e-5
        self.scale_by_sigma = config.model.scale_by_sigma
        self.checkpoint = config.model.get("checkpoint", False)

    @staticmethod
    def _make_mask(
        n_heads: int, fixed_shape: tuple[int, int, int], block_size=128
    ) -> BlockMask:
        n_tokens = fixed_shape[0] * fixed_shape[1] * fixed_shape[2]
        n_blocks = math.ceil(n_tokens / block_size)
        prob_size = fixed_shape[1] * fixed_shape[2]

        pivot = n_heads // 2

        def mask_mod(_, h, q_idx, kv_idx) -> torch.Tensor:
            h = torch.asarray(h)
            q_idx, kv_idx = torch.asarray(q_idx), torch.asarray(kv_idx)
            query_timestep = q_idx // prob_size
            key_timestep = kv_idx // prob_size

            # These tokens will never be provided as input, but setting this
            # to true allows for more 'full blocks'
            invalid_q = query_timestep >= fixed_shape[0]
            invalid_k = key_timestep >= fixed_shape[0]
            self_attn = query_timestep == key_timestep
            target_k_t = torch.where(
                h == pivot, fixed_shape[0] - 1, query_timestep + (h - pivot)
            )
            target_attn = key_timestep == target_k_t
            return invalid_q | invalid_k | self_attn | target_attn

        mask_cache = (
            Path.home()
            / ".cache"
            / "plan-mask"
            / f"{n_heads}-{fixed_shape}-{block_size}"
        ).resolve()
        if mask_cache.exists():
            (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices) = (
                torch.load(mask_cache)
            )
            print(f"Loaded mask from {mask_cache}")
        else:
            mask_cache.parent.mkdir(exist_ok=True, parents=True)
            print(f"No cached mask found at {mask_cache}")
            # It's not very efficient, but it only runs once, so...
            kv_num_blocks = torch.zeros(n_heads, n_blocks, dtype=torch.int32)
            kv_indices = torch.zeros(n_heads, n_blocks, n_blocks, dtype=torch.int32)
            full_kv_num_blocks = torch.zeros_like(kv_num_blocks)
            full_kv_indices = torch.zeros_like(kv_indices)

            block_ts = [
                list(
                    {
                        i // prob_size
                        for i in range(ib * block_size, ib * block_size + 127)
                    }.difference({fixed_shape[0]})
                )
                for ib in range(n_blocks)
            ]
            for head in range(n_heads):
                for i_q in range(n_blocks):
                    q_ts_kv_full = []
                    q_ts_kv_part = []
                    for q_t in block_ts[i_q]:
                        q_t_kv_full, q_t_kv_part = set(), set()
                        for i_kv in range(n_blocks):
                            kv_ts = torch.asarray(block_ts[i_kv])
                            valid = mask_mod(
                                0, head, q_t * prob_size, kv_ts * prob_size
                            )
                            if valid.all():
                                q_t_kv_full.add(i_kv)
                            if valid.any():
                                q_t_kv_part.add(i_kv)
                        q_ts_kv_full.append(q_t_kv_full)
                        q_ts_kv_part.append(q_t_kv_part)

                    full = set.intersection(*q_ts_kv_full)
                    part = set.union(*q_ts_kv_part).difference(full)

                    i_q_kv_full = torch.asarray(sorted(full))
                    i_q_kv_part = torch.asarray(sorted(part))

                    kv_num_blocks[head, i_q] = len(i_q_kv_part)
                    kv_indices[head, i_q, : len(i_q_kv_part)] = i_q_kv_part
                    full_kv_num_blocks[head, i_q] = len(i_q_kv_full)
                    full_kv_indices[head, i_q, : len(i_q_kv_full)] = i_q_kv_full

            torch.save(
                (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices),
                mask_cache,
            )
            print(f"Saved mask to {mask_cache}")

        # Now without bounds check
        def mask_mod(_, h, q_idx, kv_idx) -> torch.Tensor:
            h = torch.asarray(h)
            q_idx, kv_idx = torch.asarray(q_idx), torch.asarray(kv_idx)
            query_timestep = q_idx // prob_size
            key_timestep = kv_idx // prob_size

            self_attn = query_timestep == key_timestep
            target_k_t = torch.where(
                h == pivot, fixed_shape[0] - 1, query_timestep + (h - pivot)
            )
            target_attn = key_timestep == target_k_t
            return self_attn | target_attn

        partial_attention_mask = BlockMask.from_kv_blocks(
            kv_num_blocks.unsqueeze(0),
            kv_indices.unsqueeze(0),
            full_kv_num_blocks.unsqueeze(0),
            full_kv_indices.unsqueeze(0),
            block_size,
            mask_mod,
            (n_tokens, n_tokens),
        )
        assert partial_attention_mask.kv_indices.lt(n_blocks).all()
        assert partial_attention_mask.full_kv_indices.lt(n_blocks).all()  # ty:ignore[unresolved-attribute]
        assert partial_attention_mask.q_indices.lt(n_blocks).all()  # ty:ignore[unresolved-attribute]
        assert partial_attention_mask.full_q_indices.lt(n_blocks).all()  # ty:ignore[unresolved-attribute]

        return partial_attention_mask.to("cuda")

    @torch_compile_deco
    def forward(
        self,
        x,
        sigma,
        sigma_prime=None,
        use_jvp_attn=False,
        *,
        valid_mask: torch.Tensor,
    ):
        assert not use_jvp_attn, "Should be no reason to"
        valid_mask = valid_mask.bfloat16().requires_grad_(False)

        x = self.vocab_embed(x)
        x += self.pos_emb

        t_emb = self.sigma_map(sigma)
        if sigma_prime is not None:
            if self.sigma_map_prime is not None:
                t_prime_emb = self.sigma_map_prime(sigma_prime)
            else:
                t_prime_emb = self.sigma_map(sigma_prime)
            t_emb = t_emb + t_prime_emb

        t_cond = F.silu(t_emb)

        rotary_cos_sin = self.rot_cos, self.rot_sin

        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            for blk in self.blocks:
                if self.checkpoint:
                    x = checkpoint(
                        blk,
                        x,
                        rotary_cos_sin,
                        c=t_cond,
                        valid_mask=valid_mask,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x, rotary_cos_sin, c=t_cond, valid_mask=valid_mask)
            x = self.output_layer(x, c=t_cond)
        return x
