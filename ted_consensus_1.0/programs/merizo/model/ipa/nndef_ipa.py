import torch
import torch.nn as nn

from .nndef_ipa_primitives import *
from rotary_embedding_torch import RotaryEmbedding

class StructureModuleTransition(nn.Module):
    def __init__(self, c, num_layers, dropout_rate):
        super(StructureModuleTransition, self).__init__()

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.GRU(
                    input_size=c,
                    hidden_size=c // 2,
                    num_layers=2,
                    batch_first=True,
                    dropout=dropout_rate,
                    bidirectional=True
                )
            )

        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = LayerNorm(c)

    def forward(self, s):
        for l in self.layers:
            s = l(s)[0]

        s = self.dropout(s)
        s = self.layer_norm(s)

        return s


class InvariantPointAttention(nn.Module):
    """
    Implements Algorithm 22.
    """

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        no_qk_points: int,
        no_v_points: int,
        inf: float = 1e5,
        eps: float = 1e-8,
    ):
        """
        Args:
            c_s:
                Single representation channel dimension
            c_z:
                Pair representation channel dimension
            c_hidden:
                Hidden channel dimension
            no_heads:
                Number of attention heads
            no_qk_points:
                Number of query/key points to generate
            no_v_points:
                Number of value points to generate
        """
        super(InvariantPointAttention, self).__init__()

        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps

        # These linear layers differ from their specifications in the
        # supplement. There, they lack bias and use Glorot initialization.
        # Here as in the official source, they have bias and use the default
        # Lecun initialization.
        hc = self.c_hidden * self.no_heads
        self.linear_q = Linear(self.c_s, hc)
        self.linear_kv = Linear(self.c_s, 2 * hc)

        hpq = self.no_heads * self.no_qk_points * 3
        self.linear_q_points = Linear(self.c_s, hpq)

        hpkv = self.no_heads * (self.no_qk_points + self.no_v_points) * 3
        self.linear_kv_points = Linear(self.c_s, hpkv)

        self.head_weights = nn.Parameter(torch.zeros((no_heads)))
        ipa_point_weights_init_(self.head_weights)

        self.linear_b = Linear(self.c_z, self.no_heads)
        
        self.pair_out = Linear(self.no_heads * self.c_z,
                            self.c_s, init="final")
            
        self.hidden_out = Linear(
            self.no_heads * self.c_hidden, self.c_s, init="final")
        self.points_out = Linear(
            self.no_heads * self.no_v_points * 3, self.c_s, init="final")
        self.points_norm_out = Linear(
            self.no_heads * self.no_v_points, self.c_s, init="final")

        self.softmax = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()
        
        self.rotary_emb = RotaryEmbedding(dim=self.c_hidden // 2)

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Rigid,
        mask: torch.Tensor = None,
        precomputed_b: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            s:
                [*, N_res, C_s] single representation
            z:
                [*, N_res, N_res, C_z] pair representation
            r:
                [*, N_res] transformation object
            mask:
                [*, N_res] mask
        Returns:
            [*, N_res, C_s] single representation update
        """
        
        #######################################
        # Generate scalar and point activations
        #######################################
        # [*, N_res, H * C_hidden]
        q = self.linear_q(s)
        kv = self.linear_kv(s)

        # [*, N_res, H, C_hidden]
        q = q.view(q.shape[:-1] + (self.no_heads, -1))

        # [*, N_res, H, 2 * C_hidden]
        kv = kv.view(kv.shape[:-1] + (self.no_heads, -1))

        # [*, N_res, H, C_hidden]
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        # [*, N_res, H * P_q * 3]
        q_pts = self.linear_q_points(s)

        # This is kind of clunky, but it's how the original does it
        # [*, N_res, H * P_q, 3]
        q_pts = torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1)
        q_pts = torch.stack(q_pts, dim=-1)
        q_pts = r[..., None].apply(q_pts)

        # [*, N_res, H, P_q, 3]
        q_pts = q_pts.view(
            q_pts.shape[:-2] + (self.no_heads, self.no_qk_points, 3)
        )

        # [*, N_res, H * (P_q + P_v) * 3]
        kv_pts = self.linear_kv_points(s)

        # [*, N_res, H * (P_q + P_v), 3]
        kv_pts = torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1)
        kv_pts = torch.stack(kv_pts, dim=-1)
        kv_pts = r[..., None].apply(kv_pts)

        # [*, N_res, H, (P_q + P_v), 3]
        kv_pts = kv_pts.view(kv_pts.shape[:-2] + (self.no_heads, -1, 3))

        # [*, N_res, H, P_q/P_v, 3]
        k_pts, v_pts = torch.split(
            kv_pts, [self.no_qk_points, self.no_v_points], dim=-2
        )


        ##########################
        # Compute attention scores
        ##########################
        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)

        # [*, H, N_res, C_hidden]
        q_h = q.transpose(-2, -3)
        k_h = k.transpose(-2, -3)
        v_h = v.transpose(-2, -3)

        # [*, H, N_res, N_res]
        a = torch.matmul(q_h, k_h.transpose(-1, -2))
        a.mul_(math.sqrt(1.0 / (3 * self.c_hidden)))

        if precomputed_b is not None:
            a = a + precomputed_b
        else:
            b = self.linear_b(z)
            a = a + (math.sqrt(1.0 / 3) * permute_final_dims(b, (2, 0, 1)))
            if mask is not None:
                square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
                square_mask = self.inf * (square_mask - 1)
                a = a + square_mask.unsqueeze(-3)

        # Exact algebraic identity: sum_p ||q_p - k_p||^2 = ||Q||^2 + ||K||^2 - 2 Q @ K^T
        # Avoids allocating giant [*, N, N, H, P_q, 3] 6D tensor!
        batch_dims = q_pts.shape[:-4]
        n_res = q_pts.shape[-4]
        # Center coordinates per-batch to eliminate FP32 catastrophic cancellation in ||q||^2 + ||k||^2 - 2 q.k
        center = k_pts.mean(dim=(-4, -2), keepdim=True)
        q_c = q_pts - center
        k_c = k_pts - center
        q_flat = q_c.transpose(-3, -4).reshape(*batch_dims, self.no_heads, n_res, self.no_qk_points * 3)
        k_flat = k_c.transpose(-3, -4).reshape(*batch_dims, self.no_heads, n_res, self.no_qk_points * 3)
        q_sq = (q_flat * q_flat).sum(dim=-1, keepdim=True)
        k_sq = (k_flat * k_flat).sum(dim=-1).unsqueeze(-2)
        dist_sq = q_sq + k_sq - 2.0 * torch.matmul(q_flat, k_flat.transpose(-1, -2))

        head_weights = self.softplus(self.head_weights).view(*((1,) * len(batch_dims)), self.no_heads, 1, 1)
        head_weights = head_weights * (-0.5 * math.sqrt(1.0 / (3 * (self.no_qk_points * 9.0 / 2))))
        a = a + dist_sq * head_weights

        a = self.softmax(a)
        attn_map = a

        ################
        # Compute output
        ################
        o = torch.matmul(a, v_h.to(dtype=a.dtype)).transpose(-2, -3)
        o = flatten_final_dims(o, 2)

        # Exact matmul for point values: avoids [*, H, 3, N, N, P_v] 6D tensor!
        v_flat = v_pts.transpose(-3, -4).reshape(*batch_dims, self.no_heads, n_res, self.no_v_points * 3)
        o_pt = torch.matmul(a.float(), v_flat.float()).reshape(
            *batch_dims, self.no_heads, n_res, self.no_v_points, 3
        ).transpose(-3, -4)
        o_pt = r[..., None, None].invert_apply(o_pt)

        o_pt_norm = flatten_final_dims(
            torch.sqrt(torch.sum(o_pt * o_pt, dim=-1) + self.eps), 2
        )
        o_pt = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        s_out = self.hidden_out(o)

        o_pair = torch.matmul(a.transpose(-2, -3), z.to(dtype=a.dtype))
        o_pair = flatten_final_dims(o_pair, 2)
        s_out = s_out + self.pair_out(o_pair)

        s_out = s_out + self.points_out(
            torch.cat((o_pt[..., 0], o_pt[..., 1], o_pt[..., 2]), dim=-1).to(dtype=s_out.dtype)
        )
        s_out = s_out + self.points_norm_out(o_pt_norm.to(dtype=s_out.dtype))
        return s_out, attn_map
