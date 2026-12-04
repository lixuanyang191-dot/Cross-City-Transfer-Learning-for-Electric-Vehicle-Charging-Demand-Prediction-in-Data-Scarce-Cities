"""The model: graph propagation (LightGCN and variants) followed by an MLP head.

This file keeps the *architecture* of the original ``GCNMLPModel`` intact:

    x (H, N, 7) ──► GNN propagation over the grid graph ──► MLP (per cell) ──► y (H, N)

The graph is the explicit 4-neighbour grid adjacency, so passability/terrain
structure is encoded structurally rather than learned by a fixed convolutional
kernel.  Nothing about the design is changed here; what is changed is
*determinism* (init order, sparse constants, no hidden global-RNG dependency)
and *clarity* (every design choice is named and documented).

Design choices carried over verbatim
------------------------------------
* adjacency: 4-neighbour grid, self-loops added, symmetric normalisation
  ``D^-1/2 (A + I) D^-1/2``
* LightGCN: frozen uniform layer mixing ``1/3 (E0 + E1 + E2)``
* gcn_res / gcn / gat: two stacked layers of the corresponding operator
* MLP: ``Linear -> ReLU -> Dropout`` per hidden dim, single scalar output per cell
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GNN_TYPES = (
    "lightgcn", "gcn", "gcn_res", "gat", "mlp",
    # Validated on LOA (8 seeds, paired vs mlp, full record, 25ep):
    #   lightgcn L=3   R2 0.95086   Delta -0.01080   0/8   <- the ORIGINAL recipe, harmful
    #   mlp (no graph) R2 0.96166   Delta  +0.00000   0/8   <- baseline
    #   sp_lightgcn    R2 0.96189   Delta  +0.00023   8/8   (best MAE 1.173)
    #   prop_plus_neighbour R2 0.96214 Delta +0.00048  8/8  <- best overall
    # The two mechanisms that work:
    #   (a) propagate the STATIC channels only, keep prev_volume (the high-frequency
    #       dynamic channel) wired straight into the head -- it caused 78% of the harm
    #       when it was averaged over neighbours;
    #   (b) let the graph enter as INFORMATION (neighbour means as extra input
    #       channels) instead of only as smoothing.
    "sp_lightgcn",          # (a)
    "sp_lightgcn_learn",    # (a) with learnable per-layer mixing weights
    "mlp_plus_neighbour",   # (b)
    "prop_plus_neighbour",  # (a)+(b) -- best measured
    "sp_lightgcn_concat",   # (a) keeping every propagation order (was worse)
    "gcn_res_concat",       # gcn_res + raw skip (was worse)
    "sp_lightgcn_temporal",  # (a) plus a temporal skip: the head also sees the
                             # demand CHANGE, so the strongest signal reaches it at
                             # full resolution instead of only graph-averaged
    # ---------------------------------------------------------------------------------
    # Three-network comparison: how much of the spatial operator should be *learned*?
    #   fixed kernel  -> "lightgcn"          0 params in the operator
    #   light modulation -> "chanmix_lightgcn" L*F = 21 params in the operator
    #   fully learned -> "cnn"               every kernel weight learned
    # All three keep the SAME 9345-parameter MLP head, so the comparison isolates the
    # spatial operator instead of confounding it with head capacity.
    # ---------------------------------------------------------------------------------
    # Per-(layer, channel) mixing weights: w = softmax_over_layers(logits), shape (L, F).
    # Initialised at all-zeros => softmax = uniform 1/L => bit-identical to the frozen
    # "lightgcn" recipe at init, so any measured difference is attributable to learning
    # the mixing, not to a different starting point.  Lets the model discover on its own
    # that prev_volume should bypass the graph (what "sp_lightgcn" hard-codes).
    "chanmix_lightgcn",
    # Learnable 3x3 conv stack on the 15x15 grid, projected back to F channels and fed to
    # the same MLP head.  Two 3x3 layers => 5x5 receptive field, matching the LightGCN
    # support; every kernel entry is trainable, so this is the strict superset of the
    # fixed kernel (the hypothesis we are testing).
    "cnn",
    # Same conv stack plus an input skip (``y = x + cnn(x)``).  A plain CNN cannot pass a
    # channel through unsmoothed, which is exactly what the ablation says prev_volume
    # needs, so without the skip the baseline is handicapped.  Included so the comparison
    # against a *reasonable* convolutional design is fair.
    "cnn_res",
    # Independent per-(layer, channel) sigmoid gates:  e_c = sum_k sigmoid(theta[k,c]) * E_k,c
    #
    # Why this exists: "chanmix_lightgcn" mixes with softmax over layers, so its weights must
    # sum to one -- it can make a channel *less* smoothed but can never switch smoothing off,
    # which is what prev_volume needs.  Measured after tuning: chanmix moved prev_volume's E0
    # share only 0.333 -> 0.563 (max|logit| = 0.51), whereas the hard-coded "sp_lightgcn"
    # needs 1.00 (logit gap ~3).  Independent gates can reach the boundary.
    #
    # Initialised at theta = logit(1/L) so sigmoid(theta) = 1/L, i.e. bit-identical to the
    # frozen uniform recipe at init.
    "gate_lightgcn",
    # Hard-coded operator, NO learnable parameters at all:
    #   * channel split identical to "sp_lightgcn" (static channels go through the graph,
    #     prev_volume bypasses it),
    #   * but the layer mixing follows the 1/d decay of the mechanism model instead of
    #     uniform 1/3 (uniform corresponds to t = w1/(w1+w2) = 0.5, whose radial decay is
    #     2.5-3.5x steeper than 1/d).  Weights live in a buffer, so n_parameters is
    #     identical to the fixed LightGCN.
    "phys_lightgcn",
)


# ======================================================================================
# Graph constants
# ======================================================================================
def build_grid_adjacency(grid_size: int) -> torch.Tensor:
    """Dense 4-neighbour adjacency of a ``grid_size x grid_size`` lattice (no self-loops).

    Node index is ``row * grid_size + col``, matching the original implementation.
    """
    n = grid_size * grid_size
    adj = torch.zeros((n, n), dtype=torch.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            i = r * grid_size + c
            if r > 0:
                adj[i, (r - 1) * grid_size + c] = 1.0
            if r < grid_size - 1:
                adj[i, (r + 1) * grid_size + c] = 1.0
            if c > 0:
                adj[i, r * grid_size + (c - 1)] = 1.0
            if c < grid_size - 1:
                adj[i, r * grid_size + (c + 1)] = 1.0
    return adj


def normalised_adjacency(adj: torch.Tensor, add_self_loops: bool = True) -> torch.Tensor:
    """``D^-1/2 (A + I) D^-1/2``.

    Isolated nodes can only occur when ``add_self_loops=False``; their inverse degree
    is set to 0 exactly as in the original code.
    """
    a = adj + torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device) if add_self_loops else adj
    deg = a.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return a * deg_inv_sqrt.unsqueeze(1) * deg_inv_sqrt.unsqueeze(0)


# ======================================================================================
# Propagation operators (all accept (N, F) features + (N, N) raw adjacency)
# ======================================================================================
class LightGCNProp(nn.Module):
    """LightGCN: symmetric-normalised neighbourhood averaging, no learnable weights.

    Kept as a module (rather than a function) so the operator is addressable and
    swappable, but it deliberately owns no parameters -- that is the definition of
    LightGCN and the reason the spatial prior transfers well.
    """

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return norm_adj @ x


class GCNResProp(nn.Module):
    """GCN with residual: ``H' = H + Dropout(ReLU(Â H W))``."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.res_proj: nn.Module = (
            nn.Identity() if in_features == out_features else nn.Linear(in_features, out_features)
        )

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.relu(self.linear(norm_adj @ x))) + self.res_proj(x)


class GCNProp(nn.Module):
    """Plain GCN layer: ``H' = Dropout(ReLU(Â H W))``."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.relu(self.linear(norm_adj @ x)))


class GATProp(nn.Module):
    """Simplified GAT: additive attention over neighbours (self-loops always included)."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.attn = nn.Linear(out_features * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        wh = self.linear(x)
        n = wh.size(0)
        pair = torch.cat([wh.unsqueeze(1).expand(-1, n, -1), wh.unsqueeze(0).expand(n, -1, -1)], dim=-1)
        e = self.leaky_relu(self.attn(pair).squeeze(-1))
        mask = adj + torch.eye(n, dtype=adj.dtype, device=adj.device)
        e = e.masked_fill(mask == 0, float("-inf"))
        alpha = self.dropout(F.softmax(e, dim=1))
        return alpha @ wh


# ======================================================================================
# Model
# ======================================================================================
@dataclass
class ModelSpec:
    """Hyper-parameters that define the architecture (part of the config digest)."""

    grid_size: int = 15
    in_features: int = 7
    gnn_type: str = "lightgcn"
    gcn_hidden_dim: int = 32
    mlp_hidden_dims: Sequence[int] = (128, 64)
    dropout: float = 0.2
    lightgcn_layers: int = 3
    # channels [0, n_static_channels) go through the graph; the rest bypass it.
    # Contract: [poi, road, pop, charger, travel, wait, prev_volume] -> 6 keeps the
    # high-frequency prev_volume out of the averaging.
    n_static_channels: int = 6
    # Make the per-layer mixing weights of the LightGCN propagation trainable
    # (softmax-parameterised, so they sum to 1).  Initialised at the uniform 1/K
    # solution, so the model can always reproduce the published fixed-weight recipe
    # exactly -- a measured gain is then attributable to the mixing itself rather
    # than to the extra capacity.
    learn_layer_weights: bool = False
    # channel width of the learnable conv stack (gnn_type == "cnn")
    cnn_channels: int = 8
    # Path to an (N,N) weighted adjacency (.npz with key 'adj').  Empty = the default
    # uniform 4-neighbour grid.  Everything downstream (normalisation, neighbour means)
    # is identical, so a difference between two runs isolates the adjacency itself.
    adj_npz: str = ""
    # Path to a *time-varying* adjacency bank (.npz with key 'adj', shape (T, N, N)).
    # When set, the neighbour mean for each sample uses the matrix indexed by that
    # sample's hour of day.  Empty = a single fixed adjacency, i.e. the legacy behaviour.
    adj_bank_npz: str = ""
    # phys_lightgcn: t = w1/(w1+w2) controls the radial decay shape (1/d best fit ~0.1),
    # phys_keep = w0 is the raw-term share for the smoothed channels (1/3 keeps the same
    # overall smoothing strength as the uniform recipe).
    phys_t: float = 0.1
    phys_keep: float = 1.0 / 3.0


class GCNMLP(nn.Module):
    """Grid-graph propagation + MLP head.  Output shape is never ambiguous:

        forward((H, N, F)) -> (H, N)
        forward((N, F))    -> (N,)
    """

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.gnn_type not in GNN_TYPES:
            raise ValueError(f"unknown gnn_type={spec.gnn_type!r}; expected one of {GNN_TYPES}")
        self.spec = spec
        self.learn_layer_weights = False
        self.grid_size = spec.grid_size
        self.n_cells = spec.grid_size * spec.grid_size

        if spec.adj_npz:
            import numpy as _np
            adj = torch.as_tensor(_np.load(spec.adj_npz)["adj"], dtype=torch.float32)
            if adj.shape != (spec.grid_size ** 2, spec.grid_size ** 2):
                raise ValueError(
                    f"adjacency shape {tuple(adj.shape)} != "
                    f"({spec.grid_size**2}, {spec.grid_size**2})")
        else:
            adj = build_grid_adjacency(spec.grid_size)
        self.register_buffer("adj_raw", adj, persistent=True)
        self.register_buffer("adj_norm", normalised_adjacency(adj), persistent=True)
        if spec.adj_bank_npz:
            import numpy as _np
            _bank = _np.load(spec.adj_bank_npz)["adj"]
            if _bank.ndim != 3 or _bank.shape[1] != adj.shape[0] or _bank.shape[2] != adj.shape[1]:
                raise ValueError(
                    f"adjacency bank must be (T, {adj.shape[0]}, {adj.shape[1]}), "
                    f"got {tuple(_bank.shape)}")
            self.register_buffer("adj_bank",
                                 torch.as_tensor(_bank, dtype=torch.float32), persistent=True)
            self.register_buffer("adj_bank_deg",
                                 self.adj_bank.sum(dim=2, keepdim=True).clamp(min=1.0),
                                 persistent=True)

        if spec.gnn_type == "lightgcn":
            self.prop = LightGCNProp()
            mlp_in = spec.in_features
            # Frozen uniform mixing of E0, E1, ..., E_{L-1}: this is the published
            # LightGCN recipe.  Registered as a buffer so it is *visibly* not a
            # trainable parameter (the original code had it as an unused Parameter).
            w0 = torch.full((spec.lightgcn_layers,), 1.0 / spec.lightgcn_layers)
            if spec.learn_layer_weights:
                # softmax(w) keeps the mixing a convex combination, i.e. the propagated
                # representation stays a weighted average of E0..E_{L-1}.
                self.layer_weights = nn.Parameter(w0)
                self.learn_layer_weights = True
            else:
                self.register_buffer("layer_weights", w0)
        elif spec.gnn_type == "chanmix_lightgcn":
            self.prop = LightGCNProp()
            # (L, F) mixing logits; softmax is taken over L independently per channel.
            self.chan_logits = nn.Parameter(
                torch.zeros(spec.lightgcn_layers, spec.in_features)
            )
            mlp_in = spec.in_features
        elif spec.gnn_type == "gate_lightgcn":
            self.prop = LightGCNProp()
            # theta = logit(1/L)  =>  sigmoid(theta) = 1/L  => uniform mixing at init.
            # Independent sigmoids (no sum-to-one constraint) so a channel can be switched
            # off completely, which softmax cannot express.
            p0 = torch.full(
                (spec.lightgcn_layers, spec.in_features), 1.0 / spec.lightgcn_layers
            )
            self.gate_logits = nn.Parameter(torch.log(p0 / (1.0 - p0)))
            mlp_in = spec.in_features
        elif spec.gnn_type in ("cnn", "cnn_res"):
            self.prop = None
            self.cnn = nn.Sequential(
                nn.Conv2d(spec.in_features, spec.cnn_channels, 3, padding=1),
                nn.ReLU(),
                nn.Dropout(spec.dropout),
                nn.Conv2d(spec.cnn_channels, spec.cnn_channels, 3, padding=1),
                nn.ReLU(),
                nn.Dropout(spec.dropout),
                nn.Conv2d(spec.cnn_channels, spec.in_features, 1),
            )
            mlp_in = spec.in_features
        elif spec.gnn_type == "phys_lightgcn":
            self.prop = LightGCNProp()
            L = spec.lightgcn_layers
            F = spec.in_features
            n_static = spec.n_static_channels
            w = torch.zeros(L, F)
            keep = float(spec.phys_keep)
            t = float(spec.phys_t)
            rest = 1.0 - keep
            # 平滑通道：w0 = keep，剩下 rest 按 t : (1-t) 分给 E1 / E2
            w[0, :n_static] = keep
            if L >= 2:
                w[1, :n_static] = rest * t
            if L >= 3:
                w[2, :n_static] = rest * (1.0 - t)
            # 直通通道：完全不平滑
            w[0, n_static:] = 1.0
            # 不可学：注册为 buffer
            self.register_buffer("phys_weights", w, persistent=True)
            mlp_in = spec.in_features
        elif spec.gnn_type == "gcn_res":
            self.prop = nn.ModuleList(
                [
                    GCNResProp(spec.in_features, spec.gcn_hidden_dim, spec.dropout),
                    GCNResProp(spec.gcn_hidden_dim, spec.gcn_hidden_dim, spec.dropout),
                ]
            )
            mlp_in = spec.gcn_hidden_dim
        elif spec.gnn_type == "gcn":
            self.prop = nn.ModuleList(
                [
                    GCNProp(spec.in_features, spec.gcn_hidden_dim, spec.dropout),
                    GCNProp(spec.gcn_hidden_dim, spec.gcn_hidden_dim, spec.dropout),
                ]
            )
            mlp_in = spec.gcn_hidden_dim
        elif spec.gnn_type == "gat":
            self.prop = nn.ModuleList(
                [
                    GATProp(spec.in_features, spec.gcn_hidden_dim, spec.dropout),
                    GATProp(spec.gcn_hidden_dim, spec.gcn_hidden_dim, spec.dropout),
                ]
            )
            mlp_in = spec.gcn_hidden_dim
        elif spec.gnn_type in ("sp_lightgcn", "sp_lightgcn_learn", "sp_lightgcn_concat"):
            self.prop = LightGCNProp()
            n_static = spec.n_static_channels
            n_dyn = spec.in_features - n_static
            w0 = torch.full((spec.lightgcn_layers,), 1.0 / spec.lightgcn_layers)
            if spec.gnn_type == "sp_lightgcn_learn":
                # Learnable mixing can reduce to the identity (w -> [1,0,0]) if the graph
                # does not help, so a measured gain is attributable to propagation.
                self.layer_weights = nn.Parameter(w0)
                self.learn_layer_weights = True
            else:
                self.register_buffer("layer_weights", w0)
                self.learn_layer_weights = False
            if spec.gnn_type == "sp_lightgcn_concat":
                mlp_in = n_static * spec.lightgcn_layers + n_static + n_dyn
            else:
                mlp_in = n_static + n_dyn
        elif spec.gnn_type == "sp_lightgcn_temporal":
            self.prop = LightGCNProp()
            self.register_buffer(
                "layer_weights", torch.full((spec.lightgcn_layers,), 1.0 / spec.lightgcn_layers)
            )
            # (propagated static) + (dynamic channels) + (each dynamic channel vs its
            # temporal mean: "level" and "change" are both handed to the head)
            mlp_in = spec.in_features + (spec.in_features - spec.n_static_channels)
        elif spec.gnn_type == "mlp_plus_neighbour":
            # No propagation inside the network: the graph enters as one extra input
            # channel per feature (the neighbours' mean).  A plain MLP may ignore it.
            self.prop = None
            mlp_in = spec.in_features + spec.in_features
        elif spec.gnn_type == "prop_plus_neighbour":
            self.prop = LightGCNProp()
            n_static = spec.n_static_channels
            n_dyn = spec.in_features - n_static
            self.register_buffer(
                "layer_weights", torch.full((spec.lightgcn_layers,), 1.0 / spec.lightgcn_layers)
            )
            mlp_in = (n_static + n_dyn) + spec.in_features
        elif spec.gnn_type == "gcn_res_concat":
            self.prop = nn.ModuleList(
                [
                    GCNResProp(spec.in_features, spec.gcn_hidden_dim, spec.dropout),
                    GCNResProp(spec.gcn_hidden_dim, spec.gcn_hidden_dim, spec.dropout),
                ]
            )
            mlp_in = spec.gcn_hidden_dim + spec.in_features
        else:  # mlp: no spatial propagation, kept as the ablation baseline
            self.prop = None
            mlp_in = spec.in_features

        self.mlp = self._build_mlp(mlp_in, spec.mlp_hidden_dims, spec.dropout)
        self.reset_parameters()

    @staticmethod
    def _build_mlp(in_dim: int, hidden_dims: Sequence[int], dropout: float) -> nn.Sequential:
        layers: List[nn.Module] = []
        dims = [in_dim, *hidden_dims]
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-1], 1))
        return nn.Sequential(*layers)

    def reset_parameters(self) -> None:
        """Single, explicit initialisation scheme (Xavier-uniform + zero bias).

        Applied identically to every run; ``nn.Linear`` cannot re-initialise later
        because nothing else calls ``reset_parameters``.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ----------------------------------------------------------------------------------
    def _propagate(self, x: torch.Tensor, hour: int | None = None) -> torch.Tensor:
        """x: (N, F) -> (N, mlp_in) using only *this* sample's graph.

        ``hour`` selects a matrix from the time-varying bank when one is loaded;
        otherwise the single ``adj_raw`` is used and the result is unchanged.
        """
        if self.spec.gnn_type == "mlp":
            return x
        if self.spec.gnn_type == "chanmix_lightgcn":
            # Same propagation as "lightgcn"; only the mixing is per-channel and learned.
            embeddings = [x]
            h = x
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                embeddings.append(h)
            stacked = torch.stack(embeddings, dim=0)          # (L, N, F)
            w = torch.softmax(self.chan_logits, dim=0)        # (L, F)
            return (w.unsqueeze(1) * stacked).sum(dim=0)      # (N, F)
        if self.spec.gnn_type == "phys_lightgcn":
            embeddings = [x]
            h = x
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                embeddings.append(h)
            stacked = torch.stack(embeddings, dim=0)          # (L, N, F)
            return (self.phys_weights.unsqueeze(1) * stacked).sum(dim=0)   # (N, F)
        if self.spec.gnn_type == "gate_lightgcn":
            embeddings = [x]
            h = x
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                embeddings.append(h)
            stacked = torch.stack(embeddings, dim=0)          # (L, N, F)
            g = torch.sigmoid(self.gate_logits)               # (L, F), independent
            return (g.unsqueeze(1) * stacked).sum(dim=0)      # (N, F)
        n_static = self.spec.n_static_channels
        if self.spec.gnn_type in ("sp_lightgcn", "sp_lightgcn_learn", "sp_lightgcn_concat",
                                  "prop_plus_neighbour"):
            x_static, x_dynamic = x[:, :n_static], x[:, n_static:]
            embeddings, h = [x_static], x_static
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                embeddings.append(h)
            stacked = torch.stack(embeddings, dim=0)                 # (L, N, n_static)
            if self.learn_layer_weights:
                w = torch.softmax(self.layer_weights, dim=0)
            else:
                w = self.layer_weights
            if self.spec.gnn_type == "sp_lightgcn_concat":
                return torch.cat([stacked.reshape(x.size(0), -1), x_static, x_dynamic], dim=1)
            mixed = (w.view(-1, 1, 1) * stacked).sum(dim=0)
            if self.spec.gnn_type == "prop_plus_neighbour":
                deg = self.adj_raw.sum(dim=1, keepdim=True).clamp(min=1.0)
                return torch.cat([mixed, x_dynamic, self.adj_raw @ x / deg], dim=1)
            return torch.cat([mixed, x_dynamic], dim=1)
        if self.spec.gnn_type == "sp_lightgcn_temporal":
            n_static = self.spec.n_static_channels
            x_static, x_dynamic = x[:, :n_static], x[:, n_static:]
            stacked, h = [x_static], x_static
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                stacked.append(h)
            stacked = torch.stack(stacked, dim=0)
            mixed = (self.layer_weights.view(-1, 1, 1) * stacked).sum(dim=0)
            # sp_lightgcn_temporal: every channel from n_static_channels onward bypasses
            # the graph, so prev_volume AND its change reach the head at full resolution.
            dev = x_dynamic - x_dynamic.mean(dim=0, keepdim=True)
            return torch.cat([mixed, x_dynamic, dev], dim=1)
        if self.spec.gnn_type == "mlp_plus_neighbour":
            if hour is not None and hasattr(self, "adj_bank"):
                A = self.adj_bank[hour]
                deg = self.adj_bank_deg[hour]
            else:
                A = self.adj_raw
                deg = self.adj_raw.sum(dim=1, keepdim=True).clamp(min=1.0)
            return torch.cat([x, A @ x / deg], dim=1)
        if self.spec.gnn_type == "lightgcn":
            embeddings = [x]
            h = x
            for _ in range(self.spec.lightgcn_layers - 1):
                h = self.prop(h, self.adj_norm)
                embeddings.append(h)
            stacked = torch.stack(embeddings, dim=0)
            w = (torch.softmax(self.layer_weights, dim=0)
                 if self.learn_layer_weights else self.layer_weights)
            return (w.view(-1, 1, 1) * stacked).sum(dim=0)
        adj = self.adj_raw if self.spec.gnn_type == "gat" else self.adj_norm
        h = self.prop[0](x, adj)
        h = self.prop[1](h, adj)
        if self.spec.gnn_type == "gcn_res_concat":
            return torch.cat([h, x], dim=1)
        return h

    def forward(self, x: torch.Tensor, hours=None) -> torch.Tensor:
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise ValueError(f"expected (H,N,F) or (N,F), got {tuple(x.shape)}")
        batch, n_cells, _ = x.shape
        if n_cells != self.n_cells:
            raise ValueError(f"expected {self.n_cells} cells, got {n_cells}")

        if self.spec.gnn_type in ("cnn", "cnn_res"):
            out = self._forward_cnn(x, residual=(self.spec.gnn_type == "cnn_res"))
            return out.squeeze(0) if squeeze else out

        # Separate graphs per sample: propagate each and restack.  (H, N, F) -> H * (N, mlp_in)
        if hours is not None and len(hours) != batch:
            raise ValueError(f"hours has {len(hours)} entries for a batch of {batch}")
        out = torch.stack(
            [self._propagate(x[b], None if hours is None else int(hours[b]))
             for b in range(batch)], dim=0)
        out = self.mlp(out).squeeze(-1)  # (H, N)
        return out.squeeze(0) if squeeze else out

    def _forward_cnn(self, x: torch.Tensor, residual: bool = False) -> torch.Tensor:
        """(H, N, F) -> (H, N): pure convolutional spatial operator + the shared MLP head.

        Node index is ``row * grid_size + col``, so the flat axis reshapes to (g, g)
        without reordering.  The last 1x1 conv projects back to F channels, which keeps
        the head identical to the graph models and makes this a *spatial-operator-only*
        ablation.
        """
        g = self.grid_size
        f = x.size(-1)
        h = x.reshape(-1, g, g, f).permute(0, 3, 1, 2)          # (H, F, g, g)
        h = self.cnn(h)                                          # (H, F, g, g)
        h = h.reshape(x.size(0), f, g * g).permute(0, 2, 1)      # (H, N, F)
        if residual:
            h = h + x                                            # skip the operator entirely
        return self.mlp(h).squeeze(-1)                           # (H, N)

    # ----------------------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, x, *, hours=None, batch_hours: int = 64) -> "torch.Tensor":
        """Chunked inference: never materialises all hours at once (the original code did)."""
        was_training = self.training
        self.eval()
        x = torch.as_tensor(x, dtype=torch.float32, device=self.adj_raw.device)
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        chunks = [self.forward(x[i : i + batch_hours],
                               None if hours is None else hours[i : i + batch_hours])
                  for i in range(0, x.shape[0], batch_hours)]
        out = torch.cat(chunks, dim=0)
        if was_training:
            self.train()
        return out.squeeze(0) if squeeze else out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
