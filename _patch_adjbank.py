# -*- coding: utf-8 -*-
"""给模型加「时段邻接矩阵库」支持：--adjacency-bank-npz。

设计
----
* 与单张邻接（--adjacency-npz）并存互不干扰：bank 为空时行为完全不变
* bank 形状 (T, N, N)，前向时按样本的 **小时** 索引取对应那张图
* 只作用于 mlp_plus_neighbour 分支（已验证唯一有效的邻居用法）
* hours 由数据集自带的 hours_index % 24 提供，不引入任何新信息

改动点
------
model.py    ModelSpec.adj_bank_npz；__init__ 载入；_propagate/forward/predict 接受 hours
train.py    训练与验证时按批传 hours
config/cli  新字段与命令行开关
experiment  单城评估时传 hours
"""
import io
import os

REPO = os.path.dirname(os.path.abspath(__file__))


def patch(path, subs):
    p = os.path.join(REPO, path)
    t = io.open(p, encoding="utf-8").read()
    for a, b in subs:
        assert a in t, "%s: NOT FOUND -> %s" % (path, a[:80])
        t = t.replace(a, b, 1)
    io.open(p, "w", encoding="utf-8").write(t)
    print("patched", path)


# ------------------------------------------------------------------ model.py
patch("stable_gcn_mlp/model.py", [
    # 1) ModelSpec 字段
    ("""    # Path to an (N,N) weighted adjacency (.npz with key 'adj').  Empty = the default
    # uniform 4-neighbour grid.  Everything downstream (normalisation, neighbour means)
    # is identical, so a difference between two runs isolates the adjacency itself.
    adj_npz: str = \"\"""",
     """    # Path to an (N,N) weighted adjacency (.npz with key 'adj').  Empty = the default
    # uniform 4-neighbour grid.  Everything downstream (normalisation, neighbour means)
    # is identical, so a difference between two runs isolates the adjacency itself.
    adj_npz: str = ""
    # Path to a *time-varying* adjacency bank (.npz with key 'adj', shape (T, N, N)).
    # When set, the neighbour mean for each sample uses the matrix indexed by that
    # sample's hour of day.  Empty = a single fixed adjacency, i.e. the legacy behaviour.
    adj_bank_npz: str = \"\""""),

    # 2) __init__ 里载入 bank（放在 adj_norm 注册之后）
    ("""        self.register_buffer("adj_norm", normalised_adjacency(adj), persistent=True)""",
     """        self.register_buffer("adj_norm", normalised_adjacency(adj), persistent=True)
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
                                 persistent=True)"""),

    # 3) _propagate 接受 hour
    ('''    def _propagate(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, F) -> (N, mlp_in) using only *this* sample's graph."""''',
     '''    def _propagate(self, x: torch.Tensor, hour: int | None = None) -> torch.Tensor:
        """x: (N, F) -> (N, mlp_in) using only *this* sample's graph.

        ``hour`` selects a matrix from the time-varying bank when one is loaded;
        otherwise the single ``adj_raw`` is used and the result is unchanged.
        """'''),

    # 4) mlp_plus_neighbour 分支使用 bank
    ("""        if self.spec.gnn_type == "mlp_plus_neighbour":
            deg = self.adj_raw.sum(dim=1, keepdim=True).clamp(min=1.0)
            return torch.cat([x, self.adj_raw @ x / deg], dim=1)""",
     """        if self.spec.gnn_type == "mlp_plus_neighbour":
            if hour is not None and hasattr(self, "adj_bank"):
                A = self.adj_bank[hour]
                deg = self.adj_bank_deg[hour]
            else:
                A = self.adj_raw
                deg = self.adj_raw.sum(dim=1, keepdim=True).clamp(min=1.0)
            return torch.cat([x, A @ x / deg], dim=1)"""),

    # 5) forward 接受 hours
    ("""    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 2""",
     """    def forward(self, x: torch.Tensor, hours=None) -> torch.Tensor:
        squeeze = x.dim() == 2"""),

    # 6) forward 里逐样本传 hour
    ("""        # Separate graphs per sample: propagate each and restack.  (H, N, F) -> H * (N, mlp_in)
        out = torch.stack([self._propagate(x[b]) for b in range(batch)], dim=0)""",
     """        # Separate graphs per sample: propagate each and restack.  (H, N, F) -> H * (N, mlp_in)
        if hours is not None and len(hours) != batch:
            raise ValueError(f"hours has {len(hours)} entries for a batch of {batch}")
        out = torch.stack(
            [self._propagate(x[b], None if hours is None else int(hours[b]))
             for b in range(batch)], dim=0)"""),

    # 7) predict 接受 hours
    ("""    def predict(self, x, *, batch_hours: int = 64) -> "torch.Tensor":""",
     """    def predict(self, x, *, hours=None, batch_hours: int = 64) -> "torch.Tensor":"""),
    ("""        chunks = [self.forward(x[i : i + batch_hours]) for i in range(0, x.shape[0], batch_hours)]""",
     """        chunks = [self.forward(x[i : i + batch_hours],
                               None if hours is None else hours[i : i + batch_hours])
                  for i in range(0, x.shape[0], batch_hours)]"""),
])

# ------------------------------------------------------------------ train.py
patch("stable_gcn_mlp/train.py", [
    ("""    x_all = torch.from_numpy(np.ascontiguousarray(train_set.x)).to(device)
    y_all = torch.from_numpy(np.ascontiguousarray(train_set.y)).to(device)""",
     """    x_all = torch.from_numpy(np.ascontiguousarray(train_set.x)).to(device)
    y_all = torch.from_numpy(np.ascontiguousarray(train_set.y)).to(device)
    # Hour of day for each training sample; only consulted when the model carries an
    # adjacency bank, so this is inert for every other configuration.
    hours_all = torch.as_tensor(np.asarray(train_set.hours_index) % 24,
                                dtype=torch.long, device=device)"""),
    ("""        x_val = torch.from_numpy(np.ascontiguousarray(val_set.x)).to(device)
        y_val = torch.from_numpy(np.ascontiguousarray(val_set.y)).to(device)""",
     """        x_val = torch.from_numpy(np.ascontiguousarray(val_set.x)).to(device)
        y_val = torch.from_numpy(np.ascontiguousarray(val_set.y)).to(device)
        hours_val = torch.as_tensor(np.asarray(val_set.hours_index) % 24,
                                    dtype=torch.long, device=device)"""),
    ("""            pred = model(xb)""",
     """            pred = model(xb, hours=hours_all[idx])"""),
    ("""                    val_loss = float(criterion(model(x_val), y_val))""",
     """                    val_loss = float(criterion(model(x_val, hours=hours_val), y_val))"""),
    ("""def predict_standardized(model: GCNMLP, x: np.ndarray, batch_hours: int = 64) -> np.ndarray:
    out = model.predict(x, batch_hours=batch_hours)""",
     """def predict_standardized(model: GCNMLP, x: np.ndarray, hours=None,
                         batch_hours: int = 64) -> np.ndarray:
    out = model.predict(x, hours=hours, batch_hours=batch_hours)"""),
])

# ------------------------------------------------------------------ config.py
patch("stable_gcn_mlp/config.py", [
    ("""    # external weighted adjacency (.npz with key 'adj'); empty = uniform 4-neighbour
    adj_npz: str = \"\"""",
     """    # external weighted adjacency (.npz with key 'adj'); empty = uniform 4-neighbour
    adj_npz: str = ""
    # time-varying adjacency bank (.npz key 'adj', shape (T,N,N)); empty = fixed graph
    adj_bank_npz: str = \"\""""),
    ("""            adj_npz=self.adj_npz,
        )""",
     """            adj_npz=self.adj_npz,
            adj_bank_npz=self.adj_bank_npz,
        )"""),
])

# ------------------------------------------------------------------ cli.py
patch("stable_gcn_mlp/cli.py", [
    ('''    g.add_argument("--adjacency-npz", type=str, default="",''',
     '''    g.add_argument("--adjacency-bank-npz", type=str, default="",
                   help="path to a (T,N,N) adjacency bank (.npz, key 'adj'); the neighbour "
                        "mean then uses the matrix indexed by each sample's hour of day")
    g.add_argument("--adjacency-npz", type=str, default="",'''),
    ("""        adj_npz=args.adjacency_npz,""",
     """        adj_npz=args.adjacency_npz,
        adj_bank_npz=args.adjacency_bank_npz,"""),
])

# ------------------------------------------------------------------ experiment.py
patch("stable_gcn_mlp/experiment.py", [
    ("""    pred_z = predict_standardized(model, test_set.x)""",
     """    pred_z = predict_standardized(model, test_set.x,
                                  hours=np.asarray(test_set.hours_index) % 24)"""),
])

print("done")
