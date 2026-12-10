"""Small add-on modules wrapped around an unmodified TimeXer / iTransformer (features='MS').

Channel layout comes from the official Dataset_Custom: columns are [exog..., target], so the
target is the LAST channel of x_enc and exogenous channels are x_enc[..., :-1].

Cycle index is recovered from the official timeF time marks (freq='h'):
  mark[...,0] = hour/23 - 0.5,  mark[...,1] = weekday/6 - 0.5   (pandas dayofweek, Mon=0)
so idx = weekday*24 + hour (W=168) or hour (W=24) is derived from the real timestamps,
not from array position. Input cycle uses x_mark_enc (history); output cycle uses the last
pred_len rows of x_mark_dec (= actual future timestamps of the 24 forecast steps).

Round 3 adds (A168 code path unchanged):
  "G"  = A' : A168 whose OUTPUT cycle term is scaled by a per-sample gate g = 2*sigmoid(w1*c + w2*s + b),
              w1 = w2 = b = 0 at init (g = 1, identical to A168). c = Pearson correlation between the raw input
              target window and Q at the same hour-of-week indices; s = log(std of the raw input target window /
              training-set std of the target). The input-side subtraction of Q is left ungated (as specified).
  "GB" = A' + B': additionally each exogenous variable j subtracts alpha_j * Qx_j[idx], alpha_j = sigmoid(beta_j),
              beta_j = 0 at init; Qx zero init; nothing is added back for exogenous variables.
The gate statistics are computed with explicit mean-of-squares (not torch.var/std) so that the unit check
"exactly one normalization per forward" (it counts torch.var calls) still measures the normalization only.

Round 4a adds backbones for A168 only (module "none" or "A"; the TimeXer / iTransformer code paths are unchanged):
  PatchTST    (TimeXer repo): normalizes in place inside forecast() like iTransformer -> the wrapper normalizes
              out-of-place (same math) and calls the official patch embedding / encoder / head (_ptst_forecast_nonorm).
  CrossLinear (official repo, copied unmodified to CrossLinear_official/): its normalization is out-of-place and
              differentiable (mean/std of every channel, target mean/std for de-normalization) -> the wrapper passes
              the residualized input to the unmodified model; its own normalization is the one normalization.
  DLinear     (TimeXer repo): has no normalization at all (official) -> none is added; the residualized input goes
              to the unmodified model.
In all cases: target input minus Q[idx_in], model output plus Q[idx_out], zero-init Q.

Round 4c adds (A168 / baseline code paths unchanged):
  "T" = fixed weekly template control: cycle term = s * T[idx] with T[h] (h = 0..167, buffer, not trained) the centred
        mean of the standardized target per hour-of-week on the TRAINING split (set by run_exo.py via set_template) and
        one learnable scalar s (init 0). Placed exactly where A168 uses Q (subtracted from the target input, added back
        to the target output); TimeXer / iTransformer only, with the same out-of-place normalization as A168.
  A168-qabs needs no module change: it is module "A" with Q in its own optimizer param group (run_exo.py --qabs).
"""
import torch
import torch.nn as nn


def cycle_index(mark, W):
    hour = torch.round((mark[..., 0] + 0.5) * 23).long()
    dow = torch.round((mark[..., 1] + 0.5) * 6).long()
    if W == 168:
        return dow * 24 + hour
    if W == 24:
        return hour
    raise ValueError(W)


class ExoWrapper(nn.Module):
    def __init__(self, base, module, pred_len, n_exo, W=168, p=0.0, train_std=1.0):
        super().__init__()
        self.base, self.module, self.pred_len, self.n_exo, self.W, self.p = base, module, pred_len, n_exo, W, p
        if module not in ("none", "A", "B", "C", "AC", "G", "GB", "T"):
            raise ValueError(module)
        # "AC" (round 2) = A on the target + C masking on the exogenous inputs, both as defined below.
        self.use_A, self.use_B, self.use_C = module in ("A", "AC", "G", "GB"), module == "B", module in ("C", "AC")
        self.use_G, self.use_Bp = module in ("G", "GB"), module == "GB"
        self.use_T = module == "T"
        self.train_std = float(train_std)
        self.last_g = None
        # Cycle parameters are created with torch.zeros: no RNG is consumed, so the backbone init and the
        # data-loader order of a run are identical to the baseline run with the same seed.
        if self.use_A:  # learnable target cycle (RCF), zero init => identical to baseline at start
            self.Q = nn.Parameter(torch.zeros(W))
        if self.use_B:  # independent learnable cycle per exogenous variable, zero init
            self.Qx = nn.Parameter(torch.zeros(W, n_exo))
        if self.use_G:  # gate weights (w1 for c, w2 for s) and bias, zero init => g = 1
            self.gate_w = nn.Parameter(torch.zeros(2))
            self.gate_b = nn.Parameter(torch.zeros(()))
        if self.use_Bp:  # B': per-variable exogenous cycle and its weight alpha = sigmoid(beta), beta = 0 at init
            self.Qx = nn.Parameter(torch.zeros(W, n_exo))
            self.beta = nn.Parameter(torch.zeros(n_exo))
        if self.use_T:  # fixed template (buffer, filled from the training split) and its learnable scale s, init 0
            self.s = nn.Parameter(torch.zeros(()))
            self.register_buffer("T", torch.zeros(W))
        # A/B make the model input require grad. The official forecast() normalizes with an in-place
        # `x_enc /= stdev` on the tensor that var() saved for backward -> autograd error (cloning the
        # input does not help: that tensor is created inside forecast()). For A/B we therefore do the
        # identical Non-stationary normalization out-of-place here and bypass the base's own one:
        #   TimeXer:      honours use_norm -> set base.use_norm = 0 and call base normally.
        #   iTransformer: forecast() normalizes unconditionally (no use_norm check) -> skip forecast()
        #                 and call its embedding/encoder/projection directly (_itr_forecast_nonorm).
        self.kind = type(base).__module__.split(".")[-1]
        if self.kind in ("PatchTST", "CrossLinear", "DLinear") and module not in ("none", "A"):
            raise NotImplementedError(f"round 4a wires only A168 for {self.kind}")
        # CrossLinear / DLinear: the official forward is safe with an input that requires grad (no in-place ops),
        # so their own normalization (CrossLinear) or the lack of one (DLinear) is kept as it is.
        self.wrap_norm = (self.use_A or self.use_B or self.use_Bp or self.use_T) and self.kind not in ("CrossLinear", "DLinear")
        if self.wrap_norm:
            if self.kind == "TimeXer":
                assert base.use_norm, "official EPF config uses use_norm=1"
                base.use_norm = 0
            elif self.kind not in ("iTransformer", "PatchTST"):
                raise NotImplementedError(f"A/B normalization bypass not implemented for {self.kind}")

    def set_template(self, T):
        """T: hour-of-week template of length W (centred mean of the standardized training target)."""
        with torch.no_grad():
            self.T.copy_(torch.as_tensor(T, dtype=self.T.dtype, device=self.T.device))

    def _itr_forecast_nonorm(self, x, x_mark_enc):
        """official iTransformer.forecast() minus its (in-place) normalization; input already normalized."""
        b = self.base
        N = x.shape[-1]
        enc_out = b.enc_embedding(x, x_mark_enc)
        enc_out, _ = b.encoder(enc_out, attn_mask=None)
        dec_out = b.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        return dec_out[:, -self.pred_len:, :]

    def _ptst_forecast_nonorm(self, x):
        """official PatchTST.forecast() minus its (in-place) normalization / de-normalization; input already normalized."""
        b = self.base
        x = x.permute(0, 2, 1)
        enc_out, n_vars = b.patch_embedding(x)
        enc_out, _ = b.encoder(enc_out)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)
        dec_out = b.head(enc_out).permute(0, 2, 1)
        return dec_out[:, -self.pred_len:, :]

    def gate(self, raw_tgt, q_in):
        """g = 2*sigmoid(w1*c + w2*s + b) per sample; raw_tgt, q_in: [B, L]."""
        xc = raw_tgt - raw_tgt.mean(1, keepdim=True)
        qc = q_in - q_in.mean(1, keepdim=True)
        vx, vq = (xc * xc).mean(1), (qc * qc).mean(1)
        c = (xc * qc).mean(1) / torch.sqrt(vx * vq + 1e-8)  # eps keeps the gradient finite while Q == 0
        s = torch.log(torch.sqrt(vx + 1e-10) / self.train_std + 1e-6)
        return 2 * torch.sigmoid(self.gate_w[0] * c + self.gate_w[1] * s + self.gate_b)

    def alpha(self):
        return torch.sigmoid(self.beta)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        exo, tgt = x_enc[..., :-1], x_enc[..., -1:]
        if self.use_A:
            idx_in = cycle_index(x_mark_enc, self.W)
            if self.use_G:
                g = self.gate(x_enc[..., -1], self.Q[idx_in])
                self.last_g = g.detach()
            tgt = tgt - self.Q[idx_in].unsqueeze(-1)
        if self.use_T:
            tgt = tgt - (self.s * self.T[cycle_index(x_mark_enc, self.W)]).unsqueeze(-1)
        if self.use_B:
            exo = exo - self.Qx[cycle_index(x_mark_enc, self.W)]
        if self.use_Bp:
            exo = exo - self.alpha() * self.Qx[cycle_index(x_mark_enc, self.W)]
        if self.use_C and self.training and self.p > 0:
            # per sample: with prob p, zero one whole (normalized) exogenous variable over all 168 steps
            B = exo.shape[0]
            hit = torch.rand(B, device=exo.device) < self.p
            var = torch.randint(0, self.n_exo, (B,), device=exo.device)
            keep = torch.ones(B, 1, self.n_exo, device=exo.device)
            keep[hit, 0, var[hit]] = 0.0
            exo = exo * keep
        x = torch.cat([exo, tgt], dim=-1)
        if self.wrap_norm:  # same math as official: means detached, stdev not detached
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
        if self.wrap_norm and self.kind == "iTransformer":
            out = self._itr_forecast_nonorm(x, x_mark_enc)
        elif self.wrap_norm and self.kind == "PatchTST":
            out = self._ptst_forecast_nonorm(x)
        else:
            out = self.base(x, x_mark_enc, x_dec, x_mark_dec)
        if self.wrap_norm:  # de-normalize the output channels with their own (last C_out) channel stats
            c = out.shape[-1]
            out = out * stdev[:, :, -c:] + means[:, :, -c:]
        if self.use_A:
            q_out = self.Q[cycle_index(x_mark_dec[:, -self.pred_len:], self.W)]  # [B, pred_len]
            if self.use_G:
                q_out = g.unsqueeze(-1) * q_out
            out = torch.cat([out[..., :-1], out[..., -1:] + q_out.unsqueeze(-1)], dim=-1)
        if self.use_T:
            t_out = self.s * self.T[cycle_index(x_mark_dec[:, -self.pred_len:], self.W)]  # [B, pred_len]
            out = torch.cat([out[..., :-1], out[..., -1:] + t_out.unsqueeze(-1)], dim=-1)
        return out
