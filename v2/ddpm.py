import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer

TABDDPM = Path(__file__).resolve().parent / "tab-ddpm"


class TabDDPMGen:
    def __init__(
        self,
        target,
        steps=30000,
        lr=0.002,
        batch_size=4096,
        d_layers=(256, 1024, 1024, 1024, 1024, 256),
        num_timesteps=100,
        time_budget=None,
        device=None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.target, self.steps, self.lr, self.bs = target, steps, lr, batch_size
        self.d_layers, self.T, self.time_budget = (
            list(d_layers),
            num_timesteps,
            time_budget,
        )

    def fit(self, tr, types):
        sys.path.insert(0, str(TABDDPM))
        from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion

        torch.manual_seed(0)
        np.random.seed(0)
        self.cols = list(tr.columns)
        self.num = [c for c, t in types.items() if t == "num"]
        self.cat = [c for c, t in types.items() if t == "cat" and c != self.target]
        self.int_cols = [c for c in self.num if np.allclose(tr[c], np.round(tr[c]))]
        self.rng_num = {c: (tr[c].min(), tr[c].max()) for c in self.num}
        self.qt = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(tr)),
            subsample=10**9,
            random_state=0,
        )
        xn = (
            self.qt.fit_transform(tr[self.num].to_numpy(float))
            if self.num
            else np.zeros((len(tr), 0))
        )
        self.levels = {
            c: np.array(sorted(tr[c].astype(str).unique())) for c in self.cat
        }
        xc = (
            np.column_stack(
                [np.searchsorted(self.levels[c], tr[c].astype(str)) for c in self.cat]
            )
            if self.cat
            else np.zeros((len(tr), 0))
        )
        self.ylev = np.array(sorted(tr[self.target].astype(str).unique()))
        y = np.searchsorted(self.ylev, tr[self.target].astype(str))
        self.ydist = torch.tensor(
            np.bincount(y, minlength=len(self.ylev)) / len(y), dtype=torch.float
        )
        K = (
            np.array([len(self.levels[c]) for c in self.cat])
            if self.cat
            else np.array([0])
        )
        d_in = len(self.num) + int(K.sum())
        model = MLPDiffusion(
            d_in=d_in,
            num_classes=len(self.ylev),
            is_y_cond=True,
            rtdl_params={"d_layers": self.d_layers, "dropout": 0.0},
        )
        self.diff = GaussianMultinomialDiffusion(
            num_classes=K,
            num_numerical_features=len(self.num),
            denoise_fn=model,
            num_timesteps=self.T,
            gaussian_loss_type="mse",
            scheduler="cosine",
            device=self.device,
        )
        self.diff.to(self.device)
        self.diff.train()
        ema = deepcopy(model)
        for p in ema.parameters():
            p.detach_()
        X = torch.tensor(
            np.concatenate([xn, xc], 1), dtype=torch.float, device=self.device
        )
        Y = torch.tensor(y, dtype=torch.long, device=self.device)
        opt = torch.optim.AdamW(self.diff.parameters(), lr=self.lr, weight_decay=0.0)
        g = torch.Generator().manual_seed(0)
        t0 = time.time()
        self.losses = []
        for step in range(self.steps):
            idx = torch.randint(len(X), (self.bs,), generator=g).to(self.device)
            for pg in opt.param_groups:
                pg["lr"] = self.lr * (1 - step / self.steps)
            opt.zero_grad()
            lm, lg = self.diff.mixed_loss(X[idx], {"y": Y[idx]})
            (lm + lg).backward()
            opt.step()
            # EMA as in the official trainer (0.999), with the usual warm-up so that a
            # shortened run does not keep the random initial weights inside the average.
            decay = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
            if step % 100 == 0:
                self.losses.append((step, float(lm), float(lg), time.time() - t0))
            if self.time_budget and time.time() - t0 > self.time_budget:
                break
        self.steps_done = step + 1
        self.diff._denoise_fn = ema
        self.diff.eval()
        return self

    def sample(self, n, seed):
        torch.manual_seed(seed)
        x, y = self.diff.sample_all(
            n, min(n, 5000), self.ydist.to(self.device), ddim=False
        )
        x = x.cpu().numpy()
        y = y.cpu()
        k = len(self.num)
        out = {}
        if k:
            xn = self.qt.inverse_transform(x[:, :k])
            for j, c in enumerate(self.num):
                v = np.clip(xn[:, j], *self.rng_num[c])
                out[c] = np.round(v).astype(int) if c in self.int_cols else v
        for j, c in enumerate(self.cat):
            out[c] = self.levels[c][x[:, k + j].astype(int)]
        out[self.target] = self.ylev[y.numpy().astype(int)]
        return pd.DataFrame(out)[self.cols]


from v2.setup_data import setup, column_types, seeds

torch.set_num_threads(1)
meta, t, _, _, _, _, o = setup(sys.argv[1])
model = TabDDPMGen(
    meta["target"], steps=5000, lr=0.001, batch_size=1024, d_layers=[256] * 3
).fit(t, column_types(t))
pd.DataFrame(
    model.losses, columns=["step", "multinomial", "gaussian", "seconds"]
).to_csv(o / "ddpm_loss.csv", index=False)
for s in seeds:
    model.sample(10000, s).to_csv(o / f"tables/TabDDPM_{s}.csv", index=False)
