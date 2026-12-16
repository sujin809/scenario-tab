from v2.setup_data import *
import torch, ctgan, sys, random, joblib

torch.set_num_threads(1)
name, method = sys.argv[1:]
m, t, _, _, _, _, o = setup(name)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
model = getattr(ctgan, method)(epochs=100, verbose=True, enable_gpu=False)
model.set_random_state(0)
with joblib.parallel_backend("threading", n_jobs=2):
    model.fit(t, discrete_columns=[c for c, k in column_types(t).items() if k == "cat"])
model.loss_values.to_csv(o / f"{method}_loss.csv", index=False)
for s in seeds:
    model.set_random_state(s)
    x = model.sample(10000)[t.columns]
    x.to_csv(o / f"tables/{method}_{s}.csv", index=False)
print("DONE")
