"""Retrain v2 baselines (bench.py / ddpm.py settings) without touching v2/out.
python -m v3.base_train adult|default|shoppers CTGAN|TVAE|TabDDPM -> v3/baselines/<name>/<method>_<seed>.csv"""
import sys, random, json
from pathlib import Path
import numpy as np, pandas as pd, torch, joblib
torch.set_num_threads(1)
name, method = sys.argv[1:]
seeds = range(1214, 1219)
if name == 'shoppers':
    from sjds.common import load_table, split, column_types
    src = __import__('paths').SCENARIO_TAB; meta = json.loads((src / 'sjds2/meta/shoppers.json').read_text())
    t, _ = split(load_table(src / meta['file'], meta), 9864)
else:
    from v2.setup_data import setup, column_types
    meta, t, *_ = setup(name)
o = Path('v3/baselines') / name; o.mkdir(parents=True, exist_ok=True)
if method == 'TabDDPM':
    from v2.ddpm_lib import TabDDPMGen
    model = TabDDPMGen(meta['target'], steps=5000, lr=0.001, batch_size=1024, d_layers=[256] * 3).fit(t, column_types(t))
    pd.DataFrame(model.losses, columns=['step', 'multinomial', 'gaussian', 'seconds']).to_csv(o / 'ddpm_loss.csv', index=False)
    for s in seeds: model.sample(10000, s).to_csv(o / f'TabDDPM_{s}.csv', index=False)
else:
    import ctgan
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    model = getattr(ctgan, method)(epochs=100, verbose=False, enable_gpu=False); model.set_random_state(0)
    with joblib.parallel_backend('threading', n_jobs=2):
        model.fit(t, discrete_columns=[c for c, k in column_types(t).items() if k == 'cat'])
    model.loss_values.to_csv(o / f'{method}_loss.csv', index=False)
    for s in seeds:
        model.set_random_state(s); model.sample(10000)[t.columns].to_csv(o / f'{method}_{s}.csv', index=False)
print('DONE', name, method, len(t))
