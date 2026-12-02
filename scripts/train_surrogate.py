"""Train a streaming MLP surrogate on prepared train and validation data."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

DATA = ROOT / 'data_split' / 'Raw_DATASET'
OUT = ROOT / 'falsification_luqman' / 'results' / 'mlp_final.pt'
CHUNK = 50000
BATCH = 8192
EPOCHS = 5
SEED = 42

class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def chunks(paths):
    for path in paths:
        print(f'  Reading {path.parent.name}/{path.name}', flush=True)
        yield from pd.read_csv(path, chunksize=CHUNK)

def main():
    paths = [p for split in ('train', 'validation') for p in sorted((DATA / split).glob('*.csv'))]
    if not paths or not any((DATA / 'train').glob('*.csv')) or not any((DATA / 'validation').glob('*.csv')):
        raise FileNotFoundError('Prepared train and validation CSVs are required.')
    features = [c for c in pd.read_csv(paths[0], nrows=0).columns if c not in ('label','type','__time')]
    scaler = StandardScaler(); positives=0; count=0
    for chunk in chunks(paths):
        values=chunk[features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all(): raise ValueError('Nonfinite features')
        labels=chunk['label'].to_numpy()
        if not np.isin(labels,[0,1]).all(): raise ValueError('Labels must be binary')
        scaler.partial_fit(values); positives+=int(labels.sum()); count+=len(labels)
    if not 0 < positives < count: raise ValueError('Training needs both classes')
    mu=scaler.mean_.astype(np.float32); sd=scaler.scale_.astype(np.float32)
    torch.manual_seed(SEED); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Surrogate device: {device}', flush=True)
    model=MLP(len(features)).to(device); opt=torch.optim.Adam(model.parameters(),lr=.001)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((count-positives)/positives, dtype=torch.float32, device=device))
    for epoch in range(EPOCHS):
        model.train(); loss_sum=0.; seen=0
        for chunk in chunks(paths):
            x=torch.from_numpy((chunk[features].to_numpy(dtype=np.float32)-mu)/sd)
            y=torch.from_numpy(chunk['label'].to_numpy(dtype=np.float32))
            for ids in torch.randperm(len(x)).split(BATCH):
                opt.zero_grad(); loss=loss_fn(model(x[ids].to(device)),y[ids].to(device)); loss.backward(); opt.step()
                loss_sum+=float(loss.detach())*len(ids); seen+=len(ids)
        print(f'Surrogate epoch {epoch+1}/{EPOCHS}: rows={seen:,}, loss={loss_sum/seen:.5f}',flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'mu':mu,'sd':sd,'features':features},OUT)
    print(f'Saved surrogate: {OUT}',flush=True)

if __name__=='__main__': main()
