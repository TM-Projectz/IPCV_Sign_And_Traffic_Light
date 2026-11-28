"""
This script will train the resnet18 on the given crops file
"""

import torch, torch.nn as nn
from pathlib import Path
from torchvision import datasets, models, transforms as T
from torch.utils.data import DataLoader

BASE = Path(__file__).resolve().parent.parent
CROPS = BASE / "crops"
dev = "cuda"

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([T.Resize((224, 224)), T.ColorJitter(0.3, 0.3, 0.3),
                      T.RandomRotation(8), T.ToTensor(), norm])   
eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])

train_ds = datasets.ImageFolder(CROPS / "train", train_tf)
val_ds = datasets.ImageFolder(CROPS / "val", eval_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
val_dl = DataLoader(val_ds, batch_size=64, num_workers=4)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
model.to(dev)

# Weight rare classes more heavily
counts = torch.bincount(torch.tensor(train_ds.targets))
weights = (counts.sum() / (len(counts) * counts)).float().to(dev)
loss_fn = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

best = 0
for epoch in range(20):
    model.train()
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval(); correct = 0
    with torch.no_grad():
        for x, y in val_dl:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    acc = correct / len(val_ds)
    print(f"epoch {epoch+1}: val acc {acc:.3f}")
    if acc > best:
        best = acc
        torch.save({"model": model.state_dict(), "classes": train_ds.classes},
                   BASE / "models" / "resnet18_best.pt")