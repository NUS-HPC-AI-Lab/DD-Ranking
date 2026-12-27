"""Train the TinyImageNet ResNet-18-BN teacher with the recipe on the methods branch
(D4M/tiny_imagenet_fkd/script/train_rn18.sh): 50 epochs, SGD, lr 0.2, batch size 256,
cosine schedule after 5 warmup epochs. Images are normalized as in the evaluation recipe.
The last epoch is saved, so the validation set is not used to pick a checkpoint.
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ddranking.utils import build_model

p = argparse.ArgumentParser()
p.add_argument("--data", default="dataset/tiny-imagenet-200")
p.add_argument("--out", default="teacher_models/TinyImageNet/ResNet-18-BN/ckpt_best.pt")
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--device", default="cuda")
args = p.parse_args()

torch.manual_seed(0)
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train = datasets.ImageFolder(os.path.join(args.data, "train"), transforms.Compose(
    [transforms.RandomResizedCrop(64), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]))
val = datasets.ImageFolder(os.path.join(args.data, "val"), transforms.Compose([transforms.ToTensor(), norm]))
kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=args.device == "cuda")
train_loader, val_loader = DataLoader(train, shuffle=True, drop_last=True, **kw), DataLoader(val, **kw)

model = build_model("ResNet-18-BN", num_classes=200, im_size=(64, 64), use_torchvision=True, device=args.device)
opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.SequentialLR(opt, [
    torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=args.warmup),
    torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - args.warmup))], milestones=[args.warmup])
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(args.epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    sched.step()
    model.eval()
    correct = 0
    with torch.inference_mode():
        for x, y in val_loader:
            correct += (model(x.to(args.device)).argmax(1).cpu() == y).sum().item()
    print(f"TEACHER epoch {epoch + 1}/{args.epochs} loss {loss.item():.3f} val acc {100 * correct / len(val):.2f}", flush=True)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save(model.state_dict(), args.out + ".tmp")
os.replace(args.out + ".tmp", args.out)
print(f"saved {args.out}")
