"""Sort TinyImageNet's val images into class folders, as ImageFolder expects. Safe to run twice.

Usage: python tools/prepare_tinyimagenet.py dataset/tiny-imagenet-200
"""
import os
import shutil
import sys

root = sys.argv[1]
val = os.path.join(root, "val")
flat = os.path.join(val, "images")
if os.path.isdir(flat):
    with open(os.path.join(val, "val_annotations.txt")) as f:
        rows = [line.split("\t")[:2] for line in f if line.strip()]
    for name, wnid in rows:
        src = os.path.join(flat, name)
        if os.path.exists(src):
            os.makedirs(os.path.join(val, wnid), exist_ok=True)
            shutil.move(src, os.path.join(val, wnid, name))
    os.rmdir(flat)

folders = lambda split: sorted(d.name for d in os.scandir(os.path.join(root, split)) if d.is_dir())
train_classes, val_classes = folders("train"), folders("val")
assert train_classes == val_classes, f"train has {len(train_classes)} classes, val has {len(val_classes)}"
print(f"TinyImageNet ready: {len(train_classes)} classes")
