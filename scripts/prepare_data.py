"""
数据准备 - 清洗、划分、生成 data.yaml
用法: python scripts/prepare_data.py
"""

import os, random, shutil
from pathlib import Path

PROJECT = Path(r"C:\Users\wangjunyi\Desktop\梨子\pear_detector")
IMG_SRC = PROJECT.parent / "images"
LAB_SRC = PROJECT.parent / "labels"
DATA_DIR = PROJECT / "data"

random.seed(42)

def valid(line):
    parts = line.strip().split()
    if len(parts) != 5: return False
    try:
        c,x,y,w,h = map(float,parts)
        return c==0 and w>0 and h>0 and 0<=x<=1 and 0<=y<=1
    except: return False

if __name__ == '__main__':
    imgs = sorted(f for f in os.listdir(IMG_SRC) if f.lower().endswith(('.jpg','.jpeg','.png')))
    labs = sorted(f for f in os.listdir(LAB_SRC) if f.endswith('.txt'))
    stems = sorted({f.stem for f in map(Path,imgs)} & {f.stem for f in map(Path,labs)})
    
    valid_data = []
    for s in stems:
        with open(LAB_SRC/f"{s}.txt") as f:
            lines = [l for l in f.readlines() if valid(l)]
        if lines: valid_data.append((s,lines))
    
    random.shuffle(valid_data)
    n=len(valid_data)
    splits = [("train",valid_data[:int(n*0.7)]),("val",valid_data[int(n*0.7):int(n*0.9)]),("test",valid_data[int(n*0.9):])]
    
    for sp, data in splits:
        (DATA_DIR/"images"/sp).mkdir(parents=True,exist_ok=True)
        (DATA_DIR/"labels"/sp).mkdir(parents=True,exist_ok=True)
        for s,lines in data:
            for ext in ['.jpg','.jpeg','.png']:
                src = IMG_SRC / f"{s}{ext}"
                if src.exists(): shutil.copy2(src, DATA_DIR/"images"/sp/f"{s}{ext}"); break
            with open(DATA_DIR/"labels"/sp/f"{s}.txt","w") as f: f.writelines(lines)
        print(f"  {sp}: {len(data)} images")
    
    yaml = f"train: {(DATA_DIR/'images/train').as_posix()}\nval: {(DATA_DIR/'images/val').as_posix()}\ntest: {(DATA_DIR/'images/test').as_posix()}\nnc: 1\nnames: ['pear']\n"
    (DATA_DIR/"data.yaml").write_text(yaml)
    print(f"\nDone! Total: {n} images")
