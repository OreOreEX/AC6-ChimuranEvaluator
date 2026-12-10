"""Find horizontal bar rows in panel regions by brightness profile."""
import sys
import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
for name, (x0, x1, y0, y1) in {"left": (180, 345, 540, 780), "right": (1570, 1745, 300, 540)}.items():
    reg = hsv[y0:y1, x0:x1]
    white = (reg[..., 2] > 200) & (reg[..., 1] < 60)
    prof = white.mean(axis=1)
    print(name)
    for i, v in enumerate(prof):
        if v > 0.3:
            cols = np.where(white[i])[0]
            print(f"  y={y0+i} frac={v:.2f} x={x0+cols.min()}..{x0+cols.max()}")
