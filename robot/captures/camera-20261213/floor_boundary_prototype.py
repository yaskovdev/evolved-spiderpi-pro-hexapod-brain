import cv2, numpy as np, json, sys
d, out = sys.argv[1], sys.argv[2]
m = json.load(open(f'{d}/scan.json'))
def boundary(img):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    patch = np.concatenate([lab[400:440, 60:220].reshape(-1, 3), lab[400:440, 420:580].reshape(-1, 3)])
    mu, cov = patch.mean(0), np.cov(patch.T) + np.eye(3) * 4
    inv = np.linalg.inv(cov)
    diff = lab - mu
    dist = np.einsum('hwi,ij,hwj->hw', diff, inv, diff)
    floor = (dist < 16).astype(np.uint8)
    floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    rows = np.full(img.shape[1], -1)
    for x in range(0, img.shape[1], 4):
        top = 375 if 240 <= x < 410 else 439
        col = floor[:top + 1, x]
        y = top
        while y > 0 and (col[y] or col[max(0, y - 6):y].sum() > 3):
            y -= 1
        rows[x] = y
    return floor, rows
ims = []
for e in m:
    img = cv2.imread(f"{d}/scan_{e['i']:02d}.jpg")
    floor, rows = boundary(img)
    vis = img.copy(); vis[floor > 0] = (vis[floor > 0] * 0.5 + np.array([0, 80, 0])).astype(np.uint8)
    for x in range(0, img.shape[1], 4):
        cv2.circle(vis, (x, int(rows[x])), 2, (0, 0, 255), -1)
    e['row'] = int(np.median(rows[300:344:4]))
    vis = cv2.resize(vis, (256, 192))
    cv2.putText(vis, '%d s=%.2f r=%d' % (e['i'], e['sonar'], e['row']), (4, 18), 0, 0.5, (0, 255, 255), 2)
    ims.append(vis)
while len(ims) % 4: ims.append(np.zeros_like(ims[0]))
print(cv2.imwrite(out, np.vstack([np.hstack(ims[i:i+4]) for i in range(0, len(ims), 4)])))
print([(e['sonar'], e['row']) for e in m])
