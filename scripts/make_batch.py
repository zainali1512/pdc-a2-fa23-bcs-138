"""Make a small test batch from YOUR OWN train.txt to test the Jenkins loop.
Usage: python scripts/make_batch.py train.txt data/batch_test.csv 1000"""
import sys, random, csv

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ids = [l.strip() for l in open(src) if l.strip()]
with open(dst, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["image_id", "label"])
    for i in random.Random(7).sample(ids, n):
        w.writerow([i, i.split("/")[0]])
print(f"wrote {n} rows to {dst}")
