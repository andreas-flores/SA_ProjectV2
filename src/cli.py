
import argparse
import os

from .pipeline import run_pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subreddit", default="wallstreetbets")
    p.add_argument("--flair", default="Discussion")
    p.add_argument("--target", type=int, default=25)
    p.add_argument("--out-raw", default="raw.csv")
    p.add_argument("--out-final", default="final.csv")
    p.add_argument("--device", default=None, help="cpu or cuda (optional)")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    device = args.device or ("cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    out_raw, out_final = run_pipeline(subreddit=args.subreddit, flair=args.flair, target=args.target, out_raw=args.out_raw, out_final=args.out_final, device=device, batch_size=args.batch_size)
    print(f"Wrote raw posts to {out_raw} and final results to {out_final}")


if __name__ == "__main__":
    main()
