"""Batch-process every image in input/ and save annotated results to output/.

Usage:
    python detect.py [--input input --output output --conf 0.25]
"""
import argparse
import os

from model_utils import load_model


def main():
    parser = argparse.ArgumentParser(description="CleaRoute batch detection")
    parser.add_argument("--input", default="input", help="Input image folder")
    parser.add_argument("--output", default="output", help="Output image folder")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    model, model_path = load_model()
    print(f"Using model: {model_path}")

    os.makedirs(args.input, exist_ok=True)
    os.makedirs(args.output, exist_ok=True)

    # Check if the input folder is empty
    if not os.listdir(args.input):
        print(f"The '{args.input}' folder is empty. Please add images to it "
              "and run the script again.")
        return

    processed = 0
    for file in sorted(os.listdir(args.input)):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(args.input, file)
            results = model(path, conf=args.conf)
            count = len(results[0].boxes) if results[0].boxes is not None else 0
            results[0].save(filename=os.path.join(args.output, file))
            processed += 1
            print(f"{file}: {count} detection(s)")

    print(f"Detection complete ({processed} image(s)). Check the {args.output}/ folder.")


if __name__ == "__main__":
    main()
