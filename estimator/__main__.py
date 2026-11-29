"""Command-line entry points for the frozen 4× reference estimator."""
import argparse
import json
import os
from pathlib import Path

from . import __doc__ as package_description


def add_fit_arguments(parser):
    parser.add_argument("--lr", required=True, type=Path, help="Decoded LR image or JPEG bitstream")
    parser.add_argument("--reference", required=True, type=Path, help="Observed HR image or .npy array")
    parser.add_argument("--coefficient-source", choices=("rgb", "bitstream"), default="rgb",
                        help="Recover the indices from decoded pixels or read the JPEG stream")
    parser.add_argument("--quality", type=int,
                        help="Encoder quality for RGB mode (default 40), or a table check for bitstream mode")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")


def main():
    parser = argparse.ArgumentParser(description=package_description)
    subcommands = parser.add_subparsers(dest="command", required=True)
    add_fit_arguments(subcommands.add_parser("fit", help="Fit the three reference alignment arms"))
    example = subcommands.add_parser("example", help="Run the deterministic synthetic Q40 example")
    example.add_argument("--output", type=Path, default=Path("example_output"),
                         help="Directory for the inputs and the JSON report")
    args = parser.parse_args()
    if args.command == "fit" and args.quality is not None and not 1 <= args.quality <= 100:
        parser.error("--quality must be between 1 and 100")

    # Match the CPU execution settings of the frozen geometry protocol.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    import cv2

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    from .pipeline import estimate, read_bitstream, read_pixels

    if args.command == "example":
        from .example import run

        report = run(args.output)
        destination = args.output / "decision.json"
    else:
        reference = read_pixels(args.reference)
        if args.coefficient_source == "bitstream":
            rgb, indices, steps = read_bitstream(args.lr, expected_quality=args.quality)
            report = estimate(rgb, reference, quantized_y=indices, quantization=steps)
        else:
            report = estimate(read_pixels(args.lr), reference, quality=args.quality or 40)
        destination = args.output

    output = json.dumps(report, indent=2, allow_nan=False)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
