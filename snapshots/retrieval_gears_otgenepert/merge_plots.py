from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


PLOT_FILES = [
    ("Adamson", "adamson_baseline_vs_retrieval_vs_gears_fold_averaged.png"),
    ("Dixit", "dixit_baseline_vs_retrieval_vs_gears_fold_averaged.png"),
    ("Norman", "norman_baseline_vs_retrieval_vs_gears_fold_averaged.png"),
]


def main() -> None:
    base_dir = Path(__file__).resolve().parent / "plots"
    output_path = base_dir / "baseline_vs_retrieval_vs_gears_fold_averaged_merged.png"

    fig, axes = plt.subplots(1, len(PLOT_FILES), figsize=(21, 7), constrained_layout=True)

    for ax, (title, filename) in zip(axes, PLOT_FILES):
        image = mpimg.imread(base_dir / filename)
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle("Baseline vs Retrieval vs GEARS Across Datasets", fontsize=18)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
