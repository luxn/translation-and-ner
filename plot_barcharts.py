import numpy as np
import matplotlib.pyplot as plt

locationData = [
    {
        "name": "O Vas De Lisboa",
        "Original SpaCy": 0.59,
        "Original GliNER": 0.84,
        "Mistral SpaCy": 0.68,
        "Mistral GliNER": 0.87,
        "NLLB SpaCy": 0.64,
        "NLLB GliNER": 0.72,
    },
    {
        "name": "La Madonna Santissima Rosario",
        "Original SpaCy": 0.23,
        "Original GliNER": 0.51,
        "Mistral SpaCy": 0.48,
        "Mistral GliNER": 0.52,
        "NLLB SpaCy": 0.43,
        "NLLB GliNER": 0.26,
    },
    {
        "name": "Staden Stockholm",
        "Original SpaCy": 0.05,
        "Original GliNER": 0.19,
        "Mistral SpaCy": 0.36,
        "Mistral GliNER": 0.16,
        "NLLB SpaCy": 0.26,
        "NLLB GliNER": 0.22,
    },
]

dateData = [
    {
        "name": "O Vas De Lisboa",
        "Original SpaCy": 0.36,
        "Original GliNER": 0.54,
        "Mistral SpaCy": 0.33,
        "Mistral GliNER": 0.76,
        "NLLB SpaCy": 0.26,
        "NLLB GliNER": 0.75,
    },
    {
        "name": "La Madonna Santissima Rosario",
        "Original SpaCy": 0.00,
        "Original GliNER": 0.58,
        "Mistral SpaCy": 0.48,
        "Mistral GliNER": 0.85,
        "NLLB SpaCy": 0.46,
        "NLLB GliNER": 0.41,
    },
    {
        "name": "Staden Stockholm",
        "Original SpaCy": 0.10,
        "Original GliNER": 0.92,
        "Mistral SpaCy": 0.42,
        "Mistral GliNER": 0.74,
        "NLLB SpaCy": 0.41,
        "NLLB GliNER": 0.78,
    },
]

SERIES = [
    "Original SpaCy",
    "Original GliNER",
    "Mistral SpaCy",
    "Mistral GliNER",
    "NLLB SpaCy",
    "NLLB GliNER",
]

# Same shade family:
# SpaCy = reds, GliNER = blues (three intensities each)
COLORS = {
    "Original SpaCy": "#b2182b",  # red
    "Mistral SpaCy":  "#d6604d",  # darker red
    "NLLB SpaCy":     "#f4a582",  # lighter red
    "Original GliNER":"#2166ac",  # blue
    "Mistral GliNER": "#4393c3",  # darker blue
    "NLLB GliNER":    "#92c5de",  # lighter blue
}

def add_value_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(
            fmt.format(h),
            (b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#111",
            clip_on=False,
        )

def grouped_bar(ax, data, title):
    names = [d["name"] for d in data]
    x = np.arange(len(names))

    n = len(SERIES)
    group_width = 0.84
    bar_w = group_width / n
    offsets = (np.arange(n) - (n - 1) / 2) * bar_w

    for i, s in enumerate(SERIES):
        vals = [d[s] for d in data]
        bars = ax.bar(
            x + offsets[i],
            vals,
            width=bar_w * 0.95,
            label=s,
            color=COLORS[s],
            edgecolor="white",
            linewidth=0.6,
        )
        add_value_labels(ax, bars)

    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)  # extra headroom for value labels
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, ncols=2, frameon=False)

def main():
    # Individual plots
    fig1, ax1 = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    grouped_bar(ax1, locationData, "F1-Scores for Location Entity Recognition")
    fig1.savefig("location_barchart.png", dpi=220)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    grouped_bar(ax2, dateData, "F1-Scores for Date Entity Recognition")
    fig2.savefig("date_barchart.png", dpi=220)
    plt.close(fig2)

    # Combined (side-by-side)
    fig, (axL, axD) = plt.subplots(2, 1, figsize=(10.5, 10.4), constrained_layout=True)
    grouped_bar(axL, locationData, "F1-Scores for Location Entity Recognition")
    grouped_bar(axD, dateData, "F1-Scores for Date Entity Recognition")
    fig.savefig("combined_barcharts.png", dpi=300)
    plt.close(fig)

    print("Saved: location_barchart.png, date_barchart.png, combined_barcharts.png")

if __name__ == "__main__":
    main()
