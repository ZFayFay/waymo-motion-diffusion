"""Render the tables of whitepaper.md as images (figures/table1.png, table2.png) for platforms without tables. Usage: python src/make_tables.py"""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAVY, LINE, ALT = "#0B1B3F", "#DDE5EE", "#F7FAFC"


def main():
    blocks = re.findall(r"((?:^\|.*\|\n)+)", (ROOT / "whitepaper.md").read_text(), flags=re.M)
    for i, b in enumerate(blocks, 1):
        rows = [[c.strip().replace("&nbsp;", " ") for c in r.strip().strip("|").split("|")] for r in b.strip().split("\n")]
        head, body = rows[0], rows[2:]
        head = [h.replace(" (", "\n(") if j else h for j, h in enumerate(head)]
        w0 = 0.40 if i == 1 else 0.13
        widths = [w0] + [(1 - w0) / (len(head) - 1)] * (len(head) - 1)
        if i == 3:
            widths = [0.40, 0.15, 0.27, 0.18]
        if i == 2:
            widths = [0.12, 0.09, 0.15, 0.15, 0.13, 0.13, 0.23]
            head = [h.replace("minFDE ", "minFDE\n").replace("Miss ", "Miss\n").replace("Difference ", "Difference\n") for h in head]
        hh = {1: 0.75, 2: 1.0}.get(i, 0.55)
        fh = hh + 0.42 * len(body)
        fig, ax = plt.subplots(figsize=(11, fh), dpi=200)
        ax.set_position([0, 0, 1, 1])
        ax.axis("off")
        t = ax.table(cellText=body, colLabels=head, colWidths=widths, cellLoc="left", loc="upper center", bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False); t.set_fontsize(10.5)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor(LINE); cell.set_linewidth(0.6); cell.set_height(hh / fh if r == 0 else 0.42 / fh)
            cell.PAD = 0.04
            if r == 0:
                cell.set_facecolor(NAVY); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor(ALT if r % 2 == 0 else "white"); cell.get_text().set_color("#14213D")
        fig.savefig(ROOT / "figures" / f"table{i}.png", bbox_inches="tight", pad_inches=0.08, facecolor="white")
        plt.close(fig)
        print("table", i, len(body), "rows")


if __name__ == "__main__":
    main()
