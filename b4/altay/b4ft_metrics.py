"""Keep the completed B4ft epoch history and render dependency-free SVG figures."""
from collections import deque
import csv
from html import escape
import io
import math


FIELDS = (
    "epoch", "optimizer_updates", "mean_training_loss", "mean_l1", "mean_kl", "learning_rate",
    "clean_fraction", "mean_sigma_t_cm", "mean_sigma_r_deg", "epoch_seconds", "slurm_job_id",
)
COLORS = ("#17638b", "#b45c27", "#55764a")


class EpochHistory:
    def __init__(self, path, job_id):
        self.path = path
        self.job_id = job_id
        self.rows = []
        if path.is_file():
            contents = path.read_text()
            # An interrupted append can leave an incomplete last row.
            complete = contents if contents.endswith("\n") else contents[:contents.rfind("\n") + 1]
            if complete:
                reader = csv.DictReader(io.StringIO(complete))
                if reader.fieldnames != list(FIELDS):
                    raise ValueError(f"Unexpected epoch CSV header in {path}.")
                self.rows = list(reader)
                if any(row.get(None) is not None or None in row.values() for row in self.rows):
                    raise ValueError(f"Incomplete epoch CSV row in {path}.")
            if complete != contents:
                self._replace(self.rows)

    def _replace(self, rows):
        temp = self.path.with_suffix(".csv.part")
        with temp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(self.path)

    def record(self, values):
        epoch = values["epoch"]
        row = {**values, "slurm_job_id": self.job_id}
        if not all(math.isfinite(float(row[field])) for field in FIELDS[:-1]):
            raise ValueError(f"Nonfinite training metric at epoch {epoch}.")
        if self.rows and epoch <= int(self.rows[-1]["epoch"]):
            # The newest checkpoint can predate the last logged epoch after a stop.
            rows = [prior for prior in self.rows if int(prior["epoch"]) < epoch]
            self._replace([*rows, row])
            self.rows = rows
        else:
            with self.path.open("a", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
        self.rows.append(row)


def smooth(values, width=25):
    history = deque(maxlen=width)
    for value in values:
        history.append(value)
        yield sum(history) / len(history)


def panel_svg(epochs, series, label, top, ymax):
    left, right, height = 105, 1015, 200
    bottom = top + height
    target = epochs[-1]

    def x(value):
        return left + (right - left) * value / target

    def y(value):
        return bottom - height * value / ymax

    elements = [f'<text x="{left}" y="{top - 28}" font-size="18" font-weight="bold">{escape(label)}</text>']
    for i in range(5):
        tick = ymax * i / 4
        yy = y(tick)
        elements.append(f'<path d="M {left} {yy} H {right}" stroke="#dce5ee"/>')
        elements.append(f'<text x="{left - 12}" y="{yy + 4}" text-anchor="end">{tick:.3g}</text>')
    for i in range(7):
        tick = round(target * i / 6)
        elements.append(f'<text x="{x(tick)}" y="{bottom + 22}" text-anchor="middle">{tick:,}</text>')
    elements.append(f'<text x="{(left + right) / 2}" y="{bottom + 43}" text-anchor="middle">Fine-tune epoch</text>')

    for i, (series_name, values) in enumerate(series):
        color = COLORS[i]
        legend_x = 540 + 155 * i
        elements.append(f'<path d="M {legend_x} {top - 31} h 17" stroke="{color}" stroke-width="3"/>')
        elements.append(f'<text x="{legend_x + 23}" y="{top - 27}">{escape(series_name)}</text>')
        for observations, opacity, width in ((values, 0.24, 1), (smooth(values), 1, 2.5)):
            points = " ".join(f"{x(epoch):.2f},{y(value):.2f}" for epoch, value in zip(epochs, observations, strict=True))
            elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                            f'stroke-opacity="{opacity}" stroke-width="{width}"/>')
    return elements


def figure(path, title, epochs, panels):
    height = 105 + 305 * len(panels)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="13" fill="#182736">',
        f'<text x="105" y="44" font-size="27" font-weight="bold">{escape(title)}</text>',
        f'<text x="105" y="70" fill="#42546a">B4ft seed 0 · B2 20k initialization · {epochs[-1]:,} fine-tune epochs '
        '· faint lines show epoch values, solid lines show 25-epoch trailing means</text>',
    ]
    for index, (label, series, ymax) in enumerate(panels):
        elements.extend(panel_svg(epochs, series, label, top=125 + 305 * index, ymax=ymax))
    elements.extend(("</g>", "</svg>"))
    temp = path.with_suffix(".svg.part")
    temp.write_text("\n".join(elements) + "\n")
    temp.replace(path)


def write_figures(output, rows, target):
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, target + 1)):
        raise ValueError(f"Expected epochs 1–{target} in training_metrics.csv before writing the final figures.")

    def values(key, scale=1.0):
        return [float(row[key]) * scale for row in rows]

    loss = [("Total loss", values("mean_training_loss")), ("L1", values("mean_l1")), ("KL", values("mean_kl"))]
    loss_max = max(max(series) for _, series in loss)
    figure(output / "training_loss.svg", "B4ft ACT training loss", epochs,
           [("Mean loss per epoch", loss, max(0.01, loss_max * 1.1))])
    figure(output / "training_noise.svg", "B4ft sampled camera noise", epochs, [
        ("Mean sampled sigma", [("Translation (cm)", values("mean_sigma_t_cm")),
                                ("Rotation (°)", values("mean_sigma_r_deg"))], 5),
        ("Clean samples (%)", [("Observed share", values("clean_fraction", 100))], 100),
    ])
