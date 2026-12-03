"""Draw the two figures used by section 2.3 (nodes and links, wiring map).

Both are plain black-on-white so they print cleanly, and both are generated
from the constants in the report, not hand-drawn.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

INK = "#000000"
EDGE_LW = 1.1
FONT = "DejaVu Sans"


def box(ax, x0, y0, x1, y1, title, lines=(), title_size=9.0, body_size=7.6):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white",
                           edgecolor=INK, linewidth=EDGE_LW, zorder=2))
    ymid = (y0 + y1) / 2.0
    n = 1 + len(lines)
    step = 2.1
    ty = ymid + (n - 1) * step / 2.0
    ax.text((x0 + x1) / 2.0, ty, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", family=FONT, zorder=3)
    for k, line in enumerate(lines):
        ax.text((x0 + x1) / 2.0, ty - step * (k + 1), line, ha="center",
                va="center", fontsize=body_size, family=FONT, zorder=3)


def arrow(ax, xy0, xy1, label=None, style="-", lw=EDGE_LW, dy=1.4,
          dashed=False, label_size=7.6):
    ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle="-|>", mutation_scale=9,
                                 linewidth=lw, color=INK, zorder=1,
                                 linestyle=(0, (4, 2)) if dashed else style,
                                 shrinkA=0, shrinkB=0))
    if label:
        lx = (xy0[0] + xy1[0]) / 2.0
        ly = (xy0[1] + xy1[1]) / 2.0 + dy
        ax.text(lx, ly, label, ha="center", va="bottom", fontsize=label_size,
                family=FONT, zorder=4)


# ---------------------------------------------------------------- figure 1
def figure_nodes(path="fig_nodes.png"):
    fig, ax = plt.subplots(figsize=(6.7, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    box(ax, 0.5, 10, 17, 30, "Android phone",
        ["IP Webcam", "480×360 MJPEG", "30 FPS", "gyro, mag, accel"],
        title_size=8.4, body_size=7.0)
    box(ax, 25, 4, 53, 36, "Host laptop i3-1005G1",
        ["OpenCV · MediaPipe", "OpenVINO lite / full", "Kalman · PID · tuner"],
        title_size=8.6, body_size=7.4)
    box(ax, 61, 10, 78, 30, "ESP32",
        ["SteeringPID", "pulse pivots", "400 ms failsafe"],
        title_size=8.6, body_size=7.0)
    box(ax, 85, 10, 99.5, 30, "2 × L298N",
        ["4 geared", "motors"], title_size=8.4, body_size=7.0)

    arrow(ax, (17, 25), (25, 25), "MJPEG\nover WiFi", dy=0.4, label_size=6.8)
    arrow(ax, (25, 15), (17, 15), "sensors\n25 Hz", dy=-4.6, label_size=6.8)
    arrow(ax, (53, 24), (61, 24), "UDP 4210\nS:T:X", dy=0.4, label_size=6.8)
    arrow(ax, (61, 15), (53, 15), "UDP 4211\nreserved", dy=-4.6,
          dashed=True, label_size=6.8)
    arrow(ax, (78, 20), (85, 20), "PWM\n1 kHz", dy=0.4, label_size=6.8)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
SIGNALS = [
    ("33", "ENA"), ("25", "IN1"), ("26", "IN2"),
    ("27", "IN3"), ("14", "IN4"), ("32", "ENB"),
]
RIGHT_GPIO = ["22", "23", "21", "19", "18", "5"]


def figure_wiring(path="fig_wiring.png"):
    fig = plt.figure(figsize=(6.7, 5.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.10)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    ax.text(50, 60, "(a)  control signals: ESP32 to both L298N boards",
            ha="center", va="top", fontsize=8.6, family=FONT, fontweight="bold")

    ax.add_patch(Rectangle((1, 6), 21, 50, facecolor="white", edgecolor=INK,
                           linewidth=EDGE_LW, zorder=2))
    ax.add_patch(Rectangle((30, 6), 40, 50, facecolor="white", edgecolor=INK,
                           linewidth=EDGE_LW, zorder=2))
    ax.add_patch(Rectangle((78, 6), 21, 50, facecolor="white", edgecolor=INK,
                           linewidth=EDGE_LW, zorder=2))
    ax.text(11.5, 53.4, "L298N  left", ha="center", va="center",
            fontsize=9.0, fontweight="bold", family=FONT, zorder=3)
    ax.text(50, 53.4, "ESP32  DevKit", ha="center", va="center",
            fontsize=9.0, fontweight="bold", family=FONT, zorder=3)
    ax.text(88.5, 53.4, "L298N  right", ha="center", va="center",
            fontsize=9.0, fontweight="bold", family=FONT, zorder=3)

    ys = [44, 38, 32, 26, 20, 14]
    notes = ["PWM A", "dir A", "dir A", "dir B", "dir B", "PWM B"]
    for y, (gpio, pin), note, rgpio in zip(ys, SIGNALS, notes, RIGHT_GPIO):
        # left board: pin name at its right edge, GPIO at the ESP32 left edge
        ax.text(20.6, y, pin, ha="right", va="center", fontsize=8.0,
                family=FONT, fontweight="bold", zorder=3)
        ax.text(31.4, y, "GPIO " + gpio, ha="left", va="center", fontsize=8.0,
                family=FONT, zorder=3)
        ax.plot([21.4, 30.6], [y, y], color=INK, linewidth=0.9, zorder=1)
        ax.text(11.5, y - 2.6, note, ha="center", va="center", fontsize=6.8,
                family=FONT, color="#333333", zorder=3)
        # right board, mirrored
        ax.text(68.6, y, "GPIO " + rgpio, ha="right", va="center", fontsize=8.0,
                family=FONT, zorder=3)
        ax.text(79.4, y, pin, ha="left", va="center", fontsize=8.0,
                family=FONT, fontweight="bold", zorder=3)
        ax.plot([69.4, 78.6], [y, y], color=INK, linewidth=0.9, zorder=1)


    # ---------------------------------------------------------- power panel
    bx = fig.add_subplot(gs[1])
    bx.set_xlim(0, 100); bx.set_ylim(0, 40); bx.axis("off")
    bx.text(50, 38, "(b)  power distribution", ha="center", va="top",
            fontsize=8.6, family=FONT, fontweight="bold")

    def bp(x0, x1, y0, y1, title, sub=()):
        bx.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white",
                               edgecolor=INK, linewidth=EDGE_LW, zorder=2))
        cy = (y0 + y1) / 2.0
        bx.text((x0 + x1) / 2.0, cy + (1.4 if sub else 0), title, ha="center",
                va="center", fontsize=8.2, fontweight="bold", family=FONT,
                zorder=3)
        for k, s in enumerate(sub):
            bx.text((x0 + x1) / 2.0, cy - 2.2 * (k + 1) + 0.6, s, ha="center",
                    va="center", fontsize=7.0, family=FONT, zorder=3)

    bp(2, 24, 18, 31, "12 V battery pack", ["4 × 3.7 V cells"])
    bp(35, 61, 26, 35, "L298N ×2")
    bp(35, 61, 5, 14, "LM2596", ["150 kHz, 3 A rated"])
    bp(74, 97, 5, 14, "ESP32", ["5 V, 500 mA peak"])

    bx.add_patch(FancyArrowPatch((24, 27), (35, 30.5), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=EDGE_LW,
                                 color=INK, shrinkA=0, shrinkB=0))
    bx.text(29.0, 30.6, "12 V", ha="center", va="bottom", fontsize=7.4,
            family=FONT)
    bx.add_patch(FancyArrowPatch((24, 22), (35, 9.5), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=EDGE_LW,
                                 color=INK, shrinkA=0, shrinkB=0))
    bx.text(29.6, 12.0, "12 V", ha="center", va="bottom", fontsize=7.4,
            family=FONT)
    bx.add_patch(FancyArrowPatch((61, 9.5), (74, 9.5), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=EDGE_LW,
                                 color=INK, shrinkA=0, shrinkB=0))
    bx.text(67.5, 11.0, "5 V", ha="center", va="bottom", fontsize=7.4,
            family=FONT)
    bx.text(50, 1.6, "common ground between pack, drivers, converter and board",
            ha="center", va="center", fontsize=7.0, family=FONT, style="italic")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    figure_nodes()
    figure_wiring()
    print("wrote fig_nodes.png and fig_wiring.png")
