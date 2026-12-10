"""Figure for the Aryana et al. (Small 2023) validation, read from validation/aryana_results.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "validation", "aryana_results.json")))

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

# (a) size scaling at equal amorphization (86 %)
sc = sorted(res["scaling"], key=lambda r: r["w"])
w = np.array([r["w"] for r in sc]) * 1e6
P = np.array([r["P"] for r in sc]) / 1e3
ref = P[np.argmin(abs(w - 200))]
a1.plot(w, ref * w / 200, "--", color=GRAY, lw=1.5, label="linear scaling from 200 µm")
a1.plot(w, P, "-o", color=BLUE, lw=2, ms=6, label="this simulator")
a1.plot([1.5, 200], [3.0, 140.0], "s", color=ORANGE, ms=9, mec="white", mew=1.5, label="Aryana et al. 2023")
a1.annotate("paper: 3 mW/µm\n(linear: 1 mW/µm)", (1.5, 3.0), (2.2, 9), color=INK, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
a1.annotate(f"sim: {P[0]:.2f} mW/µm", (1.5, P[0]), (1.6, 1.4), color=INK, fontsize=9)
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlabel("heater width W (µm)")
a1.set_ylabel("power for 86 % amorphized (mW/µm)")
a1.set_title("Size scaling, 10 µs pulse", color=INK, loc="left")
a1.grid(True, which="major", color="#e6e6e6", lw=0.8)
a1.legend(frameon=False, loc="upper left")

# (b) GSST peak temperature vs time, 200 um heater
for r, col in ((res["checks"][1], BLUE), (res["checks"][0], ORANGE)):
    t = np.array(r["trace"]["t"]) * 1e6
    a2.plot(t, r["trace"]["T_pcm_max"], color=col, lw=2, label=f"{r['P'] / 1e3:.0f} mW/µm")
    a2.text(t[-1] + 0.2, r["trace"]["T_pcm_max"][-1], f"{r['P'] / 1e3:.0f} mW/µm", color=INK, va="center", fontsize=9)
a2.axhline(873.15, color=GRAY, lw=1, ls=":")
a2.text(0.3, 878, "Tm = 600 °C", color=INK2, fontsize=9)
a2.plot([10.11], [947], "s", color=INK, ms=8, mec="white", mew=1.5)
a2.annotate("paper: 947 K at\nend of pulse", (10.11, 947), (5.2, 990), color=INK, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
a2.set_xlim(0, 15.5)
a2.set_xlabel("time (µs)")
a2.set_ylabel("max GSST temperature (K)")
a2.set_title("200 µm heater, 10 µs pulse, BOX 3 µm", color=INK, loc="left")
a2.grid(True, color="#e6e6e6", lw=0.8)

fig.tight_layout()
out = os.path.join(HERE, "validation", "aryana_validation.png")
fig.savefig(out, dpi=150)
print(out)
