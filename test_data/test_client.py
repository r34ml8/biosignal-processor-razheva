from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests


def main():
    path = Path(__file__).with_name("raw_signal.txt")
    with path.open("rb") as file:
        response = requests.post("http://127.0.0.1:8000/analyze", files={"file": file},
                                 params={"fs": 250}, timeout=15)
    response.raise_for_status()
    data = response.json()
    events = data["detected_events"]
    r = [event["r_index"] for event in events]
    j = [event["j_index"] for event in events if event["j_index"] is not None]
    print("R:", r)
    print("J:", j)
    print(data["calculated_features"])
    assert data["status"] == "success"
    assert all(e["j_index"] == e["r_index"] + 20 for e in events if e["j_index"] is not None)

    fs = data["fs"]
    time = np.arange(len(data["raw_signal"])) / fs
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    for ax, key, title in zip(axes, ["raw_signal", "filtered_signal"],
                              ["Исходная ЭКГ", "ЭКГ после фильтрации"]):
        y = np.array(data[key])
        ax.plot(time, y, color="#175a80", linewidth=1)
        if key == "filtered_signal":
            ax.plot(time, data["baseline"], color="#b65300", linestyle="--",
                    linewidth=1.5, label="Изолиния (сплайн)")
        ax.scatter(time[r], y[r], color="#cc3c32", label="R", zorder=3)
        ax.scatter(time[j], y[j], color="#00865f", marker="D", label="J", zorder=3)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Амплитуда, усл. ед.")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", ncol=2)
    axes[1].set_xlabel("Время, с")
    plt.show()


if __name__ == "__main__":
    main()
