import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests


def choose_file():
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=root, title="Выберите запись ЭКГ",
            initialdir=str(Path(__file__).resolve().parent),
            filetypes=[("Записи ЭКГ", "*.txt *.csv")],
        )
    finally:
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Анализ и отображение ЭКГ")
    parser.add_argument("file", nargs="?", help="Путь к файлу TXT или CSV")
    parser.add_argument("--fs", type=float, default=250, help="Частота в Гц")
    parser.add_argument("--column", type=int, default=0, help="Столбец с нуля")
    args = parser.parse_args()
    selected = args.file or choose_file()
    if not selected:
        return
    path = Path(selected)
    print("Файл:", path)
    with path.open("rb") as file:
        response = requests.post("http://127.0.0.1:8000/analyze", files={"file": file},
                                 params={"fs": args.fs, "column": args.column}, timeout=15)
    if response.status_code in (400, 422):
        parser.error(response.json()["detail"])
    response.raise_for_status()
    data = response.json()
    events = data["detected_events"]
    r = [event["r_index"] for event in events]
    j = [event["j_index"] for event in events if event["j_index"] is not None]
    print("R:", r)
    print("J:", j)
    print(data["calculated_features"])
    assert data["status"] == "success"
    fs = data["fs"]
    delay = round(0.080 * fs)
    assert all(e["j_index"] == e["r_index"] + delay for e in events if e["j_index"] is not None)
    time = np.arange(len(data["raw_signal"])) / fs
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    fig.suptitle(f"{path.name}  ·  {fs:g} Гц  ·  столбец {args.column}")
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
