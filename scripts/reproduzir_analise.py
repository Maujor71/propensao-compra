"""Um comando reproduz a simulação, os modelos e as métricas de ranking."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modelo import simular, treinar_e_avaliar  # noqa: E402


def main():
    df = simular()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data/simulado.csv", index=False)
    resultados, contexto = treinar_e_avaliar(df)
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
    tabela = pd.DataFrame(resultados).T
    tabela.to_csv(reports / "metricas.csv")
    resumo = {"simulado": True, **contexto, "modelos": resultados}
    (reports / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    fracoes = [5, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for nome in resultados:
        axes[0].plot(fracoes, [resultados[nome][f"lift_top_{f}pct"] for f in fracoes],
                     marker="o", label=nome)
        axes[1].plot(fracoes, [resultados[nome][f"recall_top_{f}pct"] * 100 for f in fracoes],
                     marker="o", label=nome)
    axes[0].axhline(1, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Parcela contatada (%)"); axes[0].set_ylabel("Lift")
    axes[0].set_title("Lift por parcela contatada"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Parcela contatada (%)"); axes[1].set_ylabel("Compradores capturados (%)")
    axes[1].set_title("Recall por parcela contatada"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(reports / "figura_resumo.png", dpi=150); plt.close(fig)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
