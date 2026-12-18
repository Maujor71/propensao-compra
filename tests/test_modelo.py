import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modelo import simular, treinar_e_avaliar  # noqa: E402


def test_simulacao_reprodutivel():
    assert simular(1000).equals(simular(1000))


def test_ranking_supera_aleatorio():
    resultados, contexto = treinar_e_avaliar(simular(20000))
    for metricas in resultados.values():
        assert metricas["auc"] > 0.65
        assert metricas["lift_top_10pct"] > 1.5
        assert metricas["brier"] < contexto["brier_linha_base"]
