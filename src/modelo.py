"""Propensão de compra (cross-sell) simulada e rotulada, com verdade conhecida.

Reimplementação própria inspirada no problema PA004: ordenar clientes por
propensão para priorizar contato comercial com orçamento limitado. Nenhum
dado, código ou texto do material original é reutilizado.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["idade", "tempo_casa_dias", "premio_anual", "ja_tem_seguro",
            "dano_veiculo", "idade_veiculo_anos", "canal_digital"]


def simular(n=50000, seed=42):
    rng = np.random.default_rng(seed)
    idade = np.clip(rng.normal(38, 12, n), 18, 85)
    tempo_casa = rng.integers(10, 300, n)
    premio = np.round(rng.lognormal(10.2, 0.55, n), 2)
    ja_tem = rng.binomial(1, 0.46, n)
    dano = rng.binomial(1, 0.42, n)
    idade_veiculo = rng.choice([0.5, 1.5, 3.5], n, p=[0.35, 0.45, 0.20])
    canal_digital = rng.binomial(1, 0.55, n)
    # Verdade: dano e veículo mais velho elevam interesse; já ter seguro reduz.
    logit = (-2.6 + 0.025 * (idade - 38) + 1.15 * dano + 0.35 * idade_veiculo
             - 1.5 * ja_tem + 0.25 * canal_digital
             + 0.15 * np.log(premio / np.median(premio)))
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    df = pd.DataFrame({"idade": idade, "tempo_casa_dias": tempo_casa,
                       "premio_anual": premio, "ja_tem_seguro": ja_tem,
                       "dano_veiculo": dano, "idade_veiculo_anos": idade_veiculo,
                       "canal_digital": canal_digital, "comprou": y,
                       "propensao_verdadeira": p})
    return df


def treinar_e_avaliar(df):
    treino, teste = train_test_split(df, test_size=0.30, random_state=42,
                                     stratify=df["comprou"])
    modelos = {
        "regressao_logistica": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.06, max_iter=300, random_state=42),
    }
    resultados = {}
    for nome, modelo in modelos.items():
        modelo.fit(treino[FEATURES], treino["comprou"])
        prob = modelo.predict_proba(teste[FEATURES])[:, 1]
        ordem = np.argsort(-prob)
        y_ordenado = teste["comprou"].to_numpy()[ordem]
        metricas = {"auc": float(roc_auc_score(teste["comprou"], prob)),
                    "pr_auc": float(average_precision_score(teste["comprou"], prob)),
                    "brier": float(brier_score_loss(teste["comprou"], prob))}
        for fracao in (0.05, 0.10, 0.20):
            k = int(len(teste) * fracao)
            metricas[f"precisao_top_{int(fracao*100)}pct"] = float(y_ordenado[:k].mean())
            metricas[f"recall_top_{int(fracao*100)}pct"] = float(
                y_ordenado[:k].sum() / y_ordenado.sum())
            metricas[f"lift_top_{int(fracao*100)}pct"] = float(
                y_ordenado[:k].mean() / teste["comprou"].mean())
        resultados[nome] = metricas
    base = float(brier_score_loss(teste["comprou"],
                                  np.full(len(teste), treino["comprou"].mean())))
    return resultados, {"n_treino": int(len(treino)), "n_teste": int(len(teste)),
                        "prevalencia_teste": float(teste["comprou"].mean()),
                        "brier_linha_base": base}
