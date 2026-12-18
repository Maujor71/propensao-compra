# Propensão de compra: ranking para contato com orçamento limitado

[![CI](https://github.com/Maujor71/propensao-compra/actions/workflows/ci.yml/badge.svg)](https://github.com/Maujor71/propensao-compra/actions/workflows/ci.yml)

Reimplementação própria do problema de cross-sell de seguros, com **dado simulado e rotulado como simulado** (50.000 clientes, verdade conhecida). A pergunta é operacional: quem contatar primeiro quando o orçamento alcança só uma fração da base?

![Lift e recall por parcela contatada](reports/figura_resumo.png)

## Resultado

Prevalência de compra de 14,8% no teste. Regressão logística e gradient boosting empatam (AUC 0,755 × 0,754; Brier melhor que a linha de base nos dois):

- Contatar os **10% de maior propensão** captura **28,1% dos compradores**, com precisão de 41,7% e **lift de 2,81** sobre contato aleatório.
- Nos 5% do topo, precisão de 47–48% e lift acima de 3,1.
- Complexidade não comprou ranking: com sinal aproximadamente aditivo, o modelo simples é preferível por explicabilidade, calibração e governança.

A métrica que decide é a do orçamento — precisão/recall/lift na parcela contatável —, não acurácia global.

## Por que reimplementação, e não a pasta original

A pasta compartilhada contém o material do curso PA004: aulas, mentorias, áudios e o repositório-template da Comunidade DS, com “All Rights Reserved” e caminho de outro autor no código. Nada disso é republicável como trabalho próprio, e o dado bruto de 21 MB não tem licença de redistribuição comprovada. O problema foi reconstruído do zero, com simulação rotulada, no padrão dos demais estudos do portfólio. O `.env` da pasta está vazio (0 bytes); nenhum dado pessoal foi encontrado nos arquivos inspecionados.

## Como reproduzir

```bash
pip install -r requirements.txt
python scripts/reproduzir_analise.py
python -m pytest tests/ -q   # requer requirements-dev.txt
```

## Estrutura

```text
notebooks/01-propensao-compra.ipynb narrativa
src/modelo.py                       simulação, modelos e métricas de ranking
scripts/reproduzir_analise.py       um comando regenera tudo
data/simulado.csv                   dado simulado gerado
reports/                            métricas, figura e resumo
modelo/README.md                    ficha do modelo
tests/                              reprodutibilidade e ranking
```

## Limites

Simulação não prova desempenho em carteira real: sem custo de contato, margem por produto, consentimento e base legal (LGPD), deriva temporal, nem viés de seleção de quem já foi contatado historicamente. Propensão prevista não é efeito causal do contato — incremento se mede com holdout experimental. Antes de uso real: validação temporal, calibração, auditoria por subgrupo, regra de exclusão de quem não consentiu e critério econômico de parada.

## Licença

Código e texto: licença MIT (ver `LICENSE`). Dado simulado neste repositório, gerado por `src/modelo.py`.
