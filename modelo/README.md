# Ficha do modelo — propensão de compra (simulado)

- **Finalidade:** ordenar clientes por propensão de compra para priorizar contato comercial com orçamento limitado. Não decide preço, elegibilidade nem concessão.
- **Dado:** simulado e rotulado, 50.000 clientes gerados por semente, processo gerador conhecido e documentado em `src/modelo.py`. Nenhum dado real ou pessoal.
- **Modelos comparados:** regressão logística padronizada e gradient boosting; desempenho equivalente no teste (AUC ≈ 0,755), preferência pelo modelo simples.
- **Métricas de decisão:** precisão, recall e lift nas parcelas contatáveis (5%, 10%, 20%), com AUC, PR-AUC e Brier como apoio.
- **Limites:** sem custo/margem, consentimento, deriva ou seleção histórica; propensão não é efeito causal do contato.
- **Antes de uso real:** validação temporal, calibração, auditoria por subgrupo, exclusão por consentimento (LGPD), holdout para incremento e monitoramento de deriva com critério de aposentadoria.
