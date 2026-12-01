# Desafio Kaggle — Spaceship Titanic (Machine Learning, UPF)

Dupla: Fabio da Silveira dos Santos (142387) · Rafael de Almeida Maurina (205380)
Desafio: https://www.kaggle.com/competitions/spaceship-titanic · Métrica oficial: **acurácia** · Alvo: `Transported`

## Dados (não incluídos)
Baixe `train.csv`, `test.csv` e `sample_submission.csv` em https://www.kaggle.com/competitions/spaceship-titanic/data
(é preciso conta no Kaggle e aceitar as regras) e coloque em `data/`.

## Ambiente
Python 3.14 (testado em macOS). Versões em `requirements.txt`.
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Não são necessários GPU nem XGBoost/LightGBM; tudo roda em CPU em poucos minutos.

## Ordem de execução
Execute os notebooks de `notebooks/` na ordem (a partir dessa pasta, com `jupyter nbconvert --to notebook --execute --inplace <nb>` ou pelo Jupyter):

| # | Notebook | O que faz | Saídas |
|---|---|---|---|
| 1 | `01_eda.ipynb` | Análise exploratória | `figures/eda_*.png`, `tabela1_dicionario.csv` |
| 2 | `02_preparacao_validacao.ipynb` | Protocolo de validação, baselines e ablação da engenharia | `figures/baselines.csv`, `ablacao_logreg.csv` |
| 3 | `03_modelos.ipynb` | Ajuste de hiperparâmetros, 3 técnicas + extras, figuras, CSVs de submissão | `submissions/*.csv`, `figures/*` |
| 4 | `04_comparacao_final.ipynb` | Tabela e gráfico finais treino × validação × Kaggle | `figures/tabela2_final.csv`, `comparacao_final.png` |

**Passo manual entre o 3 e o 4:** envie os CSVs de `submissions/` ao Kaggle e registre as pontuações públicas em `figures/kaggle_scores.csv` (já preenchido com as nossas, de 05/11/2026). O notebook 4 não consulta o Kaggle.

## Estrutura
- `src/common.py`: engenharia de atributos, pré-processamento (`Pipeline`), protocolo de validação e funções de avaliação.
- `src/build_*.py`: scripts que geram os notebooks (`python src/build_eda.py`, etc., a partir da raiz).
- `data/`, `figures/`, `submissions/`, `relatorio/`.

## Protocolo (resumo)
`StratifiedGroupKFold` com 5 folds, `shuffle=True`, `random_state=42`, agrupando pelo grupo do `PassengerId` (nenhum grupo do teste aparece no treino) e estratificando pelo alvo. Imputação, escala e codificação dentro de `Pipeline`, ajustadas só no treino de cada fold. Hiperparâmetros escolhidos por `GridSearchCV` nos mesmos folds, sem usar a pontuação do Kaggle.

## Técnicas
1. T1 `LogisticRegression` (linear) · 2. T2 `HistGradientBoostingClassifier` (árvores/boosting) · 3. T3 `MLPClassifier` (rede neural)
Extras: T2b `RandomForestClassifier`, T4 `VotingClassifier` (soft) de T1+T2+T3.

## Autoria e fontes
Nenhum código de terceiros foi copiado. Uso de IA generativa declarado no Apêndice C do relatório.
