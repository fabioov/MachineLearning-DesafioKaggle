import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("# 02 — Preparação, protocolo de validação e baseline\nDupla: Fabio da Silveira dos Santos (142387) · Rafael Maurina (205380)\n\nDefine o **protocolo único** usado em todas as técnicas e mede os baselines.")
code("""import sys, numpy as np, pandas as pd
sys.path.insert(0, '..')
from src.common import *
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
train, test = load()
y = train['Transported'].astype(int)
raw = train.copy()
raw['PassengerId_group'] = raw['PassengerId'].str.split('_').str[0]
groups = raw['PassengerId_group']
for c in ['CryoSleep','VIP']: raw[c] = raw[c].map({True:'True', False:'False'})
splits = get_splits(y, groups)
print('folds:', len(splits), '| seed', SEED)
for k,(a,b) in enumerate(splits):
    assert not set(groups.iloc[a]) & set(groups.iloc[b]), 'grupo vazou entre treino e validação'
    print(f'fold {k}: treino={len(a)} val={len(b)} | %True val={y.iloc[b].mean():.3f}')
print('OK: nenhum grupo aparece em treino e validação ao mesmo tempo')""")
md("## Protocolo\n- `StratifiedGroupKFold` (5 folds, `shuffle=True`, `random_state=42`), agrupando por grupo do `PassengerId` e estratificando pelo alvo.\n- Métrica oficial: **acurácia**. Reportamos treino e validação (média ± dp dos folds) e tempo médio de treino por fold.\n- Imputação, escala e codificação dentro de `Pipeline`, ajustadas só no treino de cada fold.")
md("## Baselines\n1. Classe majoritária.\n2. Regressão logística **sem engenharia** (atributos brutos, só imputação/escala/one-hot).\n3. Regressão logística **com engenharia** (atributos da EDA) — mostra o ganho da preparação.")
code("""eng = engineer(train)
rows = {}
rows['Baseline 1: classe majoritária'] = evaluate(Pipeline([('m', DummyClassifier(strategy='most_frequent'))]), raw[RAW_NUM], y, splits)
pre_raw = make_preprocessor(RAW_NUM, RAW_CAT)
rows['Baseline 2: LogReg, atributos brutos'] = evaluate(Pipeline([('p', pre_raw), ('m', LogisticRegression(max_iter=2000))]), raw[RAW_NUM+RAW_CAT], y, splits)
pre_eng = make_preprocessor(ENG_NUM, ENG_CAT)
rows['Baseline 3: LogReg, com engenharia'] = evaluate(Pipeline([('p', pre_eng), ('m', LogisticRegression(max_iter=2000))]), eng[ENG_NUM+ENG_CAT], y, splits)
res = pd.DataFrame(rows).T[['treino','val_media','val_dp','tempo_s']]
res.to_csv('../figures/baselines.csv'); res.round(4)""")
md("## Ablação: o que da engenharia ajuda a regressão logística?\nA EDA sugeria `log1p` nos gastos (cauda pesada). Testamos a hipótese em vez de assumi-la. Atenção: a ablação usa a própria validação cruzada, então a escolha é feita **sem** olhar o ranking do Kaggle, mas a estimativa final de validação fica levemente otimista.")
code("""def run(num, cat):
    return evaluate(Pipeline([('p', make_preprocessor(num, cat)), ('m', LogisticRegression(max_iter=3000))]), eng[num+cat], y, splits)
abl = {'brutos (sem engenharia)': evaluate(Pipeline([('p', pre_raw), ('m', LogisticRegression(max_iter=3000))]), raw[RAW_NUM+RAW_CAT], y, splits),
       'engenharia + gastos em log1p': run(LOG_SPEND_NUM, ENG_CAT),
       'engenharia + gastos brutos (FINAL)': run(ENG_NUM, ENG_CAT)}
abl = pd.DataFrame(abl).T[['treino','val_media','val_dp']]; abl.to_csv('../figures/ablacao_logreg.csv'); abl.round(4)""")
md("**Leitura:** `log1p` nos gastos piora o modelo linear; mantemos gastos brutos (padronizados) + `TotalSpend`, `NoSpend` e as categóricas derivadas (Deck, Side, etc.). Árvores não são afetadas por transformação monotônica.")
md("## Conferências\nVerifica se a engenharia não usa o alvo e se o teste recebe o mesmo tratamento.")
code("""print('alvo fora das features:', 'Transported' not in ENG_NUM+ENG_CAT)
print('PassengerId/Name/Cabin brutos fora das features:', not {'PassengerId','Name','Cabin'} & set(ENG_NUM+ENG_CAT))
e_te = engineer(test)
print('colunas de modelagem iguais em treino/teste:', set(ENG_NUM+ENG_CAT) <= set(e_te.columns))
print('ausentes restantes após regras determinísticas (treino, %):'); print((eng[ENG_NUM+ENG_CAT].isna().mean()*100).round(2)[lambda s: s>0])""")
nb['cells'] = C; nbf.write(nb, 'notebooks/02_preparacao_validacao.ipynb')
