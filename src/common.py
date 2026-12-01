"""Funções compartilhadas: engenharia de atributos, pré-processamento e protocolo de avaliação.
Tudo que aprende parâmetros (imputação, escala, codificação) fica em Pipeline e é ajustado
somente no treino de cada fold. As regras determinísticas em `engineer` não usam o alvo."""
import time
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
N_SPLITS = 5
SPEND = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']

# Atributos brutos "como vieram" (baseline sem engenharia)
RAW_NUM = ['Age'] + SPEND
RAW_CAT = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']


def load():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    return pd.read_csv(root / 'data/train.csv'), pd.read_csv(root / 'data/test.csv')


def engineer(df):
    """Regras determinísticas derivadas da EDA (sem ajuste, sem usar o alvo)."""
    d = df.copy()
    d['Group'] = d['PassengerId'].str.split('_').str[0]
    d['GroupSize'] = d.groupby('Group')['PassengerId'].transform('count')
    d[['Deck', 'CabinNum', 'Side']] = d['Cabin'].str.split('/', expand=True)
    d['CabinNum'] = pd.to_numeric(d['CabinNum'], errors='coerce')
    d['Deck'] = d['Deck'].replace('T', 'A')  # achado 4: T tem só 5 linhas
    # Achado 2: CryoSleep=True não gasta; gasto>0 implica CryoSleep=False
    cs = d['CryoSleep'].astype('object')
    spent = d[SPEND].sum(axis=1, skipna=True) > 0
    cs = cs.mask(cs.isna() & spent, False)
    d['CryoSleep'] = cs
    for c in SPEND:
        d.loc[(d['CryoSleep'] == True) & d[c].isna(), c] = 0.0
    # Achado 7: membros de um grupo costumam compartilhar HomePlanet e lado/deck
    for c in ['HomePlanet', 'Deck', 'Side']:
        mode = d.groupby('Group')[c].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        d[c] = d[c].fillna(d['Group'].map(mode))
    d['TotalSpend'] = d[SPEND].sum(axis=1, skipna=True)
    d['NoSpend'] = (d['TotalSpend'] == 0).astype(int)
    d['IsChild'] = (d['Age'] < 13).astype('float').where(d['Age'].notna())  # achado 5
    d['LogTotalSpend'] = np.log1p(d['TotalSpend'])
    for c in SPEND:
        d['log_' + c] = np.log1p(d[c])
    d['IsAlone'] = (d['GroupSize'] == 1).astype(int)
    for c in ['CryoSleep', 'VIP']:
        d[c] = d[c].map({True: 'True', False: 'False'})  # categórico limpo (NaN preservado)
    return d


# Conjunto final: gastos em escala bruta (a ablação em 02_preparacao_validacao mostrou que log1p nos
# gastos piora a regressão logística). As versões log_* continuam disponíveis em `engineer`.
ENG_NUM = ['Age', 'CabinNum', 'GroupSize', 'IsAlone', 'IsChild', 'NoSpend', 'TotalSpend'] + SPEND
LOG_SPEND_NUM = ['Age', 'CabinNum', 'GroupSize', 'IsAlone', 'IsChild', 'NoSpend', 'LogTotalSpend'] + ['log_' + c for c in SPEND]
ENG_CAT = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']


def make_preprocessor(num, cat, scale=True):
    steps = [('imp', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('sc', StandardScaler()))
    return ColumnTransformer([
        ('num', Pipeline(steps), num),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(handle_unknown='ignore'))]), cat)])


def get_splits(y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


def evaluate(model, X, y, splits):
    """Protocolo único: acurácia (métrica oficial) por fold, treino e validação."""
    tr, va, t0 = [], [], time.time()
    for i_tr, i_va in splits:
        m = clone(model).fit(X.iloc[i_tr], y.iloc[i_tr])
        tr.append((m.predict(X.iloc[i_tr]) == y.iloc[i_tr]).mean())
        va.append((m.predict(X.iloc[i_va]) == y.iloc[i_va]).mean())
    return dict(treino=np.mean(tr), val_media=np.mean(va), val_dp=np.std(va), folds=va,
                tempo_s=(time.time() - t0) / len(splits))


def oof_predict(model, X, y, splits):
    """Predições fora-da-dobra (cada linha prevista por um modelo que não a viu)."""
    pred = np.zeros(len(y), dtype=int); proba = np.zeros(len(y))
    for i_tr, i_va in splits:
        m = clone(model).fit(X.iloc[i_tr], y.iloc[i_tr])
        proba[i_va] = m.predict_proba(X.iloc[i_va])[:, 1]
        pred[i_va] = m.predict(X.iloc[i_va])
    return pred, proba
