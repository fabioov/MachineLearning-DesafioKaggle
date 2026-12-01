import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("# 01 — Análise Exploratória (EDA) · Spaceship Titanic\nDupla: Fabio da Silveira dos Santos (142387) · Rafael Maurina (205380)\n\nMétrica oficial: **acurácia**. Alvo: `Transported` (classificação binária).\nEsta etapa só **explora** o treino; nenhuma transformação é ajustada aqui.")
code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
SEED = 42
np.random.seed(SEED)
sns.set_theme(style='whitegrid')
ROOT = Path('..')
FIG = ROOT/'figures'; FIG.mkdir(exist_ok=True)
train = pd.read_csv(ROOT/'data/train.csv'); test = pd.read_csv(ROOT/'data/test.csv')
print('treino', train.shape, '| teste', test.shape)
print('colunas só no treino:', set(train.columns)-set(test.columns))""")
md("## 1. Visão geral e dicionário de atributos")
code("""desc = {'PassengerId':'id do passageiro, formato gggg_pp (grupo_posição)','HomePlanet':'planeta de origem','CryoSleep':'em animação suspensa durante a viagem',
'Cabin':'cabine deck/num/lado (P=bombordo, S=estibordo)','Destination':'destino','Age':'idade','VIP':'serviço VIP','RoomService':'gasto room service',
'FoodCourt':'gasto praça de alimentação','ShoppingMall':'gasto shopping','Spa':'gasto spa','VRDeck':'gasto deck VR','Name':'nome','Transported':'ALVO: foi transportado para outra dimensão'}
tab = pd.DataFrame({'tipo':train.dtypes.astype(str),'ausentes_%':(train.isna().mean()*100).round(2),'n_unicos':train.nunique(),'descricao':pd.Series(desc)})
tab.to_csv(ROOT/'figures/tabela1_dicionario.csv'); tab""")
md("## 2. Valores ausentes")
code("""miss = pd.DataFrame({'treino_%':train.isna().mean()*100,'teste_%':test.isna().mean()*100}).drop('Transported')
fig, ax = plt.subplots(figsize=(8,4)); miss.plot.bar(ax=ax); ax.set_ylabel('% ausentes'); ax.set_title('Valores ausentes por atributo')
plt.tight_layout(); plt.savefig(FIG/'eda_ausentes.png', dpi=150); plt.show()
print('linhas com pelo menos 1 ausente (treino): %.1f%%' % (train.isna().any(axis=1).mean()*100))""")
md("## 3. Variável-alvo")
code("""print(train.Transported.value_counts(normalize=True).round(4))
fig, ax = plt.subplots(figsize=(4,3)); sns.countplot(x='Transported', data=train, ax=ax); ax.set_title('Distribuição do alvo')
plt.tight_layout(); plt.savefig(FIG/'eda_alvo.png', dpi=150); plt.show()""")
md("## 4. Atributos numéricos")
code("""num = ['Age','RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
print(train[num].describe().round(1).T)
fig, axes = plt.subplots(2,3, figsize=(12,6))
for a,c in zip(axes.ravel(), num):
    sns.histplot(train[c].dropna(), bins=40, ax=a); a.set_title(c)
plt.tight_layout(); plt.savefig(FIG/'eda_numericos.png', dpi=150); plt.show()
spend = ['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
print('\\n%% de zeros nos gastos:'); print(((train[spend]==0).mean()*100).round(1))""")
md("## 5. Atributos categóricos × alvo (taxa de Transported)")
code("""cat = ['HomePlanet','CryoSleep','Destination','VIP']
fig, axes = plt.subplots(1,4, figsize=(16,3.5))
for a,c in zip(axes, cat):
    r = train.groupby(c)['Transported'].mean(); r.plot.bar(ax=a); a.set_title(c); a.set_ylabel('taxa Transported'); a.axhline(train.Transported.mean(), color='r', ls='--')
plt.tight_layout(); plt.savefig(FIG/'eda_categoricos.png', dpi=150); plt.show()
for c in cat: print(train.groupby(c, dropna=False)['Transported'].agg(['mean','count']).round(3), '\\n')""")
md("## 6. Atributos derivados: Cabin e PassengerId")
code("""d = train.copy()
d[['Deck','CabinNum','Side']] = d['Cabin'].str.split('/', expand=True)
d['Group'] = d['PassengerId'].str.split('_').str[0]
d['GroupSize'] = d.groupby('Group')['PassengerId'].transform('count')
d['TotalSpend'] = d[spend].sum(axis=1)
d['Surname'] = d['Name'].str.split().str[-1]
fig, axes = plt.subplots(1,3, figsize=(15,3.5))
d.groupby('Deck')['Transported'].mean().plot.bar(ax=axes[0], title='Taxa por Deck')
d.groupby('Side')['Transported'].mean().plot.bar(ax=axes[1], title='Taxa por Lado')
d.groupby('GroupSize')['Transported'].mean().plot.bar(ax=axes[2], title='Taxa por tamanho do grupo')
plt.tight_layout(); plt.savefig(FIG/'eda_derivados.png', dpi=150); plt.show()
print(d.groupby('Deck')['Transported'].agg(['mean','count']).round(3))
print('\\ngrupos:', d.Group.nunique(), '| passageiros sozinhos: %.1f%%' % ((d.GroupSize==1).mean()*100))
print('cabines únicas:', d.Cabin.nunique(), '| sobrenomes únicos:', d.Surname.nunique())""")
md("## 7. CryoSleep × gastos (relação estrutural)\nQuem está em animação suspensa não pode gastar a bordo. Isso permite imputar gastos ausentes com 0 para esse grupo.")
code("""print('Gasto total médio por CryoSleep:'); print(d.groupby('CryoSleep')['TotalSpend'].agg(['mean','max']).round(1))
cs = d[d.CryoSleep==True]
print('\\nCryoSleep=True com gasto > 0:', (cs[spend].sum(axis=1)>0).sum(), 'de', len(cs))
fig, axes = plt.subplots(1,2, figsize=(11,3.5))
sns.boxplot(x='Transported', y=np.log1p(d.TotalSpend), data=d, ax=axes[0]); axes[0].set_title('log(1+gasto total) × alvo')
sns.histplot(data=d, x='Age', hue='Transported', bins=30, ax=axes[1], element='step'); axes[1].set_title('Idade × alvo')
plt.tight_layout(); plt.savefig(FIG/'eda_gasto_idade.png', dpi=150); plt.show()
print(d.groupby(d.Age.lt(13))['Transported'].mean().round(3).rename({True:'Age<13',False:'Age>=13'}))""")
md("## 8. Correlação dos numéricos e comparação treino × teste")
code("""fig, ax = plt.subplots(figsize=(7,5))
sns.heatmap(d[num+['TotalSpend','GroupSize']].assign(Transported=d.Transported.astype(int)).corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
plt.tight_layout(); plt.savefig(FIG/'eda_correlacao.png', dpi=150); plt.show()
print('Média das numéricas treino vs teste:'); print(pd.DataFrame({'treino':train[num].mean(),'teste':test[num].mean()}).round(1))
print('\\nGrupos compartilhados entre treino e teste:', len(set(train.PassengerId.str[:4]) & set(test.PassengerId.str[:4])))""")
nb['cells'] = C
nbf.write(nb, 'notebooks/01_eda.ipynb')
