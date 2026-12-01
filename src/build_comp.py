import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("# 04 — Comparação final: treino × validação × Kaggle\nDupla: Fabio da Silveira dos Santos (142387) · Rafael Maurina (205380)\n\nJunta `figures/tabela2_comparacao_validacao.csv` (gerada em 03) com as pontuações reais em `figures/kaggle_scores.csv` (registradas manualmente a partir do Kaggle). Não treina nada.")
code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
sns.set_theme(style='whitegrid'); FIG = Path('../figures')
val = pd.read_csv(FIG/'tabela2_comparacao_validacao.csv', index_col=0)
kg = pd.read_csv(FIG/'kaggle_scores.csv', index_col=0)
t2 = val.join(kg[['arquivo','kaggle_publico']])
t2['dif_val_menos_kaggle_pp'] = (t2['validacao_media']-t2['kaggle_publico'])*100
t2['dif_treino_menos_val_pp'] = (t2['treino']-t2['validacao_media'])*100
t2['data_submissao'] = np.where(t2['kaggle_publico'].notna(), '2026-11-05', '')
order = ['Baseline: classe majoritária','T1: Regressão logística','T2: HistGradientBoosting','T2b: Random Forest (extra)','T3: MLP','T4: Ensemble (voting)']
t2 = t2.loc[order]; t2.to_csv(FIG/'tabela2_final.csv'); t2.round(4)""")
code("""d = t2.drop('Baseline: classe majoritária'); x = np.arange(len(d)); w = 0.26
fig, ax = plt.subplots(figsize=(11,4.5))
ax.bar(x-w, d['treino'], w, label='Treino (média dos folds)'); ax.bar(x, d['validacao_media'], w, yerr=d['validacao_dp'], capsize=3, label='Validação (média ± dp)'); ax.bar(x+w, d['kaggle_publico'], w, label='Kaggle público')
ax.axhline(t2.loc['Baseline: classe majoritária','validacao_media'], color='gray', ls='--', label='Baseline (classe majoritária)')
ax.set_xticks(x); ax.set_xticklabels([n.split(':')[0]+'\\n'+n.split(': ')[1] for n in d.index], fontsize=8); ax.set_ylim(0.70, 0.90); ax.set_ylabel('acurácia (maior = melhor)')
ax.set_title('Acurácia por técnica: treino × validação × Kaggle'); ax.legend(fontsize=8, loc='upper left')
plt.tight_layout(); plt.savefig(FIG/'comparacao_final.png', dpi=150); plt.show()""")
md("## Sensibilidade a hiperparâmetros (a partir dos grids reais)")
code("""rows = {}
for k, f in {'T1':'grid_T1.csv','T2':'grid_T2.csv','T2b':'grid_T2b.csv','T3':'grid_T3.csv'}.items():
    g = pd.read_csv(FIG/f); s = g['mean_test_score']
    rows[k] = {'n_configs':len(g),'melhor':s.max(),'pior':s.min(),'amplitude_pp':(s.max()-s.min())*100,'mediana':s.median()}
sens = pd.DataFrame(rows).T; sens.to_csv(FIG/'sensibilidade_hiperparametros.csv'); sens.round(4)""")
code("""# diferença entre técnicas frente ao ruído: erro padrão da acurácia no teste do Kaggle (n=4277)
n = 4277
for k in kg.index:
    p = kg.loc[k,'kaggle_publico']; print(f"{k:32s} {p:.5f} ± {np.sqrt(p*(1-p)/n):.4f} (erro-padrão binomial)")
print('\\nacertos a mais do melhor sobre o 2º no Kaggle:', round((kg.kaggle_publico.sort_values().iloc[-1]-kg.kaggle_publico.sort_values().iloc[-2])*n), 'passageiros')""")
nb['cells'] = C; nbf.write(nb, 'notebooks/04_comparacao_final.ipynb')
