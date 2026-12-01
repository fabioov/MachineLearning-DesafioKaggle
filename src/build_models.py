import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("# 03 — Modelos, ajuste e submissões\nDupla: Fabio da Silveira dos Santos (142387) · Rafael Maurina (205380)\n\nTrês famílias distintas sob o **mesmo protocolo** (`StratifiedGroupKFold` agrupado, 5 folds, seed 42, métrica = acurácia):\n1. **Linear** — `LogisticRegression`\n2. **Árvores/ensembles** — `HistGradientBoostingClassifier` (extra: `RandomForestClassifier`)\n3. **Rede neural** — `MLPClassifier`\n\nExtra: ensemble `VotingClassifier` (soft) das três. O ajuste de hiperparâmetros é feito **dentro de cada tentativa** com `GridSearchCV` usando os mesmos folds, **sem olhar o Kaggle**. Isso deixa a validação levemente otimista (seleção e estimativa usam os mesmos folds).")
code("""import sys, time, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings('ignore'); sys.path.insert(0, '..')
from src.common import *
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
sns.set_theme(style='whitegrid'); FIG = Path('../figures'); SUB = Path('../submissions'); SUB.mkdir(exist_ok=True)
train, test = load(); y = train['Transported'].astype(int)
Xtr = engineer(train); Xte = engineer(test); groups = Xtr['Group']
FEATS = ENG_NUM + ENG_CAT
X, XT = Xtr[FEATS], Xte[FEATS]
splits = get_splits(y, groups)
def pipe(model, scale=True): return Pipeline([('p', make_preprocessor(ENG_NUM, ENG_CAT, scale=scale)), ('m', model)])
results, models, oof = {}, {}, {}
def tune(name, base, grid, scale=True):
    t0 = time.time()
    gs = GridSearchCV(pipe(base, scale), grid, cv=splits, scoring='accuracy', n_jobs=-1, refit=False).fit(X, y)
    best = {k.replace('m__',''): v for k, v in gs.best_params_.items()}
    print(f'{name}: melhores hiperparâmetros {best} | CV acc {gs.best_score_:.4f} | busca {time.time()-t0:.0f}s')
    cvr = pd.DataFrame(gs.cv_results_)[['params','mean_test_score','std_test_score']].sort_values('mean_test_score', ascending=False)
    cvr.to_csv(FIG/f'grid_{name.split(":")[0]}.csv', index=False)
    return best""")
md("## Tentativa 1 — Regressão logística (linear)")
code("""b = tune('T1', LogisticRegression(max_iter=5000), {'m__C':[0.01,0.03,0.1,0.3,1,3,10]})
m1 = pipe(LogisticRegression(max_iter=5000, **b)); models['T1: Regressão logística'] = m1
results['T1: Regressão logística'] = evaluate(m1, X, y, splits)""")
md("## Tentativa 2 — Gradient boosting em histogramas (árvores/ensembles)\nExtra (mesma família): Random Forest, para comparar bagging × boosting.")
code("""b = tune('T2', HistGradientBoostingClassifier(random_state=SEED), {'m__learning_rate':[0.03,0.06,0.1],'m__max_depth':[3,5,None],'m__max_leaf_nodes':[15,31],'m__l2_regularization':[0,1.0]}, scale=False)
m2 = pipe(HistGradientBoostingClassifier(random_state=SEED, **b), scale=False); models['T2: HistGradientBoosting'] = m2
results['T2: HistGradientBoosting'] = evaluate(m2, X, y, splits)
b = tune('T2b', RandomForestClassifier(random_state=SEED, n_jobs=-1), {'m__n_estimators':[300],'m__max_depth':[8,12,None],'m__min_samples_leaf':[1,3,5]}, scale=False)
m2b = pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1, **b), scale=False); models['T2b: Random Forest (extra)'] = m2b
results['T2b: Random Forest (extra)'] = evaluate(m2b, X, y, splits)""")
md("## Tentativa 3 — Rede neural (MLP)\n`early_stopping=True` reserva 10% do treino para parada antecipada; o `random_state` é fixo.")
code("""b = tune('T3', MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED), {'m__hidden_layer_sizes':[(32,),(64,),(64,32)],'m__alpha':[1e-4,1e-2,1e-1],'m__learning_rate_init':[1e-3,1e-2]})
m3 = pipe(MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED, **b)); models['T3: MLP'] = m3
results['T3: MLP'] = evaluate(m3, X, y, splits)""")
md("## Tentativa extra — Ensemble (soft voting) de T1 + T2 + T3")
code("""ens = VotingClassifier([('lr', clone(m1)), ('hgb', clone(m2)), ('mlp', clone(m3))], voting='soft')
models['T4: Ensemble (voting)'] = ens
results['T4: Ensemble (voting)'] = evaluate(ens, X, y, splits)""")
md("## Tabela comparativa (validação)")
code("""base = pd.read_csv(FIG/'baselines.csv', index_col=0)
tab = pd.DataFrame({k:{'treino':v['treino'],'validacao_media':v['val_media'],'validacao_dp':v['val_dp'],'tempo_treino_s':v['tempo_s']} for k,v in results.items()})
tab = tab.T; tab.loc['Baseline: classe majoritária'] = [base.loc['Baseline 1: classe majoritária','treino'],base.loc['Baseline 1: classe majoritária','val_media'],base.loc['Baseline 1: classe majoritária','val_dp'],base.loc['Baseline 1: classe majoritária','tempo_s']]
tab = tab.sort_values('validacao_media', ascending=False); tab['ganho_vs_baseline_pp'] = (tab['validacao_media']-tab.loc['Baseline: classe majoritária','validacao_media'])*100
tab.to_csv(FIG/'tabela2_comparacao_validacao.csv'); tab.round(4)""")
code("""fig, axes = plt.subplots(1,2, figsize=(13,4))
names = [n for n in results]; vals = [results[n]['folds'] for n in names]
axes[0].boxplot(vals, tick_labels=[n.split(':')[0] for n in names]); axes[0].set_ylabel('acurácia na validação (fold)'); axes[0].set_title('Variabilidade entre folds')
tt = tab.drop('Baseline: classe majoritária'); axes[1].bar(range(len(tt)), tt['validacao_media'], yerr=tt['validacao_dp'], capsize=4, label='validação')
axes[1].scatter(range(len(tt)), tt['treino'], color='r', zorder=3, label='treino'); axes[1].set_xticks(range(len(tt))); axes[1].set_xticklabels([n.split(':')[0] for n in tt.index])
axes[1].set_ylim(0.7,0.9); axes[1].set_ylabel('acurácia'); axes[1].set_title('Treino × validação'); axes[1].legend()
plt.tight_layout(); plt.savefig(FIG/'comparacao_modelos.png', dpi=150); plt.show()""")
md("## Análises mínimas por tipo de modelo\nMatriz de confusão e métricas por classe (predições fora-da-dobra), importância de atributos (árvores) e curvas por época (rede neural).")
code("""fig, axes = plt.subplots(1,4, figsize=(18,4))
for a,n in zip(axes, ['T1: Regressão logística','T2: HistGradientBoosting','T3: MLP','T4: Ensemble (voting)']):
    pr, pb = oof_predict(models[n], X, y, splits); oof[n] = (pr, pb)
    ConfusionMatrixDisplay(confusion_matrix(y, pr), display_labels=['False','True']).plot(ax=a, colorbar=False); a.set_title(n.split(':')[0])
plt.tight_layout(); plt.savefig(FIG/'matrizes_confusao.png', dpi=150); plt.show()
for n,(pr,pb) in oof.items():
    print('=====', n); print(classification_report(y, pr, target_names=['False','True'], digits=4))""")
code("""from sklearn.inspection import permutation_importance
i_tr, i_va = splits[0]
m = clone(models['T2: HistGradientBoosting']).fit(X.iloc[i_tr], y.iloc[i_tr])
pi = permutation_importance(m, X.iloc[i_va], y.iloc[i_va], n_repeats=10, random_state=SEED, scoring='accuracy')
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values()
fig, ax = plt.subplots(figsize=(7,5)); imp.plot.barh(ax=ax); ax.set_xlabel('queda de acurácia ao permutar (fold 0, validação)'); ax.set_title('Importância por permutação — HistGradientBoosting')
plt.tight_layout(); plt.savefig(FIG/'importancia_hgb.png', dpi=150); plt.show(); imp.sort_values(ascending=False).round(4).head(8)""")
code("""m = clone(models['T3: MLP']).fit(X.iloc[i_tr], y.iloc[i_tr]); mlp = m.named_steps['m']
fig, axes = plt.subplots(1,2, figsize=(11,3.8))
axes[0].plot(mlp.loss_curve_, label='perda (treino)'); axes[0].set_xlabel('época'); axes[0].set_ylabel('log loss (menor = melhor)'); axes[0].legend(); axes[0].set_title('MLP: perda por época')
axes[1].plot(mlp.validation_scores_, label='acurácia (validação interna 10%)'); axes[1].set_xlabel('época'); axes[1].set_ylabel('acurácia (maior = melhor)'); axes[1].legend(); axes[1].set_title('MLP: acurácia por época')
plt.tight_layout(); plt.savefig(FIG/'mlp_curvas.png', dpi=150); plt.show(); print('épocas até parar:', mlp.n_iter_, '| observação: o MLP não registra perda de validação por época, só acurácia na validação interna')""")
md("## Submissões\nCada técnica é ajustada em **todo o treino** e prevê o teste. Os CSVs seguem o formato de `sample_submission.csv`.")
code("""sample = pd.read_csv('../data/sample_submission.csv'); fit_t = {}
files = {'T1: Regressão logística':'sub_T1_logreg.csv','T2: HistGradientBoosting':'sub_T2_hgb.csv','T2b: Random Forest (extra)':'sub_T2b_rf.csv','T3: MLP':'sub_T3_mlp.csv','T4: Ensemble (voting)':'sub_T4_ensemble.csv'}
preds = {}
for n, f in files.items():
    t0 = time.time(); m = clone(models[n]).fit(X, y); fit_t[n] = time.time()-t0
    p = m.predict(XT).astype(bool); preds[n] = p
    out = pd.DataFrame({'PassengerId': test['PassengerId'], 'Transported': p}); out.to_csv(SUB/f, index=False)
    assert list(out.columns)==list(sample.columns) and len(out)==len(sample) and (out.PassengerId==sample.PassengerId).all()
    print(f'{f}: {len(out)} linhas | % True previsto = {p.mean():.3f} | fit completo {fit_t[n]:.1f}s')
pd.Series(fit_t).to_csv(FIG/'tempo_fit_completo.csv')""")
code("""# Concordância entre as submissões (técnicas realmente diferentes devem divergir em algumas linhas)
ks = list(preds); print(pd.DataFrame([[ (preds[a]==preds[b]).mean() for b in ks] for a in ks], index=[k.split(':')[0] for k in ks], columns=[k.split(':')[0] for k in ks]).round(3))""")
nb['cells'] = C; nbf.write(nb, 'notebooks/03_modelos.ipynb')
