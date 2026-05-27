# alzheimer_final
# alzheimer_pipeline.py
# Author: Amir Mahdi Taghizadeh
 

# imports

import os
import pandas as pd
import scanpy as sc
import io
import numpy as np
import random
import gseapy as gp

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve, auc
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn2

# step 0: directories

base_dir = r'C:\Users\Asus\Desktop\projects\alzheimer_final'
raw_dir = os.path.join(base_dir, 'data', 'raw')
processed_dir = os.path.join(base_dir, 'data', 'processed')
figures_dir = os.path.join(base_dir, 'figures')
results_dir = os.path.join(base_dir, 'results')


# step 1: loading files

df_path = os.path.join(raw_dir, 'GSE5281_series_matrix.txt')
df = pd.read_csv(df_path, comment='!', index_col=0, sep='\t')
df = df.dropna().drop_duplicates()

print('Done With loading files. ')


# step 2: metadata

import re
meta_lines = []
with open(df_path , 'r') as f:
    for line in f: 
        if line.startswith('!Sample_characteristics_ch1'):
            meta_lines.append(line.strip('\n'))
disease_lines = [l for l in meta_lines if 'disease state' in l][0]
statuses = re.findall('"(.*?)"', disease_lines)
disease_labels = [
    'AD' if "alzheimer's disease" in s.lower()
    else 'Control'
    for s in statuses
]

print('Done with metadata. ')


# step 3: AnnData and deg

adata = sc.AnnData(df.T)
adata.obs['disease state'] = disease_labels
adata.var_names_make_unique()
adata.obs_names_make_unique()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()
adata.write(os.path.join(processed_dir, 'initial_anndata.h5ad'))

sc.tl.rank_genes_groups(adata, groupby='disease state', method='t-test')
deg = sc.get.rank_genes_groups_df(adata, group='AD')
deg_sig = deg[(abs(deg['logfoldchanges']) > 1) & (deg['pvals_adj'] < 0.05)]
deg_sig = deg_sig.rename(columns={
    'names':'Gene', 'scores':'Scores',
     'logfoldchanges':'Log2FC', 'pvals_adj':'Pval_adj', 'pvals':'Pval' })

deg.to_csv(os.path.join(results_dir, 'all_degs.csv'), index=False)
deg_sig.to_csv(os.path.join(results_dir, 'significant_degs.csv'), index=False)

print('Done wiht AnnData and deg. ')

# step 4: annotation

annot_path = os.path.join(raw_dir, 'GPL570.annot')
tables_lines = []
with open(annot_path, 'r', encoding='utf-8', errors='ignore') as f:
    for lines in f:
        split_lines = lines.strip().split('\t')
        if len(split_lines) > 1:
            tables_lines.append(split_lines)

header = tables_lines[0]
data = tables_lines[1:]
annot_df = pd.DataFrame(data, columns=header)

prob_col = [c for c in annot_df.columns if 'id' in c.lower()][0]
gene_col = [c for c in annot_df.columns if 'gene symbol' in c.lower()][0]

annot_df = annot_df[[prob_col, gene_col]].rename(columns={prob_col:'ID', gene_col:'Gene Symbol'})
annot_df = annot_df[(annot_df['Gene Symbol'].notna()) & (annot_df['Gene Symbol'] != '')]

annot_deg_sig = pd.merge(deg_sig, annot_df, left_on='Gene',
                        right_on='ID', how='inner')
annot_deg_sig = annot_deg_sig.drop(columns=['Gene', 'ID'])
cols = ['Gene Symbol'] + [c for c in annot_deg_sig.columns if c != 'Gene Symbol']
annot_deg_sig = annot_deg_sig[cols]
annot_deg_sig.to_csv(os.path.join(results_dir, 'significant_degs_annotated.csv'), index=False)

print('Done with annotation. ')


# step 5: annotation for ML

expr_df = pd.read_csv(df_path, sep='\t',comment='!', header=0, dtype=str)
expr_df = expr_df.rename(columns={expr_df.columns[0]:'ID'})
expr_df['ID'] = expr_df['ID'].str.strip()

with open(annot_path, 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()
for i, line in enumerate(lines):
    if line.startswith('!platform_table_begin'):
        tabel_start = i+1
        break
tabel_str = ''.join(lines[tabel_start:])
annot = pd.read_csv(io.StringIO(tabel_str), sep='\t', dtype=str)

annot['ID'] = annot['ID'].str.strip()
annot['Gene symbol'] = annot['Gene symbol'].str.strip()
annot = annot[(annot['Gene symbol'].notna()) & (annot['Gene symbol'] != '')]
merged_expr = pd.merge(expr_df, annot[['ID', 'Gene symbol']], on='ID', how='inner')
sample_cols = merged_expr.columns.difference(['ID', 'Gene symbol'])
merged_expr[sample_cols] = merged_expr[sample_cols].apply(
    pd.to_numeric, errors='coerce')

merged_expr = merged_expr.groupby('Gene symbol')[sample_cols].mean()

print('Done with annotation for ML. ')


# step 6: new AnnData for ML

adata_ad = sc.AnnData(merged_expr.T)
adata_ad.obs['disease state'] = disease_labels
adata_ad.var_names_make_unique()
sc.pp.normalize_total(adata_ad, target_sum=1e4)
sc.pp.log1p(adata_ad)

adata_al = adata_ad[adata_ad.obs['disease state'].isin(['AD' , 'Control'])].copy()
annot_deg_sig['Gene Symbol'] = annot_deg_sig['Gene Symbol'].astype(str)
annot_deg_sig_exploded = annot_deg_sig.assign(
    Gene=annot_deg_sig['Gene Symbol'].str.split('///')).explode('Gene')
annot_deg_sig_exploded['Gene Symbol'] = annot_deg_sig_exploded['Gene Symbol'].str.strip()
annot_deg_sig_exploded = annot_deg_sig_exploded.reset_index(drop=True)
annot_deg_sig_unique = annot_deg_sig_exploded.loc[
    annot_deg_sig_exploded.groupby('Gene')['Pval_adj'].idxmin()
].reset_index(drop=True)
intersted_genes = annot_deg_sig_unique['Gene'].tolist()
genes_in_adata = [g for g in intersted_genes if g in adata_al.var_names]

adata_selected = adata_al[:, genes_in_adata].copy()
adata_selected.write(os.path.join(processed_dir, 'final_anndata.h5ad'))

print('Done with new AnnData for ML. ')


# step 7: ML

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
adata_selected = adata_selected[:, sorted(adata_selected.var_names)]

X = adata_selected.X
y = adata_selected.obs['disease state'].map({'AD':0, 'Control':1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)

rf = RandomForestClassifier(
    n_estimators=500,
    random_state=SEED,
    n_jobs=1,
    max_features='sqrt',
    bootstrap=True,

)

rf.fit(X_train, y_train)
rf_y_pred = rf.predict(X_test)
rf_y_proba = rf.predict_proba(X_test)[:, 1]
rf_class_report = classification_report(y_test, rf_y_pred)
rf_confusion_matrix = confusion_matrix(y_test, rf_y_pred)
rf_roc_auc = roc_auc_score(y_test, rf_y_proba)


lr = LogisticRegression(
    penalty='l2',
    random_state=SEED,
    max_iter=5000,
    C=0.1,
    solver='lbfgs'
    
)
lr.fit(X_train, y_train)
lr_y_pred = lr.predict(X_test)
lr_y_proba = rf.predict_proba(X_test)[:, 1]
lr_class_report = classification_report(y_test, lr_y_pred)
lr_confusion_matrix = confusion_matrix(y_test, lr_y_pred)
lr_roc_auc = roc_auc_score(y_test, lr_y_proba)

models_performance = os.path.join(results_dir, 'models_performance.csv')
with open(models_performance, 'w') as f:
    f.write("\n" + "="*60 + "\n")
    f.write("Random Forest\n")
    f.write("="*60 + "\n")
    f.write(f"Test ROC-AUC: {rf_roc_auc:.3f}\n\n")
    f.write(f'Classification Report:\n{rf_class_report}\n\n')
    f.write(f'Confusion Matrix:\n{rf_confusion_matrix}\n\n')

    f.write("\n" + "="*60 + "\n")
    f.write("Logistic Regression\n")
    f.write("="*60 + "\n")
    f.write(f"Test ROC-AUC: {lr_roc_auc:.3f}\n\n")
    f.write(f'Classification Report:\n{lr_class_report}\n\n')
    f.write(f'Confusion Matrix:\n{lr_confusion_matrix}\n\n')



feature_importance_rf = pd.DataFrame(
    { 'Gene': adata_selected.var_names,
     'importance': rf.feature_importances_
    }
    
).sort_values('importance', ascending=False, kind='mergesort')
coef_lr = lr.coef_[0]
lr_importance = np.abs(coef_lr)

feature_importance_lr = pd.DataFrame(
    { 'Gene': adata_selected.var_names,
     'importance': lr_importance
    }
    
).sort_values('importance', ascending=False, kind='mergesort')

feature_importance_rf.to_csv(
    os.path.join(results_dir, 'rf_feature_importance.csv'),
    index=False
)
feature_importance_lr.to_csv(
    os.path.join(results_dir, 'lr_feature_importance.csv'),
    index=False
)

rf_top50 = feature_importance_rf.head(50)
lr_top50 = feature_importance_lr.head(50)

overlap = sorted(
    set(rf_top50['Gene']).intersection(set(lr_top50['Gene']))
)
overlap_df = pd.DataFrame(overlap, columns=['Gene'])
overlap_df.to_csv(
    os.path.join(results_dir, 'model_genes_overlap.csv'),
    index=False
)

overlap_genes = overlap_df['Gene'].tolist()
deg_check = annot_deg_sig_unique[annot_deg_sig_unique['Gene'].isin(overlap_genes)]
deg_check.to_csv(os.path.join(results_dir, 'models_overlapping_genes_expression_info.csv'), index=False)

print('Done with ML. ')


# step 8: pahtaway enrichment of final genes

path_directory = os.path.join(results_dir, 'final_overlap_pathaway_enrichment')
os.makedirs(path_directory, exist_ok=True)

enrichr_libs = [
    "GO_Biological_Process_2021",
    "KEGG_2021_Human",
    'Reactome_2022'
]
    
for l in enrichr_libs:
    gp.enrichr(
        gene_list=overlap_genes,
        gene_sets=l,
        outdir=path_directory,
        no_plot=True,
        cutoff=0.05
    )

print('Done with pathaway enrichment. ')


# step 9: final ML

X_final = adata_selected[:, overlap_genes].X
y_final = adata_selected.obs['disease state'].map({'AD':0, 'Control':1})
final_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42

)
final_model.fit(X_final, y_final)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cross_val_score = cross_val_score(final_model, X_final, y_final, cv=10, scoring='roc_auc')

cross_validation_final = os.path.join(results_dir, 'cv_final_model.csv')

with open(cross_validation_final, 'w') as f:
    f.write('\nFinal Model ROC-AUC: \n')
    f.write(f'\n{cross_val_score.mean(): .3f}, ± {cross_val_score.std(): .3f}\n')

print('Done with final ML. ')


# step 10: visualization

## pca-umap
adata.X = adata.raw.X.copy()
adata.obs['disease state'] = adata.obs['disease state'].astype('category')
adata.uns['disease state_colors'] = ['red', 'blue']

sc.pp.calculate_qc_metrics(adata, inplace=True)
sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata, n_comps=40, svd_solver='arpack')
plt.figure(figsize=(6,5))
sc.pl.pca(adata, color='total_counts', show=False)
plt.savefig(os.path.join(figures_dir, 'pca.png'), dpi=300, bbox_inches='tight')
plt.close()

sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
sc.tl.umap(adata)
plt.figure(figsize=(6,5))
sc.pl.umap(adata, color='disease state', show=False)
plt.savefig(os.path.join(figures_dir, 'umap.png'), dpi=300, bbox_inches='tight')
plt.close()

## volcano-plot
plt.figure(figsize=(6,5))
sns.scatterplot(
    deg,
    x=deg['logfoldchanges'],
    y=-np.log10(deg['pvals']),
    hue=deg['pvals_adj'] < 0.05,
    palette={True: 'red', False: 'gray'},
    alpha=0.7
)
plt.axvline(0, color='black', lw=1)
plt.xlabel('Log2 Fold Changes of all DEGs (AD vs Control)')
plt.ylabel('-Log10(pvals) of all DEGs')
plt.title('Wich DEGs are significant base on adj_pvals?')
plt.savefig(os.path.join(figures_dir, 'volcano.png'), dpi=300, bbox_inches='tight')
plt.close()

## confusion heatmap
plt.figure(figsize=(6,5))
sns.heatmap(
    rf_confusion_matrix,
    annot=True,
    fmt='d', cmap='Blues',
    xticklabels=['AD', 'Control'],
    yticklabels=['AD', 'Control']
)
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('How RF model performed based on Confusion matrix?')
plt.savefig(os.path.join(figures_dir, 'rf_confusion.png'), dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6,5))
sns.heatmap(
    lr_confusion_matrix,
    annot=True,
    fmt='d', cmap='Blues',
    xticklabels=['AD', 'Control'],
    yticklabels=['AD', 'Control']
)
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('How LR model performed based on Confusion matrix?')
plt.savefig(os.path.join(figures_dir, 'lr_confusion.png'), dpi=300, bbox_inches='tight')
plt.close()

## feature importance
plt.figure(figsize=(6,5))
rf_top20 = feature_importance_rf.head(20).sort_values('importance')
plt.barh(
    rf_top20['Gene'],
    rf_top20['importance']
)
plt.xlabel('Feature Importance')
plt.ylabel('Features (Genes)')
plt.title('What are the Top Features across RF?')
plt.savefig(os.path.join(figures_dir, 'rf_feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6,5))
lr_top20 = feature_importance_lr.head(20).sort_values('importance')
plt.barh(
    lr_top20['Gene'],
    lr_top20['importance']
)
plt.xlabel('Feature Importance (Absolute Coefficient)')
plt.ylabel('Features (Genes)')
plt.title('What are the Top Features across LR?')
plt.savefig(os.path.join(figures_dir, 'lr_feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()

## venn-diagram
rf_top50_genes = set(rf_top50['Gene'])
lr_top50_genes = set(lr_top50['Gene'])
plt.figure(figsize=(6,5))
venn = venn2(
    [rf_top50_genes, lr_top50_genes], set_labels=['RF Top 50 Genes','LR Top 50 Genes']
)
plt.figtext(0.5, -0.1,
    'Overlapping Genes: BCL6, CEBPB, EDF1, GAS2L1, HSD17B7, MALAT1, NUCKS1, SASH1, SLC35E1',
          ha='center', va='center', wrap=True )
plt.title('Wich Genes are at the Top50s across RF & LR simultaniously?')
plt.savefig(os.path.join(figures_dir, 'venn_diagram.png'), dpi=300, bbox_inches='tight')
plt.close()

## roc-auc
aucs= []
tprs= []
mean_fpr = np.linspace(0,1,100)
for train_idx, test_idx, in cv.split(X_final, y_final):
    X_train, X_test = X_final[train_idx], X_final[test_idx]
    y_train, y_test= y_final.iloc[train_idx], y_final.iloc[test_idx]

    model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42
    )
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    tprs.append(np.interp(mean_fpr, fpr, tpr))
    tprs[-1][0] = 0.0

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
std_tpr = np.std(tprs, axis=0)
mean_auc = auc(mean_fpr, mean_tpr)
std_auc = np.std(aucs, axis=0)

plt.figure(figsize=(6,5))
plt.plot(
    mean_fpr,
    mean_tpr,
    color='blue',
    label=f'Mean ROC (AUC: {mean_auc:.3f} ± {std_auc:.3f})',
    lw=2
)

plt.fill_between(
    mean_fpr,
    np.maximum(mean_tpr - 1.96 * std_tpr, 0),
    np.minimum(mean_tpr + 1.96 * std_tpr, 1),
    color='blue',
    alpha=0.2,
    label = '95% CI'
)

plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive')
plt.ylabel('True Positive')
plt.legend(loc='lower right')
plt.title('How well XGB (Final Model) performed based on CV ROC-AUC?')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'final_roc_auc.png'), dpi=300, bbox_inches='tight')
plt.close()

## pathway enrichment
for l in enrichr_libs:
    file_name = f'{l}.human.enrichr.reports.txt'
    file_path = os.path.join(path_directory, file_name)

    path_df = pd.read_csv(file_path, sep='\t', encoding='utf-8')
    keep_cols = [c for c in ['Term', 'Adjusted P-value', 'Overlap', 'P-value', 'Combined Score'] if c in path_df.columns]
    path_df = path_df[keep_cols].sort_values(by=keep_cols[1]).head(50)

    out_file = os.path.join(path_directory, f"top50_{l}_enrichment.csv")
    path_df.to_csv(out_file, index=False)
    

libraries = [
    "GO_Biological_Process_2021",
    "KEGG_2021_Human",
    'Reactome_2022'
]
for li in libraries:
    top_enr_path = os.path.join(path_directory, f"top50_{li}_enrichment.csv")
    enrich = pd.read_csv(top_enr_path)
    score_col = 'Adjusted P-value' if 'Adjusted P-value' in enrich.columns else 'P-value'
    enrich = enrich.sort_values(by=score_col).head(10)
    enrich['Term'] = (
    enrich['Term']
    .astype(str)
    .str.replace(r'\s*\(.*?\)', '', regex=True)
    .str.replace(r'\s*R-HSA-\d+\s*$', '', regex=True)
    .str.strip()
)

    
    plt.figure(figsize=(8, 6))
    plt.barh(enrich['Term'], -enrich[score_col].apply(lambda x: np.log10(x)))
    plt.xlim(0, enrich[score_col].apply(lambda x: -np.log10(x)).max() * 1.3)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlabel('-log10(Adjusted P-value)', fontsize=20)
    plt.ylabel('Pathways', fontsize=20)
    plt.title(f'What are the top enriched paths in: {li}? ')
    
    plt.gca().invert_yaxis()
    
    
    plot_file = os.path.join(figures_dir, f"{li}_Final_barplot.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    

print('Done with visualization. ')
