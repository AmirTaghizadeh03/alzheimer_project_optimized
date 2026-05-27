### **# Alzheimer's Disease Transcriptomic Signature \& Predictive Modeling**



!\[Python Version](https://img.shields.io/badge/python-3.8%2B-blue)

!\[Scanpy](https://img.shields.io/badge/scanpy-1.9%2B-orange)

!\[XGBoost](https://img.shields.io/badge/XGBoost-v2.0%2B-green)



An end-to-end bioinformatics and machine learning pipeline designed to identify a highly stable, reproducible, and biologically interpretable gene expression signature for Alzheimer's Disease (AD). This project integrates traditional transcriptomic analysis (Differential Expression) with advanced supervised learning frameworks to build a robust diagnostic classification model.



---



##### **📌 Project Overview**



This repository features a unified computational pipeline (`alzheimer\_pipeline.py`) that processes raw microarray expression profiles to construct robust predictive models. The study utilizes multi-model feature optimization to isolate high-confidence consensus markers, finishing with a final validation framework built inside an XGBoost architecture.



\### Key Pipeline Milestones:

\* \*\*Transcriptomic Profiling:\*\* Low-level parsing, normalization, and differential expression analysis (t-test scoring) via `Scanpy`.

\* \*\*Feature Engineering \& Refinement:\*\* Parallel feature extraction using Random Forest (MDI) and Logistic Regression (L2 absolute coefficients).

\* \*\*Consensus Interrogation:\*\* Identification of overlapping features shared across algorithms to minimize machine learning bias.

\* \*\*Functional Pathway Discovery:\*\* Mechanistic validation using Over-Representation Analysis (ORA) against GO, KEGG, and Reactome networks via `GSEAPY`.

\* \*\*Predictive Validation:\*\* Final non-linear model architecture training backed by stratified 10-fold cross-validation.



---



##### **📂 Repository Structure**



```text

├── data/

│   └── processed/          # Cleaned and processed AnnData (.h5ad) targets

├── figures/                # Auto-generated analytical plots (PCA, UMAP, Volcano, etc.)

├── results/                # Tabular pipeline logs, DEGs lists, and metrics

├── alzheimer\_pipeline.py   # Main executive production script

└── README.md               # Project documentation



##### **⚠️ Data Storage Notice:** 



The data/raw/ directory contains files that exceed GitHub's native storage limits (specifically GSE5281\_series\_matrix.txt and GPL570.annot). Consequently, raw source assets are not hosted in this repository. Instructions for downloading the baseline sets are provided below.



##### **🧬 Data Acquisition \& Preparation**



The pipeline parses expression profiles derived from the Affymetrix Human Genome U133 Plus 2.0 Array (GPL570) platform.



###### &nbsp;    Target Dataset: 



&nbsp;       Accession: GSE5281

&nbsp;       Description: Large-scale transcriptomic profiling of brain tissue regions evaluating Alzheimer's Disease versus control

&nbsp;   

&nbsp; 

###### &nbsp;    Rebuilding the Workspace:



&nbsp;       To run the analysis locally, manual acquisition of the raw data files is required:



&nbsp;         Create a local folder path matching: data/raw/

&nbsp;         Download the Series Matrix File for GSE5281 and save it as: data/raw/GSE5281\_series\_matrix.txt

&nbsp;         Download the GPL570 annotation file from GEO and place it at: data/raw/GPL570.annot



#### **⚙️ Core Pipeline Architecture**



The workflow is written sequentially inside alzheimer\_pipeline.py and spans the following phases:



1\. Preprocessing \& Quality Control (Steps 0–3)Raw matrix formats are parsed, metadata string fields are processed using regex to label targets (AD vs Control), and values are loaded into a Scanpy AnnData structure. Data points undergo total-count normalization (10^4 target sum) and log-transformation (log(1+x)).



2\. Differential Expression Analysis (Step 3–4)The script calculates significance values via a t-test scoring method to find Differentially Expressed Genes (DEGs). Significant features are constrained using thresholds of |log\_2FC| > 1.0 and FDR-adjusted p-value < 0.05. Probe IDs are cross-mapped to official gene symbols, using a fallback rule to resolve probe duplicates by selecting the lowest adjusted p-value.



3\. Feature Selection \& Cross-Model Interrogation (Steps 5–7)

Independent machine learning classifiers are fitted to the expression data:



Random Forest Classifier: 500 estimators initialized using the pipeline's fixed execution seed (42).



Logistic Regression: L2 regularized model running down a maximum threshold of 5,000 iterations.



The pipeline collects the Top 50 features ranked by importance from both classifiers and intersects them to isolate stable consensus genes: Consensus Features = Top\_50(Random Forest) AND Top\_50(Logistic Regression)



4\. Pathway Enrichment (Step 8)

Consensus biomarkers are analyzed using programmatic Enrichr connections searching GO\_Biological\_Process\_2021, KEGG\_2021\_Human, and Reactome\_2022.



5\. Final Model Validation (Step 9)

The consensus feature sub-matrix feeds a non-linear XGBoost model configured with a 10-fold Stratified Cross-Validation scheme to ensure performance scores are isolated from overfitting.



6\. Automated Generation of Figures (Step 10)

The script finishes by saving publication-ready plots directly into the figures/ folder:



Global cluster projections via PCA and UMAP.



Differential expression distributions via Volcano Plots.



Confusion Matrices tracking performance diagnostics across models.



Dynamic Bar Charts outlining top feature scores and biological pathways.



#### **🛠️ Getting Started**



Prerequisites



Ensure your local environment contains Python 3.8+. You can install the required packages using the following command:

pip install pandas numpy scanpy gseapy scikit-learn xgboost matplotlib seaborn matplotlib-venn h5py



Execution



Run the primary script from your terminal:

python alzheimer\_pipeline.py



#### **🔬 Core Discoveries \& Validated Markers**

#### 

The pipeline's intersection step isolates a rigorous 9-gene consensus signature that displays strong classification accuracy across both linear and non-linear classification setups:



Gene Symbol	Regulation Status	Biological Role Profile

BCL6	Up-regulated	Transcriptional regulation \& immune system signaling

CEBPB	Up-regulated	Immune/neuroinflammatory transcription mediator

EDF1	Down-regulated	Endothelial differentiation \& transcriptional stabilization

GAS2L1	Up-regulated	Cytoskeletal actin-microtubule cross-linking

HSD17B7	Up-regulated	Post-steroid / cholesterol biosynthesis pathways

MALAT1	Up-regulated	Long non-coding RNA associated with neuro-epigenetics

NUCKS1	Up-regulated	Chromatin remodeling and DNA metabolic functions

SASH1	Up-regulated	Scaffold protein regulating TLR-mediated pathways

SLC35E1	Up-regulated	Nucleotide-sugar transporter mechanics



Full classification metrics, log tables, and validation scores are written directly into results/models\_performance.csv and results/cv\_final\_model.csv.



#### **👨‍💻 Author**



Amir Mahdi Taghizadeh, amir.taghizadeh03@outlook.com



