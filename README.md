# Knee MRI Augmentation (SBCAS 2026)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-red.svg)
![Git LFS](https://img.shields.io/badge/Git%20LFS-enabled-informational.svg)

Avaliação de técnicas de **data augmentation** para **classificação binária** de **imagens volumétricas (3D) de ressonância magnética do joelho** no contexto de osteoartrite.

- Repositório: `knee-mri-augmentation-sbcas2026`  
- Link: https://github.com/thallescotta/knee-mri-augmentation-sbcas2026

---

## Artigo (SBCAS 2026)

**Título:** *Avaliação de Técnicas de Data Augmentation para Classificação de Imagens Volumétricas de Ressonância Magnética do Joelho*

**Autores:**
- Thalles Cotta Fontainha (CEFET/RJ)
- Felipe da R. Henriques (CEFET/RJ)
- Amaro A. Lima (CEFET/RJ)
- Gabriel M. Araujo (CEFET/RJ)
- Ricardo de S. Tesch (UNIFASE)

**Afiliações (como no artigo):**
- Programa de Pós-Graduação em Instrumentação e Óptica Aplicada — CEFET/RJ  
- Programa de Pós-Graduação em Ciência da Computação — CEFET/RJ  
- Departamento de Telecomunicações — CEFET/RJ (Campus Nova Iguaçu)  
- Programa de Pós-Graduação em Engenharia Elétrica — CEFET/RJ  
- Departamento de Medicina Regenerativa — UNIFASE  

---

## Resumo

Este estudo apresenta uma análise abrangente de técnicas de aumento de dados para classificação de imagens volumétricas de ressonância magnética no diagnóstico de osteoartrite do joelho. Exploramos múltiplas estratégias de aumento especificamente projetadas para imagens médicas 3D e avaliamos seu impacto no desempenho do modelo, capacidade de generalização e robustez ao desbalanceamento de classes.

---

## O que tem neste repositório

Este repositório contém **scripts de experimentos** e **artefatos de resultados** (por fold) para um protocolo com **cross-validation estratificada (5-fold)** e diferentes configurações de augmentation/treinamento.

### Principais scripts

- `ex1-deep02.py` — **Baseline 2026** (R3D-18 pré-treinado em Kinetics-400), 5-fold, suporte a multi-GPU, AMP, oversampling **somente no treino**.
- `ex2-deep02.py` — Ablation: **pré-treinado vs do zero (scratch)**.
- `ex3-deep02.py` — Ablation: **sem AMP**.
- `ex4-deep02.py` — Ablation: **sem augmentation**.
- `ex5-deep02.py` — Augmentation **espacial** (ex.: flips/rotações/crops, conforme implementado no script).
- `ex6-deep02.py` — Augmentation **radiométrica/intensidade** (ex.: ruído/contraste/brilho, conforme implementado no script).
- `ex7-deep02.py` — **Variação de força do augmentation** (níveis: mild/moderate/strong/very strong).

### Pastas de resultados (todas)

- `exp01_osteoarthritis_classification_3d_cv_multi_gpu`
- `exp02_osteoarthritis_classification_3d_cv_scratch`
- `exp03_osteoarthritis_classification_3d_cv_no_amp`
- `exp04_osteoarthritis_classification_3d_cv_no_aug`
- `exp05_osteoarthritis_classification_3d_cv_spatial_aug`
- `exp06_osteoarthritis_classification_3d_cv_radiometric_aug`
- `exp07_osteoarthritis_classification_3d_cv_strength`
- `exp07_osteoarthritis_classification_3d_cv_strength_level1_mild`
- `exp07_osteoarthritis_classification_3d_cv_strength_level2_moderate`
- `exp07_osteoarthritis_classification_3d_cv_strength_level3_strong`
- `exp07_osteoarthritis_classification_3d_cv_strength_level4_very_strong`

Cada pasta de experimento tende a conter, por fold:
- `metrics.json`, `training_history.json`
- `y_true.npy`, `y_prob.npy`
- `roc.json` e/ou `global_roc.json`
- `fold_result.json`, `experiment_summary.json` (quando aplicável)

> **Rigor:** o cálculo de AUC/ROC é feito a partir de `y_true.npy`/`y_prob.npy` salvos em disco para garantir consistência entre tabela e figura.

---

## Dados (dataset)

Por padrão, os scripts assumem o dataset em:

```bash
~/dataset/OAI-MRI-3DDESS/
```

Arquivos esperados:

- `normal-3DESS-128-64.npy`  (6,958,350,464 bytes; **Jan 6, 2022**)
- `abnormal-3DESS-128-64.npy` (5,523,898,496 bytes; **Jan 6, 2022**)

Fonte do dataset (Kaggle):
https://www.kaggle.com/datasets/mohamedberrimi/oaimri3ddess/data

> Observação: os dados **não** estão incluídos no repositório (tamanho/licença).  
> Se você usa outro caminho/nome, ajuste a classe `Config` no script do experimento.

---

## Git LFS (Large File Storage)

Este repositório utiliza **Git Large File Storage (Git LFS)** para rastrear arquivos grandes (por exemplo, checkpoints `*.pth`).

### Instalação e uso (Ubuntu/Debian)

```bash
sudo apt-get install git-lfs
git lfs install
```

### Clonar e baixar arquivos gerenciados pelo LFS

```bash
git clone git@github.com:thallescotta/knee-mri-augmentation-sbcas2026.git
cd knee-mri-augmentation-sbcas2026
git lfs pull
```

> No setup do projeto foi utilizado `git lfs track "*.pth"` (gerando `.gitattributes`).

---

## Requisitos

Os scripts foram escritos para Python 3 e usam, tipicamente:

- `torch`, `torchvision`
- `numpy`
- `scikit-learn`
- `imbalanced-learn` (RandomOverSampler)
- `tqdm`

Exemplo de ambiente (venv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision numpy scikit-learn imbalanced-learn tqdm
```

> Dica: em servidor com GPU, instale a versão do PyTorch compatível com seu CUDA.

---

## Como executar

Exemplo (baseline):

```bash
python ex1-deep02.py
```

Cada script salva logs e artefatos no diretório do projeto e/ou na pasta do experimento correspondente (ver `OUTPUT_DIR`/`EXP_NAME` em cada arquivo).

---

## Reprodutibilidade e protocolo

- **5-fold Stratified Cross-Validation**.
- **Seed fixa** para reprodutibilidade.
- **Oversampling apenas no treino** de cada fold (evita data leak).
- **Métricas por fold** e agregadas (média ± desvio padrão).
- **AUC/ROC rastreável** por `y_true.npy`/`y_prob.npy`.

---

## Ambiente de execução (DEEP-02 / LASAI)

Os experimentos foram executados no servidor **DEEP-02**, infraestrutura do **LASAI** (CEFET/RJ):  
https://dippg.cefet-rj.br/ppeel/index.php/en/ultimas-noticias/57-estrutura/233-laboratorio-de-sinais-e-sistemas-lasei

### Hardware (snapshot)

- **2× NVIDIA GeForce RTX 2080 Ti** (11 GB cada)
- Driver NVIDIA: **570.211.01**
- CUDA Driver: **12.8**

(Referência: saída do `nvitop` coletada em **Feb 13, 2026**.)

---

## Estrutura do projeto

```text
.
├─ ex1-deep02.py
├─ ex2-deep02.py
├─ ex3-deep02.py
├─ ex4-deep02.py
├─ ex5-deep02.py
├─ ex6-deep02.py
├─ ex7-deep02.py
├─ exp01_osteoarthritis_classification_3d_cv_multi_gpu/
├─ exp02_osteoarthritis_classification_3d_cv_scratch/
├─ exp03_osteoarthritis_classification_3d_cv_no_amp/
├─ exp04_osteoarthritis_classification_3d_cv_no_aug/
├─ exp05_osteoarthritis_classification_3d_cv_spatial_aug/
├─ exp06_osteoarthritis_classification_3d_cv_radiometric_aug/
├─ exp07_osteoarthritis_classification_3d_cv_strength/
├─ exp07_osteoarthritis_classification_3d_cv_strength_level1_mild/
├─ exp07_osteoarthritis_classification_3d_cv_strength_level2_moderate/
├─ exp07_osteoarthritis_classification_3d_cv_strength_level3_strong/
└─ exp07_osteoarthritis_classification_3d_cv_strength_level4_very_strong/
```

---

## Citação

Se este repositório ajudar seu trabalho, cite o artigo (placeholder — atualize após aceite/publicação):

```bibtex
@inproceedings{fontainha2026kneeaugmentation,
  title     = {Avaliação de Técnicas de Data Augmentation para Classificação de Imagens Volumétricas de Ressonância Magnética do Joelho},
  author    = {Fontainha, Thalles Cotta and Henriques, Felipe da R. and Lima, Amaro A. and Araujo, Gabriel M. and Tesch, Ricardo de S.},
  booktitle = {Simp{'o}sio Brasileiro de Computa{\c{c}}{\~a}o Aplicada {\`a} Sa{'u}de (SBCAS)} ,
  year      = {2026}
}
```

---

## Autor correspondente

- Thalles Cotta Fontainha — `thalles.fontainha@aluno.cefet-rj.br`

---

## Licença

Este projeto é licenciado sob a licença **MIT**.

- Veja o arquivo [LICENSE](LICENSE) para detalhes.
- O painel **Languages** do GitHub (percentual de linguagens) é calculado automaticamente a partir dos arquivos do repositório.
