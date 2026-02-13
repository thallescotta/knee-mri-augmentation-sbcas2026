#!/usr/bin/env python
"""
EXPERIMENTO 06: 5-fold Stratified CV com R3D-18 pré-treinado + AUGMENTATION RADIOMÉTRICA.
Adiciona ruído gaussiano, ajuste de contraste e correção gama.
Todos os demais parâmetros idênticos ao Experimento 01.
"""
import os
import sys
import json
import time
import logging
import random
import numpy as np
from pathlib import Path
from datetime import datetime
import platform
import subprocess
import signal
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torch.nn.functional as F

from torchvision.models.video import r3d_18, R3D_18_Weights

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, 
    precision_recall_curve, auc, confusion_matrix,
    roc_curve
)
from imblearn.over_sampling import RandomOverSampler

from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURAÇÕES PRINCIPAIS - AUGMENTATION RADIOMÉTRICA
# ============================================================================
class Config:
    # Paths (Servidor deep-02)
    BASE_DIR = Path.home() / "dataset" / "OAI-MRI-3DDESS"
    DATA_DIR = BASE_DIR
    OUTPUT_DIR = Path(__file__).parent
    
    # NOME DO EXPERIMENTO
    EXP_NAME = "exp06_osteoarthritis_classification_3d_cv_radiometric_aug"
    
    # Arquivos de dados
    NORMAL_FILE = "normal-3DESS-128-64.npy"
    ABNORMAL_FILE = "abnormal-3DESS-128-64.npy"
    
    # Hiperparâmetros (idênticos ao EX1)
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    EARLY_STOP_PATIENCE = 15
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Modelo (pré-treinado)
    PRETRAINED = True
    LOSS_TYPE = "bce"
    POS_WEIGHT_AUTO = True
    
    # AUGMENTATION: ESPACIAL + RADIOMÉTRICA
    AUGMENTATION = True
    
    # GPU Performance (Multi-GPU + AMP)
    AMP = True
    NUM_WORKERS = 4
    PIN_MEMORY = True
    MULTI_GPU = True
    GPU_IDS = [0, 1]
    
    # Validação Cruzada
    N_SPLITS = 5
    SEED = 42
    
    # Oversampling
    OVERSAMPLE = True
    
    # Logging
    LOG_LEVEL = "INFO"

# ============================================================================
# MONITORAMENTO DE GPU
# ============================================================================
def check_gpu_usage():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True
        )
        print("\n" + "="*80)
        print(" STATUS DAS GPUs (nvidia-smi) - EXPERIMENTO 06 (AUG RADIOMÉTRICA)")
        print("="*80)
        gpu_info = []
        for line in result.stdout.strip().split('\n'):
            if line:
                idx, name, total, used, free, util = line.split(', ')
                gpu_info.append({
                    'id': idx,
                    'name': name,
                    'memory_total': f"{int(total)/1024:.1f} GB",
                    'memory_used': f"{int(used)/1024:.1f} GB",
                    'memory_free': f"{int(free)/1024:.1f} GB",
                    'utilization': f"{util}%"
                })
        for gpu in gpu_info:
            print(f"GPU {gpu['id']}: {gpu['name']}")
            print(f"  Memória: {gpu['memory_used']} / {gpu['memory_total']} (Livre: {gpu['memory_free']})")
            print(f"  Utilização: {gpu['utilization']}")
            print()
        return gpu_info
    except subprocess.CalledProcessError as e:
        print(f"⚠️  Erro ao executar nvidia-smi: {e}")
        return []

# ============================================================================
# SETUP DE REPRODUTIBILIDADE
# ============================================================================
def setup_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# ============================================================================
# TRANSFORMAÇÕES 3D - ESPACIAIS + RADIOMÉTRICAS
# ============================================================================
class Normalize3D:
    """Normalização min-max por volume individual"""
    def __call__(self, volume):
        min_val = volume.min()
        max_val = volume.max()
        if (max_val - min_val) > 1e-8:
            volume = (volume - min_val) / (max_val - min_val)
        return volume

class RandomFlip3D:
    def __init__(self, p=0.5, axis=(2, 3)):
        self.p = p
        self.axis = axis
    def __call__(self, volume):
        if random.random() < self.p:
            volume = torch.flip(volume, dims=[self.axis[0]])
        if random.random() < self.p:
            volume = torch.flip(volume, dims=[self.axis[1]])
        return volume

class RandomRotation3D:
    def __init__(self, degrees=15, p=0.5):
        self.degrees = degrees
        self.p = p
    def __call__(self, volume):
        if random.random() < self.p:
            angle = random.uniform(-self.degrees, self.degrees)
            angle_rad = math.radians(angle)
            rot_matrix = torch.tensor([
                [math.cos(angle_rad), -math.sin(angle_rad), 0, 0],
                [math.sin(angle_rad),  math.cos(angle_rad), 0, 0],
                [0, 0, 1, 0]
            ], dtype=volume.dtype, device=volume.device).unsqueeze(0)
            _, D, H, W = volume.shape
            grid = F.affine_grid(rot_matrix, (1, 1, D, H, W), align_corners=False)
            volume = F.grid_sample(volume.unsqueeze(0), grid, mode='bilinear', align_corners=False).squeeze(0)
        return volume

class RandomTranslation3D:
    """
    Translação no plano axial (H e W) usando affine_grid + grid_sample.
    max_shift: fração das dimensões (ex: 0.1 = 10% do FOV).
    OBS: affine_grid espera translação em coordenadas normalizadas (~[-1, 1]).
    """
    def __init__(self, max_shift=0.1, p=0.5):
        self.max_shift = float(max_shift)
        self.p = p

    def __call__(self, volume):
        if random.random() < self.p:
            _, D, H, W = volume.shape

            # max_shift é fração do FOV; converte para deslocamento normalizado do grid
            shift_x = random.uniform(-self.max_shift, self.max_shift)
            shift_y = random.uniform(-self.max_shift, self.max_shift)
            tx = shift_x * 2.0
            ty = shift_y * 2.0

            affine_matrix = torch.tensor([
                [1, 0, 0, tx],
                [0, 1, 0, ty],
                [0, 0, 1, 0]
            ], dtype=volume.dtype, device=volume.device).unsqueeze(0)

            grid = F.affine_grid(affine_matrix, (1, 1, D, H, W), align_corners=False)

            volume = F.grid_sample(
                volume.unsqueeze(0),
                grid,
                mode='bilinear',
                padding_mode='zeros',   # opcional: troque para 'border' se quiser menos borda preta
                align_corners=False
            ).squeeze(0)

        return volume




# ---------- TRANSFORMAÇÕES RADIOMÉTRICAS ----------
class RandomGaussianNoise3D:
    """Adiciona ruído gaussiano com desvio σ ∈ [0.01, 0.05]"""
    def __init__(self, sigma_range=(0.01, 0.05), p=0.5):
        self.sigma_range = sigma_range
        self.p = p
    def __call__(self, volume):
        if random.random() < self.p:
            sigma = random.uniform(*self.sigma_range)
            noise = torch.randn_like(volume) * sigma
            volume = volume + noise
            # Recortar para [0,1] (pode haver extrapolação)
            volume = torch.clamp(volume, 0, 1)
        return volume

class RandomContrast3D:
    """Ajuste de contraste: multiplica por fator em [0.8, 1.2] e recorta"""
    def __init__(self, factor_range=(0.8, 1.2), p=0.5):
        self.factor_range = factor_range
        self.p = p
    def __call__(self, volume):
        if random.random() < self.p:
            factor = random.uniform(*self.factor_range)
            volume = volume * factor
            volume = torch.clamp(volume, 0, 1)
        return volume

class RandomGamma3D:
    """Correção gama: volume^γ, γ ∈ [0.7, 1.5]"""
    def __init__(self, gamma_range=(0.7, 1.5), p=0.5):
        self.gamma_range = gamma_range
        self.p = p
    def __call__(self, volume):
        if random.random() < self.p:
            gamma = random.uniform(*self.gamma_range)
            # Evitar valores negativos (não devem existir após normalização)
            volume = torch.pow(volume, gamma)
        return volume

class Compose3D:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x

def get_transforms(augment=True):
    """Pipeline completo: espacial + radiométrico"""
    transforms = [Normalize3D()]
    if augment:
        transforms.extend([
            RandomFlip3D(p=0.5, axis=(2, 3)),
            RandomRotation3D(degrees=15, p=0.5),
            RandomTranslation3D(max_shift=0.1, p=0.5),
            # Radiométricas (após normalização)
            RandomGaussianNoise3D(sigma_range=(0.01, 0.05), p=0.5),
            RandomContrast3D(factor_range=(0.8, 1.2), p=0.5),
            RandomGamma3D(gamma_range=(0.7, 1.5), p=0.5)
        ])
    return Compose3D(transforms)

# ============================================================================
# DATASET (idêntico)
# ============================================================================
class KneeMRIDataset3D(Dataset):
    def __init__(self, normal_path, abnormal_path, transform=None):
        self.normal_data = np.load(normal_path, mmap_mode='r')
        self.abnormal_data = np.load(abnormal_path, mmap_mode='r')
        self.total_normal = len(self.normal_data)
        self.total_abnormal = len(self.abnormal_data)
        self.labels = np.concatenate([
            np.zeros(self.total_normal, dtype=np.int32),
            np.ones(self.total_abnormal, dtype=np.int32)
        ])
        self.transform = transform
        print(f"Dataset carregado: {self.total_normal} normais, {self.total_abnormal} anormais")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        if idx < self.total_normal:
            volume = self.normal_data[idx].astype(np.float32)
            label = 0
        else:
            volume = self.abnormal_data[idx - self.total_normal].astype(np.float32)
            label = 1
        volume = torch.from_numpy(volume).unsqueeze(0).float()
        if self.transform:
            volume = self.transform(volume)
        return volume, torch.tensor(label, dtype=torch.float32)
    
    def get_class_weights(self):
        n_normal = self.total_normal
        n_abnormal = self.total_abnormal
        if n_abnormal == 0:
            return torch.tensor([1.0])
        pos_weight = torch.tensor([n_normal / n_abnormal])
        return pos_weight

# ============================================================================
# MODELO (multi-GPU)
# ============================================================================
def create_model(pretrained=True, device='cuda'):
    if pretrained:
        print("Carregando R3D-18 com pesos pré-treinados (Kinetics-400)")
        weights = R3D_18_Weights.DEFAULT
        model = r3d_18(weights=weights)
    else:
        model = r3d_18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    nn.init.xavier_uniform_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    model = model.to(device)
    if Config.MULTI_GPU and torch.cuda.device_count() > 1:
        print(f"🚀 Multi-GPU habilitado: {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model, device_ids=Config.GPU_IDS)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parâmetros: Total={total_params:,}, Treináveis={trainable_params:,}")
    return model

# ============================================================================
# FUNÇÕES DE TREINAMENTO (idênticas ao EX1)
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, scaler, device, amp=True):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc='Treino', leave=False)
    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)
        inputs = inputs.repeat(1, 3, 1, 1, 1)
        optimizer.zero_grad()
        if amp:
            with torch.cuda.amp.autocast():
                outputs = model(inputs).squeeze()
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        avg_loss = total_loss / (batch_idx + 1)
        accuracy = 100. * correct / total if total > 0 else 0
        pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{accuracy:.2f}%'})
    return total_loss / len(loader), accuracy

def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_logits = []
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validação', leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.repeat(1, 3, 1, 1, 1)
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            all_labels.extend(labels.cpu().numpy())
            all_logits.extend(outputs.cpu().numpy())
            avg_loss = total_loss / len(all_labels) if all_labels else 0
            pbar.set_postfix({'loss': f'{avg_loss:.4f}'})
    all_labels = np.array(all_labels)
    all_logits = np.array(all_logits)
    all_probs = 1 / (1 + np.exp(-all_logits))
    return total_loss / len(loader), all_labels, all_probs

def calculate_metrics(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    accuracy = accuracy_score(labels, preds) * 100
    try:
        auc_roc = roc_auc_score(labels, probs)
    except ValueError:
        auc_roc = 0.0
    f1 = f1_score(labels, preds, zero_division=0)
    precision, recall, _ = precision_recall_curve(labels, probs)
    auc_pr = auc(recall, precision)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    return {
        'accuracy': float(accuracy),
        'auc_roc': float(auc_roc),
        'auc_pr': float(auc_pr),
        'f1_score': float(f1),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'precision': float(ppv),
        'negative_predictive_value': float(npv),
        'n_samples': int(len(labels)),
        'n_positive': int(np.sum(labels)),
        'n_negative': int(np.sum(1 - labels)),
        'confusion_matrix': {
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'true_positive': int(tp)
        }
    }

def save_roc_data(labels, probs, save_path):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    auc_score = roc_auc_score(labels, probs)
    roc_data = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'thresholds': thresholds.tolist(),
        'auc': float(auc_score)
    }
    with open(save_path, 'w') as f:
        json.dump(roc_data, f, indent=4)

# ============================================================================
# TREINAMENTO POR FOLD (idêntico ao EX1)
# ============================================================================
def train_fold(model, train_loader, val_loader, dataset, config, 
               fold_idx, fold_dir, device):
    if config.POS_WEIGHT_AUTO:
        pos_weight = dataset.get_class_weights().to(device)
        print(f"    pos_weight: {pos_weight.item():.2f}")
    else:
        pos_weight = torch.tensor([2.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.AMP)
    best_val_loss = float('inf')
    early_stop_counter = 0
    best_epoch = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'val_auc': [], 'epochs': []
    }
    fold_pbar = tqdm(range(config.NUM_EPOCHS), 
                     desc=f'Fold {fold_idx+1}', 
                     position=0, leave=True)
    for epoch in fold_pbar:
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            scaler, device, config.AMP
        )
        val_loss, val_labels, val_probs = validate_epoch(
            model, val_loader, criterion, device
        )
        val_metrics = calculate_metrics(val_labels, val_probs)
        val_acc = val_metrics['accuracy']
        val_auc = val_metrics['auc_roc']
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        history['epochs'].append(epoch)
        fold_pbar.set_postfix({
            'train_loss': f'{train_loss:.4f}',
            'val_loss': f'{val_loss:.4f}',
            'val_acc': f'{val_acc:.2f}%',
            'val_auc': f'{val_auc:.4f}'
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            early_stop_counter = 0
            best_metrics = val_metrics
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), fold_dir / 'best_model.pth')
            np.save(fold_dir / 'y_true.npy', val_labels)
            np.save(fold_dir / 'y_prob.npy', val_probs)
            save_roc_data(val_labels, val_probs, fold_dir / 'roc.json')
            print(f"      💾 Modelo salvo (epoch {epoch+1}, AUC={val_auc:.4f})")
        else:
            early_stop_counter += 1
        if early_stop_counter >= config.EARLY_STOP_PATIENCE:
            print(f"      ⏹️  Early stopping")
            break
    fold_pbar.close()
    model_to_load = model.module if hasattr(model, 'module') else model
    model_to_load.load_state_dict(torch.load(fold_dir / 'best_model.pth'))
    with open(fold_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=4)
    with open(fold_dir / 'metrics.json', 'w') as f:
        json.dump(best_metrics, f, indent=4)
    print(f"       Fold {fold_idx+1} concluído (melhor epoch {best_epoch+1})")
    print(f"       Acurácia: {best_metrics['accuracy']:.2f}%, AUC: {best_metrics['auc_roc']:.4f}, F1: {best_metrics['f1_score']:.4f}")
    return best_metrics

# ============================================================================
# FUNÇÃO PRINCIPAL
# ============================================================================
def main():
    print("=" * 100)
    print("   EXPERIMENTO 06: R3D-18 PRÉ-TREINADO + AUGMENTATION RADIOMÉTRICA")
    print("   Configuração: ESPACIAL (flip+rot+transl) + RADIOMÉTRICA (ruído, contraste, gama)")
    print("   Objetivo: Avaliar ganho com transformações de intensidade")
    print("=" * 100)
    print(f"📅 Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💻 Sistema: {platform.system()} {platform.release()}")
    print(f"🐍 Python: {platform.python_version()}")
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"🔧 Configuração: AUGMENTATION={Config.AUGMENTATION} (espacial + radiométrica)")
    print("=" * 100)

    gpu_info = check_gpu_usage()
    setup_seed(Config.SEED)
    exp_dir = Config.OUTPUT_DIR / Config.EXP_NAME
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_file = exp_dir / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()

    if not torch.cuda.is_available():
        logger.error("❌ Nenhuma GPU disponível!")
        return
    else:
        device = torch.device(f'cuda:{Config.GPU_IDS[0]}' if Config.MULTI_GPU else 'cuda:0')
        logger.info(f"GPU principal: {torch.cuda.get_device_name(0)}")
        if Config.MULTI_GPU:
            logger.info(f"Multi-GPU habilitado: {torch.cuda.device_count()} GPUs")
        logger.info(f"AMP: {Config.AMP}")
        logger.info(f"Augmentation: {Config.AUGMENTATION} (flip+rot+transl+noise+contrast+gamma)")

    config_dict = {}
    for k, v in Config.__dict__.items():
        if not k.startswith('_') and k != 'device':
            if isinstance(v, Path):
                config_dict[k] = str(v)
            else:
                config_dict[k] = v
    config_dict['gpu_info'] = gpu_info if gpu_info else []
    config_dict['cuda_available'] = torch.cuda.is_available()
    config_dict['cuda_device_count'] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    with open(exp_dir / 'config.json', 'w') as f:
        json.dump(config_dict, f, indent=4)

    normal_path = Config.DATA_DIR / Config.NORMAL_FILE
    abnormal_path = Config.DATA_DIR / Config.ABNORMAL_FILE
    if not normal_path.exists() or not abnormal_path.exists():
        logger.error("❌ Arquivos de dados não encontrados!")
        return
    transforms = get_transforms(Config.AUGMENTATION)
    dataset = KneeMRIDataset3D(str(normal_path), str(abnormal_path), transform=transforms)
    logger.info(f"Dataset: {len(dataset)} amostras")
    logger.info(f"  Normais: {dataset.total_normal}, Anormais: {dataset.total_abnormal}")

    skf = StratifiedKFold(n_splits=Config.N_SPLITS, shuffle=True, random_state=Config.SEED)
    folds = list(skf.split(range(len(dataset)), dataset.labels))
    logger.info(f"\nCriando {Config.N_SPLITS}-fold Stratified CV")

    fold_results = []
    fold_metrics = []

    print("\n" + "=" * 100)
    print("🚀 INICIANDO 5-FOLD CROSS-VALIDATION (AUG RADIOMÉTRICA)")
    print("=" * 100)

    def signal_handler(sig, frame):
        print(f"\n⚠️  Sinal {sig} recebido. Encerrando...")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        start_time = time.time()
        print(f"\n FOLD {fold_idx + 1}/{Config.N_SPLITS}")
        print(f"   Treino: {len(train_idx)} amostras")
        print(f"   Validação: {len(val_idx)} amostras")
        if Config.OVERSAMPLE:
            ros = RandomOverSampler(random_state=Config.SEED + fold_idx)
            train_idx_reshaped = np.array(train_idx).reshape(-1, 1)
            train_labels = dataset.labels[train_idx]
            resampled_idx, _ = ros.fit_resample(train_idx_reshaped, train_labels)
            train_idx = resampled_idx.flatten().tolist()
            logger.info(f"Fold {fold_idx+1}: Oversampling aplicado")
            print(f"   Após oversampling: {len(train_idx)} amostras")
        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler = SubsetRandomSampler(val_idx)
        train_loader = DataLoader(
            dataset,
            batch_size=Config.BATCH_SIZE,
            sampler=train_sampler,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY,
            drop_last=True
        )
        val_loader = DataLoader(
            dataset,
            batch_size=Config.BATCH_SIZE,
            sampler=val_sampler,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY
        )
        fold_dir = exp_dir / f"fold_{fold_idx+1}"
        fold_dir.mkdir(exist_ok=True)
        model = create_model(pretrained=Config.PRETRAINED, device=device)
        try:
            metrics = train_fold(
                model, train_loader, val_loader, dataset,
                Config, fold_idx, fold_dir, device
            )
            fold_duration = time.time() - start_time
            fold_result = {
                'fold': fold_idx + 1,
                'train_samples': len(train_idx),
                'val_samples': len(val_idx),
                'duration_minutes': fold_duration / 60,
                'metrics': metrics
            }
            with open(fold_dir / 'fold_result.json', 'w') as f:
                json.dump(fold_result, f, indent=4)
            fold_results.append(fold_result)
            fold_metrics.append(metrics)
            print(f"    Fold concluído em {fold_duration/60:.1f} minutos")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"❌ Out of Memory no fold {fold_idx+1}! Reduzindo batch size...")
                Config.BATCH_SIZE = max(4, Config.BATCH_SIZE // 2)
                print(f"   Novo batch_size: {Config.BATCH_SIZE}")
                continue
            else:
                raise e

    # RELATÓRIO FINAL
    print("\n" + "=" * 100)
    print(" RELATÓRIO FINAL - Experimento 06: AUGMENTATION RADIOMÉTRICA")
    print("=" * 100)
    if fold_metrics:
        accuracies = [m['accuracy'] for m in fold_metrics]
        aucs = [m['auc_roc'] for m in fold_metrics]
        f1s = [m['f1_score'] for m in fold_metrics]
        sensitivities = [m['sensitivity'] for m in fold_metrics]
        specificities = [m['specificity'] for m in fold_metrics]
        durations = [r['duration_minutes'] for r in fold_results]
        print(f"\n MÉTRICAS (Média ± Desvio Padrão):")
        print(f"   Acurácia:    {np.mean(accuracies):.2f}% ± {np.std(accuracies):.2f}")
        print(f"   AUC-ROC:     {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f"   F1-Score:    {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
        print(f"   Sensitividade: {np.mean(sensitivities):.4f} ± {np.std(sensitivities):.4f}")
        print(f"   Especificidade: {np.mean(specificities):.4f} ± {np.std(specificities):.4f}")
        print(f"   Tempo médio por fold: {np.mean(durations):.1f} min")
        all_labels = []
        all_probs = []
        for i in range(len(fold_metrics)):
            fold_dir = exp_dir / f"fold_{i+1}"
            y_true_path = fold_dir / 'y_true.npy'
            y_prob_path = fold_dir / 'y_prob.npy'
            if y_true_path.exists() and y_prob_path.exists():
                all_labels.append(np.load(y_true_path))
                all_probs.append(np.load(y_prob_path))
        if all_labels:
            all_labels = np.concatenate(all_labels)
            all_probs = np.concatenate(all_probs)
            np.save(exp_dir / 'all_labels.npy', all_labels)
            np.save(exp_dir / 'all_probs.npy', all_probs)
            global_metrics = calculate_metrics(all_labels, all_probs)
            save_roc_data(all_labels, all_probs, exp_dir / 'global_roc.json')
            print(f"\n MÉTRICAS GLOBAIS (todos os folds):")
            print(f"   Acurácia:    {global_metrics['accuracy']:.2f}%")
            print(f"   AUC-ROC:     {global_metrics['auc_roc']:.4f}")
        summary = {
            'experiment': Config.EXP_NAME,
            'timestamp': datetime.now().isoformat(),
            'config': config_dict,
            'fold_results': fold_results,
            'average_metrics': {
                'accuracy': {'mean': float(np.mean(accuracies)), 'std': float(np.std(accuracies))},
                'auc_roc': {'mean': float(np.mean(aucs)), 'std': float(np.std(aucs))},
                'f1_score': {'mean': float(np.mean(f1s)), 'std': float(np.std(f1s))},
                'sensitivity': {'mean': float(np.mean(sensitivities)), 'std': float(np.std(sensitivities))},
                'specificity': {'mean': float(np.mean(specificities)), 'std': float(np.std(specificities))}
            },
            'timing_metrics': {
                'average_time_per_fold_minutes': float(np.mean(durations)),
                'total_time_minutes': float(np.sum(durations))
            },
            'global_metrics': global_metrics if 'global_metrics' in locals() else None,
            'dataset_info': {
                'total_samples': len(dataset),
                'normal_samples': dataset.total_normal,
                'abnormal_samples': dataset.total_abnormal,
            },
            'performance': {
                'multi_gpu_enabled': Config.MULTI_GPU,
                'amp_enabled': Config.AMP,
                'pretrained': Config.PRETRAINED,
                'augmentation_enabled': Config.AUGMENTATION,
                'augmentation_details': 'flip + rotation(±15°) + translation(±10%) + gaussian_noise(σ∈[0.01,0.05]) + contrast([0.8,1.2]) + gamma([0.7,1.5])'
            }
        }
        with open(exp_dir / 'experiment_summary.json', 'w') as f:
            json.dump(summary, f, indent=4)
        print(f"\n💾 Resultados salvos em: {exp_dir}")
    print("\n" + "=" * 100)
    print("🎉 EXPERIMENTO 06 CONCLUÍDO!")
    print(f"   Local: {exp_dir}")
    print("=" * 100)

if __name__ == '__main__':
    main()