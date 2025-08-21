import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader
from torchvision.datasets import SVHN, STL10, CIFAR10
import torch.nn.functional as F
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
import os
import time
import threading
import subprocess
import psutil
import re


# Global variables for resource monitoring
_peak_cpu = 0.0
_peak_ram = 0
_gpu_usage_samples = []
_gpu_mem_samples = []

import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device name:", torch.cuda.get_device_name(0))


def get_tegrastats_output():
    try:
        result = subprocess.check_output(["tegrastats", "--interval", "1000"], stderr=subprocess.DEVNULL)
        return result.decode("utf-8")
    except Exception as e:
        return ""

def monitor_jetson(interval=1.0):
    global _peak_cpu, _peak_ram
    process = psutil.Process(os.getpid())

    while True:
        # CPU
        cpu = process.cpu_percent(interval=None)
        _peak_cpu = max(_peak_cpu, cpu)

        # RAM
        ram = process.memory_info().rss
        _peak_ram = max(_peak_ram, ram)

        # GPU via tegrastats
        try:
            output = subprocess.check_output(["tegrastats", "--interval", str(int(interval * 1000))], timeout=2)
            line = output.decode().split("\n")[0]
            if "GR3D_FREQ" in line:
                gpu_info = line.split("GR3D_FREQ")[1].split()[0]
                usage = int(gpu_info.strip('%@ '))
                _mem_line = line.split("RAM")[1].split("/")[0].strip()
                mem_mb = int(_mem_line.replace("MiB", ""))
                _gpu_usage_samples.append(usage)
                _gpu_mem_samples.append(mem_mb)
        except Exception:
            pass

        time.sleep(interval)

def start_monitor():
    thread = threading.Thread(target=monitor_jetson, daemon=True)
    thread.start()
    print(" Resource monitoring started (Jetson Nano).")

def report_usage():
    total_ram = psutil.virtual_memory().total  # total RAM in bytes
    ram_pct = (_peak_ram / total_ram) * 100

    print("\n[PER-PROCESS MAX RESOURCE USAGE]")
    print(f"Peak CPU Usage        : {_peak_cpu:.2f}%")
    print(f"Peak RAM Usage        : {(_peak_ram / 1024**2):.2f} MB ({ram_pct:.2f}%)")
    if _gpu_usage_samples:
        print(f"Peak GPU Usage        : {max(_gpu_usage_samples)}%")
    if _gpu_mem_samples:
        print(f"Peak GPU RAM Usage    : {max(_gpu_mem_samples)} MB")


_peak_gpu_usage = 0
_monitoring = True

# Function to parse tegrastats output for GPU usage
def parse_tegrastats_line(line):
    match = re.search(r"GR3D_FREQ (\d+)%", line)
    if match:
        return int(match.group(1))
    return None

# Function to monitor Jetson GPU usage
def monitor_jetson_gpu(interval=1.0):
    global _peak_gpu_usage, _monitoring
    process = subprocess.Popen(['tegrastats'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    
    while _monitoring:
        line = process.stdout.readline()
        usage = parse_tegrastats_line(line)
        if usage is not None:
            _peak_gpu_usage = max(_peak_gpu_usage, usage)
        time.sleep(interval)

    process.kill()

def start_jetson_gpu_monitor():
    print("Jetson GPU monitoring started...")
    thread = threading.Thread(target=monitor_jetson_gpu, daemon=True)
    thread.start()

def stop_jetson_gpu_monitor():
    global _monitoring
    _monitoring = False
    print(f"Peak Jetson GPU Usage: {_peak_gpu_usage:.1f}%")



data_dir = "./data"
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

trainset = CIFAR10(root=data_dir, train=True,  download=False, transform=transform)
testset  = CIFAR10(root=data_dir, train=False, download=False, transform=transform)

train_loader = DataLoader(trainset, batch_size=64, shuffle=True,
                          num_workers=1, pin_memory=False)
test_loader  = DataLoader(testset,  batch_size=64, shuffle=False,
                          num_workers=1, pin_memory=False)

if __name__ == "__main__":
    print(f"CIFAR-10 Training Set Size: {len(trainset)} samples")
    print(f"CIFAR-10 Test Set Size    : {len(testset)} samples")

# Custom VGG-16 model definition

class CustomVGG16(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomVGG16, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)

        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.block5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x


def membership_prediction(model, data, labels, classifier):
    model.eval()
    with torch.no_grad():
        outputs = model(data)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
    preds = classifier.predict(probs)
    return int((preds == 1).sum()), int((preds == 0).sum())

# This function samples a specified number of images from the STL-10 test set.
def simulate_ood_data_stl10(n_samples=1000):
    transform_ood = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),

                             (0.5, 0.5, 0.5))

    ])

    stl10_set = STL10(root="./data", split="test", download=True, transform=transform_ood)
    idx = np.random.choice(len(stl10_set), n_samples, replace=False)
    forget_data = torch.stack([stl10_set[i][0] for i in idx]).to(device)
    forget_labels = torch.tensor([stl10_set[i][1] for i in idx], device=device)
    print(f" Sampled real-world OOD data (n={n_samples}) from STL-10.")

    return forget_data, forget_labels


def evaluate_accuracy(model, data_loader):
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels.to(device)).sum().item()

    return 100.0 * correct / total


def sample_posterior_distribution(model, sample_size=500):
    transform_svhn = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    svhn_set = SVHN(root="./data", split="test", download=True, transform=transform_svhn)
    idx = np.random.choice(len(svhn_set), sample_size, replace=False)
    images = torch.stack([svhn_set[i][0] for i in idx]).to(device)

    with torch.no_grad():
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        posterior_P = probs.mean(dim=0)

    return posterior_P


def compute_kl_divergence(logits_forget, posterior_P, mask_gradients,
                          penalty_weight=0.1, dynamic_penalty=1.0, eps=1e-8):

    probs_forget = torch.clamp(F.softmax(logits_forget, dim=1), min=eps, max=1.0 - eps)
    posterior = posterior_P.unsqueeze(0).expand_as(probs_forget)
    kl_div = F.kl_div(probs_forget.log(), posterior, reduction='batchmean')
    l1_norm = sum(p.abs().sum().item() for p in mask_gradients)
    
    return kl_div + penalty_weight * dynamic_penalty * l1_norm


# Compute dynamic penalty based on model gradients
def compute_dynamic_penalty(model, D0_loader, max_batches=1):
    model.eval()
    v_total = 0.0
    criterion = nn.CrossEntropyLoss()
    count = 0

    for i, (images, labels) in enumerate(D0_loader):
        if i >= max_batches:
            break  # Limit computation to max_batches

        images = images.to(device)
        labels = labels.to(device)
        model.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        v_total += grad_norm
        count += 1

    return v_total / max(1, count)



def compute_mask_gradient_with_dynamic_penalty(model, forget_data, forget_labels,
                                              posterior_P, nonmember_data, D0_loader,
                                              epochs=1, lr=0.1, penalty_weight=0.1):

    # Wrap forget_data in a DataLoader for batching
    mask_gradients = [torch.zeros_like(p) for p in model.parameters()]
    v = compute_dynamic_penalty(model, D0_loader)
    optimizer = optim.LBFGS(model.parameters(), lr=lr)

    # Closure function for LBFGS
    def closure():
        optimizer.zero_grad() # Reset gradients
        logits_forget = model(forget_data)
        loss = compute_kl_divergence(logits_forget, posterior_P,
                                     mask_gradients, penalty_weight, v)

        loss.backward()

        return loss


    # Run LBFGS optimizer for specified epochs
    for _ in range(epochs):
        optimizer.step(closure)
        with torch.no_grad():
            for i, p in enumerate(model.parameters()): # Accumulate gradients
                if p.grad is not None:
                    mask_gradients[i] += (p.grad.clone() / epochs)

    return mask_gradients


def should_abort_unlearning(BT, BF, AF, min_threshold=0.01, max_threshold=0.2):
    forgetting_rate = (BF - AF) / BT if BT > 0 else 0.0
    dynamic_threshold = max(min_threshold, min(forgetting_rate * 0.5, max_threshold))
    print(f"Forgetting Rate: {forgetting_rate * 100:.2f}% (Threshold: {dynamic_threshold * 100:.2f}%)")
    return forgetting_rate < dynamic_threshold



def apply_forsaken(model, forget_data, forget_labels, membership_clf,
                   nonmember_data, D0_loader,
                   epochs=2, lr=0.001, penalty_weight=2.0,
                   sample_size=200, batch_size=64, max_batches=1):

    device = next(model.parameters()).device
    posterior_P = sample_posterior_distribution(model, sample_size=sample_size)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Wrap forget_data in a DataLoader for batching
    forget_dataset = torch.utils.data.TensorDataset(forget_data, forget_labels)
    forget_loader = DataLoader(forget_dataset, batch_size=batch_size, shuffle=False)

    # Compute initial membership statistics ONCE before training
    BT, BF = membership_prediction(model, forget_data, forget_labels, membership_clf)
    print(f"\nInitial Membership Stats - BT (True Members): {BT}, BF (False Members): {BF}")

    for epoch in range(epochs):
        print(f"\nIteration {epoch+1}/{epochs}...")
        model.train()
        optimizer.zero_grad()
        total_kl_loss = 0.0
        total_batches = 0

        for batch_idx, (images, labels) in enumerate(forget_loader):
           if batch_idx >= max_batches:
              break

           images = images.to(device)
           logits_forget = model(images)

           # Use fresh penalty per epoch
           v = compute_dynamic_penalty(model, D0_loader, max_batches=max_batches)

           kl_loss = compute_kl_divergence(
           logits_forget,
           posterior_P,
           [torch.zeros_like(p) for p in model.parameters()],
           penalty_weight,
           v
           )

           total_kl_loss += kl_loss.item()
           kl_loss.backward()
           total_batches += 1


        # Evaluate forgetting AFTER this epoch
        AF, _  = membership_prediction(model, forget_data, forget_labels, membership_clf)
        forgetting_rate = (BF - AF) / BT if BT > 0 else 0.0


        if should_abort_unlearning(BT, BF, AF, min_threshold=0.0, max_threshold=0.5):
            print(" Aborting this iteration due to low forgetting rate.\n")
            continue

        # Apply refined neuron-masking gradients
        accumulated_gradients = compute_mask_gradient_with_dynamic_penalty(
            model, forget_data, forget_labels, posterior_P, nonmember_data, D0_loader,
            epochs=1, lr=lr, penalty_weight=penalty_weight
        )

        with torch.no_grad():
            for i, p in enumerate(model.parameters()):
                p.grad += accumulated_gradients[i]

        optimizer.step()
        print(f" Iteration {epoch+1} complete. Avg KL Loss: {total_kl_loss / total_batches:.4f}, Dynamic Penalty: {v:.4f}")

    print("\nForsaken unlearning completed.")
    print("\n Forsaken unlearning Parameters")
    print(f"{'Batch Size':<}: {batch_size}")
    print(f"{'Sample Size':<}: {sample_size}")
    print(f"{'Penalty Weight':}: {penalty_weight}")
    print(f"{'Learning Rate':}: {lr}")
    print(f"{'Max Batches (Penalty)':}: {max_batches}")
    print(f"{'Unlearning Epochs':}: {epochs}")



# Load the model to the appropriate device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model, path="vgg16_cifar10.pth"):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {path}")
    return model


if __name__ == "__main__":
    start_time = time.time()

    # Build & load your original VGG-16 mode
    model = CustomVGG16().to(device)
    original_model_path = "vgg16_baseline_6.pth"
    model = load_model(model, path=original_model_path)
    start_monitor()
    start_jetson_gpu_monitor()
    
    acc_before = evaluate_accuracy(model, test_loader)
    print(f"Test Accuracy BEFORE Unlearning: {acc_before:.2f}%")


    # Save original model weights before unlearning
    torch.save(model.state_dict(), "vgg16_baseline_7.pth")
    print("Original model weights saved to vgg16_baseline.pth")

    # Optional: JIT‐compile (useful if running repeatedly)
    model = torch.jit.script(model)

    # Load membership classifier (trained offline)
    old_clf = joblib.load("membership_classifier_xgb.pkl")
    old_booster = old_clf.get_booster()



    membership_clf = xgb.XGBClassifier(
        eval_metric="logloss",
        reg_alpha=0.1,
        reg_lambda=1.0,
        colsample_bytree=0.8,
        subsample=0.8,
        n_jobs=-1
    )

    membership_clf._Booster = old_booster
    if hasattr(old_clf, "_le"):
        membership_clf._le = old_clf._le

    # Prepare data
    batch_size = 16
    forget_samples = 800
    nonmember_samples = 800
    D0_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=1, pin_memory=False)
    forget_data, forget_labels = simulate_ood_data_stl10(n_samples=forget_samples)
    nonmember_data, _ = simulate_ood_data_stl10(n_samples=nonmember_samples)

    # Run Forsaken unlearning
    apply_forsaken(
        model=model,
        forget_data=forget_data, 
        forget_labels=forget_labels,
        membership_clf=membership_clf,
        nonmember_data=nonmember_data,
        D0_loader=D0_loader,
        epochs=3,
        lr=0.0008,
        penalty_weight=1,
        sample_size=800,
        batch_size=16, 
        max_batches=1
    )
    
    report_usage()
    
    stop_jetson_gpu_monitor()

    print(f"{'D0 Batch Size':}: {batch_size}")
    print(f"{'Forget Samples':}: {forget_samples}")
    print(f"{'Non Member Samples':}: {nonmember_samples}")
    

    acc_after = evaluate_accuracy(model, test_loader)
    print(f"Test Accuracy AFTER Unlearning: {acc_after:.2f}%")


    # Delete the original model file after unlearning

    if os.path.exists(original_model_path):
        os.remove(original_model_path)
        print(f"Deleted original model file: {original_model_path}")
        
    total_time = time.time() - start_time
    mins, secs = divmod(total_time, 60)
    print(f"\n Total Execution Time: {int(mins)} min {secs:.2f} sec")



