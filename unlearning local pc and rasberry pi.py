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
import psutil
import os
import time
import threading, atexit

# Peak resource monitoring
# This code monitors CPU and RAM usage of the current process and its children.
# It tracks the maximum CPU and RAM usage during the execution of the script.
proc = psutil.Process(os.getpid())
_main_pid = os.getpid()
_peak_cpu = 0.0
_peak_rss = 0

# This function safely retrieves the resident set size (RSS) of a process.
# It handles exceptions that may occur if the process no longer exists or access is denied.
def _safe_rss(p):
    try:
        return p.memory_info().rss
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0

# This function primes the CPU usage counters to avoid initial spikes.
def _prime_cpu():
    # Prime the main process
    proc.cpu_percent(None)       
    
    # Prime all child processes to ensure accurate CPU usage tracking
    for c in proc.children(recursive=True): 
        
        # Prime each child process
        c.cpu_percent(None)  

# This function runs in a separate thread to continuously monitor CPU and RAM usage.
def _worker(interval=1.0):
    
    # Initialize peak CPU and RAM usage
    global _peak_cpu, _peak_rss
    
    _prime_cpu()
    while True:
        # Get current CPU and RAM usage
        cpu = proc.cpu_percent(None)
        
        # Sum CPU usage of all child processes
        cpu += sum(c.cpu_percent(None) for c in proc.children(recursive=True) if c.is_running())
        
        # Get current RAM usage
        rss = _safe_rss(proc) + sum(_safe_rss(c) for c in proc.children(recursive=True))
        
        # Update peak CPU and RAM usage
        _peak_cpu = max(_peak_cpu, cpu)
        _peak_rss = max(_peak_rss, rss)
        
        # Sleep for the specified interval before the next check
        time.sleep(interval)


# This function starts the peak monitoring thread and registers a cleanup function to report the peaks.
def start_peak_monitor(interval=1.0):
    threading.Thread(target=_worker, args=(interval,), daemon=True).start()
    atexit.register(_report_peaks)
    print(f"[monitor] tracking CPU/RAM every {interval}s")

def _report_peaks():
    logical_cores = psutil.cpu_count(logical=True)
    total_ram = psutil.virtual_memory().total

    # Normalize CPU usage to a percentage of total system capacity
    normalized_cpu = (_peak_cpu / (100 * logical_cores)) * 100
    ram_usage_pct = (_peak_rss / total_ram) * 100

    print("\n[PER-PROCESS MAX RESOURCE USAGE]")
    print(f"âœ… Peak CPU Usage: {normalized_cpu:.2f}% of total system capacity")
    print(f"âœ… Peak RAM Usage: {ram_usage_pct:.2f}% of total system memory")



data_dir = "data2"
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

#  Supporting Functions for Membership & Unlearning
def membership_prediction(model, data, labels, classifier):
    model.eval()
    with torch.no_grad():
        outputs = model(data)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
    preds = classifier.predict(probs)
    return int((preds == 1).sum()), int((preds == 0).sum())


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

# This function evaluates the model's accuracy on the provided data loader.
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

# posterior distribution from the SVHN test set.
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

    # Run the model to get logits
    model.eval()
    with torch.no_grad():
        outputs = model(images) # Get logits
        probs = torch.softmax(outputs, dim=1) # Get probabilities
        posterior_P = probs.mean(dim=0) # Normalize to get a distribution

    return posterior_P

# KL divergence between the model's output and a posterior distribution.
def compute_kl_divergence(logits_forget, posterior_P, mask_gradients,
                          penalty_weight=0.1, dynamic_penalty=1.0, eps=1e-8):

    probs_forget = torch.clamp(F.softmax(logits_forget, dim=1), min=eps, max=1.0 - eps)
    posterior = posterior_P.unsqueeze(0).expand_as(probs_forget) # Expand to match batch size
    kl_div = F.kl_div(probs_forget.log(), posterior, reduction='batchmean') # KL divergence
    
    # Compute L1 norm over model weights (simulating mask_gradients penalty)
    l1_norm = sum(p.abs().sum().item() for p in mask_gradients)  
    
    return kl_div + penalty_weight * dynamic_penalty * l1_norm


def compute_dynamic_penalty(model, D0_loader):
    
    # Compute the gradient norm for the model on a single batch from D0_loader
    model.eval()
    v_total = 0.0
    criterion = nn.CrossEntropyLoss()
    count = 0

    for images, labels in D0_loader:
        images = images.to(device)
        labels = labels.to(device)
        model.zero_grad() # Resetting gradients for each batch for accurate computation
        outputs = model(images)
        loss = criterion(outputs, labels) # Compute loss
        loss.backward()
        
        # Compute the gradient norm
        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None) 
        v_total += grad_norm
        count += 1

        break   # only use one batch (max_batches=1) to save memory on Pi

    return v_total / max(1, count)


def compute_mask_gradient_with_dynamic_penalty(model, forget_data, forget_labels,
                                              posterior_P, nonmember_data, D0_loader,
                                              epochs=1, lr=0.1, penalty_weight=0.1):

    # Wrap forget_data in a DataLoader for batching
    mask_gradients = [torch.zeros_like(p) for p in model.parameters()]
    v = compute_dynamic_penalty(model, D0_loader)
    optimizer = optim.LBFGS(model.parameters(), lr=lr)

    # Closure function for LBFGS optimizer
    def closure():
        optimizer.zero_grad() # Reset gradients
        logits_forget = model(forget_data)
        loss = compute_kl_divergence(logits_forget, posterior_P,
                                     mask_gradients, penalty_weight, v)

        loss.backward()

        return loss


    # Run the optimizer for the specified number of epochs
    for _ in range(epochs):
        optimizer.step(closure)
        with torch.no_grad():
            for i, p in enumerate(model.parameters()): # Accumulate gradients
                if p.grad is not None:
                    mask_gradients[i] += (p.grad.clone() / epochs)

    return mask_gradients


def should_abort_unlearning(model, forget_data, forget_labels, membership_clf,
                            min_threshold=0.01, max_threshold=0.2):

    BT, BF = membership_prediction(model, forget_data, forget_labels, membership_clf)
    AF, _ = membership_prediction(model, forget_data, forget_labels, membership_clf)
    forgetting_rate = (BF - AF) / BT if BT > 0 else 0.0
    dynamic_threshold = max(min_threshold, min(forgetting_rate * 0.5, max_threshold))

    print(f"Forgetting Rate: {forgetting_rate * 100:.2f}% "
          f"(Threshold: {dynamic_threshold * 100:.2f}%)")

    return forgetting_rate < dynamic_threshold


def apply_forsaken(model, forget_data, forget_labels, membership_clf,
                   nonmember_data, D0_loader,
                   epochs=2, lr=0.001, penalty_weight=2.0,
                   sample_size=200, batch_size=64, max_batches=1):

    posterior_P = sample_posterior_distribution(model, sample_size=sample_size)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    device = next(model.parameters()).device

    # Wrap forget_data in a DataLoader for batching
    forget_dataset = torch.utils.data.TensorDataset(forget_data, forget_labels)
    forget_loader = DataLoader(forget_dataset, batch_size=batch_size, shuffle=False)


    for epoch in range(epochs):
        print(f"\nIteration {epoch+1}/{epochs}...")
        model.train()
        optimizer.zero_grad()
        total_kl_loss = 0.0
        total_batches = 0
        
        for images, labels in forget_loader:
            images = images.to(device)
            logits_forget = model(images)
            v = compute_dynamic_penalty(model, D0_loader)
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

        # Evaluate forgetting
        BT, BF = membership_prediction(model, forget_data, forget_labels, membership_clf)
        AF, _ = membership_prediction(model, forget_data, forget_labels, membership_clf)
        forgetting_rate = (BF - AF) / BT if BT > 0 else 0.0

        print(f" Current Forgetting Rate: {forgetting_rate * 100:.2f}%")

        if should_abort_unlearning(model, forget_data, forget_labels, membership_clf,
                                   min_threshold=0.0, max_threshold=0.5):
            print(" Aborting this iteration due to low forgetting rate.\n")
            continue

        # Accumulate gradients using mask gradient simulation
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



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model, path="vgg16_cifar10.pth"):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {path}")
    return model


if __name__ == "__main__":
    start_time = time.time()
    
    model = CustomVGG16().to(device)
    original_model_path = "vgg16_cifar10_37.pth"
    model = load_model(model, path=original_model_path)
    start_peak_monitor(interval=1.0)

    # Evaluate BEFORE unlearning
    pre_unlearning_accuracy = evaluate_accuracy(model, test_loader)
    print(f"\nTest Accuracy BEFORE Unlearning: {pre_unlearning_accuracy:.2f}%")

    # Save original weights     
    torch.save(model.state_dict(), "vgg16_cifar10_38.pth")
    print("Original model weights saved.")

    # JIT compile and prepare classifier
    model = torch.jit.script(model)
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
    batch_size = 48
    forget_samples =2000
    nonmember_samples = 2000
    D0_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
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
        epochs=2,
        lr=0.0005,
        penalty_weight=3,
        sample_size=2000,
        batch_size=48,
        max_batches=1
    )

    # Evaluate AFTER unlearning
    post_unlearning_accuracy = evaluate_accuracy(model, test_loader)
    print(f"\nTest Accuracy AFTER Unlearning: {post_unlearning_accuracy:.2f}%")

    print(f"{'D0 Batch Size':}: {batch_size}")
    print(f"{'Forget Samples':}: {forget_samples}")
    print(f"{'Non Member Samples':}: {nonmember_samples}")

    if os.path.exists(original_model_path):
        os.remove(original_model_path)
        print(f"Deleted original model file: {original_model_path}")
        
    end_time = time.time()
    elapsed_time = (end_time - start_time)/60   
    print(f"\nTotal Execution Time: {elapsed_time:.2f} minutes")

