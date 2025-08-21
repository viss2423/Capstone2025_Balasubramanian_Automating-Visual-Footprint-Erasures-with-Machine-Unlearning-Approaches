import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.manifold import TSNE
import joblib
import psutil
import threading
import time
from tensorflow.keras import mixed_precision
from tensorflow.keras.losses import KLDivergence
import sys
import os
import warnings
from contextlib import redirect_stderr
import io
import multiprocessing

# Mute logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

# Redirect TensorFlow C++ backend logs
stderr = io.StringIO()
with redirect_stderr(stderr):
    import tensorflow as tf
    
def augment(image):
    image = tf.image.random_flip_left_right(image)
    return image

def normalize(image):
    image = tf.cast(image, tf.float32) / 255.0
    return (image - CIFAR10_MEAN) / CIFAR10_STD

def preprocess_train(image, label):
    image = augment(image)
    image = normalize(image)
    return image, label

def preprocess_test(image, label):
    image = normalize(image)
    return image, label

cpu_log = []

def monitor_resources(interval=1.0):
    process = psutil.Process(os.getpid())
    num_cores = multiprocessing.cpu_count()
    process.cpu_percent(interval=None)  # prime the reading

    while monitoring:
        cpu_percent = process.cpu_percent(interval=None) / num_cores

        ram_bytes = process.memory_info().rss
        ram_total = psutil.virtual_memory().total
        ram_percent = (ram_bytes / ram_total) * 100

        cpu_log.append(cpu_percent)
        max_cpu[0] = max(max_cpu[0], cpu_percent)
        max_ram[0] = max(max_ram[0], ram_percent)

        time.sleep(interval)



custom_dir = "/home/vishal/Desktop/Unlearning/tensor/tensorflow_datasets"


def simulate_ood_data_stl10_tf(n_samples=5000):
    # Load STL-10 test set
    ds = tfds.load("stl10",data_dir=custom_dir, split="test", as_supervised=True)

    # Preprocess: resize and normalize
    ds = ds.map(lambda x, y: (
        (tf.image.resize(x, [32, 32]) / 255.0 - 0.5) / 0.5,  # Normalize to [-1, 1]
        y
    ))

    # Shuffle and sample n_samples
    ds = ds.shuffle(10000).take(n_samples).batch(n_samples)

    # Return single batch (Tensor)
    for forget_data, forget_labels in ds:
        print(" Sampled real-world non-member OOD data from STL-10.")
        return forget_data, forget_labels


def membership_prediction_tf(model, data, labels, classifier):
    # Run inference
    probs = model.predict(data, verbose=0)  # shape: (N, num_classes)

    # XGBoost expects NumPy arrays
    probs_np = np.array(probs)
    predictions = classifier.predict(probs_np)  # shape: (N,)

    # Compare predictions
    true_members = np.sum(predictions == 1)
    false_members = np.sum(predictions == 0)

    return int(true_members), int(false_members)

def sample_posterior_distribution_tf(model, sample_size=500):
    ds = tfds.load("svhn_cropped",data_dir=custom_dir, split="test", as_supervised=True)
    ds = ds.map(lambda x, y: (
        (tf.cast(x, tf.float32) / 255.0 - 0.5) / 0.5, y
    )).shuffle(10000).take(sample_size).batch(sample_size)

    for images, _ in ds:
        probs = model.predict(images, verbose=0)  # runs on default device (GPU if available)
        posterior_P = tf.reduce_mean(probs, axis=0)
        return posterior_P


def compute_kl_divergence_tf(logits_forget, posterior_P, penalty_weight=0.1, dynamic_penalty=1.0, eps=1e-8):
    # Convert logits to softmax probabilities
    probs_forget = tf.nn.softmax(logits_forget, axis=1)
    probs_forget = tf.clip_by_value(probs_forget, eps, 1.0 - eps)

    # Expand posterior_P if needed
    if len(posterior_P.shape) == 1:
        posterior_P = tf.expand_dims(posterior_P, axis=0)
        posterior_P = tf.repeat(posterior_P, tf.shape(probs_forget)[0], axis=0)

    # Compute KL divergence
    kld = KLDivergence()
    kl_div = kld(posterior_P, probs_forget)
    kl_div = tf.reduce_mean(kl_div)

    # Compute L1 norm over model weights (simulating mask_gradients penalty)
    l1_norm = tf.add_n([tf.reduce_sum(tf.abs(w)) for w in model.trainable_weights])

    # Total loss
    total_loss = kl_div + penalty_weight * dynamic_penalty * l1_norm
    return total_loss , l1_norm



def compute_mask_gradient_with_dynamic_penalty_tf(model, forget_data, forget_labels, posterior_P, nonmember_data,
                                                  D0_dataset, epochs=5, lr=0.1, penalty_weight=0.1):

    v = compute_dynamic_penalty_tf(model, D0_dataset, max_batches=1)
    optimizer = tf.keras.optimizers.SGD(learning_rate=lr)

    # Initialize mask gradients with zeros
    mask_gradients = [tf.zeros_like(var) for var in model.trainable_weights]

    # Create batched datasets
    forget_ds = tf.data.Dataset.from_tensor_slices((forget_data, forget_labels)).batch(64)
    nonmember_ds = tf.data.Dataset.from_tensor_slices(nonmember_data).batch(64)

    # Flatten datasets for consistent indexing
    forget_batches = list(forget_ds)
    nonmember_batches = list(nonmember_ds)

    for epoch in range(epochs):
        print(f"\n[Mask Gradient Epoch {epoch+1}/{epochs}]")
        for batch_forget, _ in forget_batches:
            for batch_nonmember in nonmember_batches:
                with tf.GradientTape() as tape:
                    logits_forget = model(batch_forget, training=True)
                    _ = model(batch_nonmember, training=True)

                    loss = compute_kl_divergence_tf(
                        logits_forget,
                        posterior_P,
                        penalty_weight=penalty_weight,
                        dynamic_penalty=v
                    )

                grads = tape.gradient(loss, model.trainable_weights)
                grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]

                # Accumulate gradients
                mask_gradients = [
                    mg + g / (epochs * len(forget_batches)) if g is not None else mg
                    for mg, g in zip(mask_gradients, grads)
                ]

                optimizer.apply_gradients(zip(grads, model.trainable_weights))

    return mask_gradients



def compute_dynamic_penalty_tf(model, D0_dataset, max_batches=5):
    v_total = 0.0
    count = 0
        
    # Iterate over D0 dataset
    for images, labels in D0_dataset.take(max_batches):
        with tf.GradientTape() as tape:
            # Forward pass
            logits = model(images, training=False)
            loss = tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
            loss = tf.reduce_mean(loss)

        grads = tape.gradient(loss, model.trainable_weights)

        # Normalize by mean absolute gradient per layer
        per_layer_means = [tf.reduce_mean(tf.abs(g)).numpy() for g in grads if g is not None]
        if per_layer_means:
            v_total += np.mean(per_layer_means)
            count += 1

    # Final normalized dynamic penalty
    return (v_total / count) if count > 0 else 0.0


def should_abort_unlearning_tf(BT, BF, AF, min_threshold=0.01, max_threshold=0.2):

    forgetting_rate = (BF - AF) / BT if BT > 0 else 0
    dynamic_threshold = max(min_threshold, min(forgetting_rate * 0.5, max_threshold))

    print(f"Forgetting Rate: {forgetting_rate * 100:.2f}% (Dynamic Threshold: {dynamic_threshold * 100:.2f}%)")

    return forgetting_rate < dynamic_threshold

def apply_forsaken_tf(model, forget_data, forget_labels, membership_clf, nonmember_data, D0_dataset,
                      epochs=5, lr=0.001, penalty_weight=2.0, min_threshold=0.01, max_threshold=0.2,
                      batch_size=64, sample_size=5000, max_batches=1 , clip_norm = 5.0):

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    forget_dataset = tf.data.Dataset.from_tensor_slices((forget_data, forget_labels)).batch(batch_size)

    # Estimate posterior over OOD samples
    posterior_P = sample_posterior_distribution_tf(model, sample_size=sample_size)

    for epoch in range(epochs):
        print(f"\nIteration {epoch + 1}/{epochs}...")
        total_kl_loss = 0.0
        total_mask_norm = 0.0
        num_batches = 0

        # Precompute dynamic penalty once per epoch
        v = compute_dynamic_penalty_tf(model, D0_dataset, max_batches=max_batches)

        # Accumulate gradients manually over batches
        accumulated_grads = [tf.zeros_like(w) for w in model.trainable_weights]

        for batch_idx, (batch_x, _) in enumerate(forget_dataset):
            if batch_idx >= max_batches:
                break

            with tf.GradientTape() as tape:
                logits_forget = model(batch_x, training=True)
                kl_loss, l1_norm = compute_kl_divergence_tf(
                    logits_forget=logits_forget,
                    posterior_P=posterior_P,
                    penalty_weight=penalty_weight,
                    dynamic_penalty=v
                )

            grads = tape.gradient(kl_loss, model.trainable_weights)

            mask_norm = tf.add_n([tf.reduce_sum(tf.abs(g)) for g in grads if g is not None])
            total_mask_norm += mask_norm.numpy()
            total_kl_loss += kl_loss.numpy()
            num_batches += 1

            for i, g in enumerate(grads):
                if g is not None:
                    accumulated_grads[i] += g

        # Average gradients across batches and apply
        averaged_grads = [g / num_batches for g in accumulated_grads]
        for i, var in enumerate(model.trainable_weights):
            if averaged_grads[i] is not None:
                clipped_grad = tf.clip_by_norm(averaged_grads[i], clip_norm)
                var.assign_sub(lr * clipped_grad)

        # Compute forgetting rate
        BT, BF = membership_prediction_tf(model, forget_data, forget_labels, membership_clf)
        AF, _ = membership_prediction_tf(model, forget_data, forget_labels, membership_clf)
        forgetting_rate = (BF - AF) / BT if BT > 0 else 0
        print(f" Forgetting Rate: {forgetting_rate * 100:.2f}%")

        if should_abort_unlearning_tf(BT , BF, AF, min_threshold=min_threshold, max_threshold=max_threshold):
            print(" Forgetting rate below threshold. Abandoning current iteration.\n")
            continue

        # Apply refined neuron-masking gradients
        accumulated_gradients = compute_mask_gradient_with_dynamic_penalty_tf(
            model=model,
            forget_data=forget_data,
            forget_labels=forget_labels,
            posterior_P=posterior_P,
            nonmember_data=nonmember_data,
            D0_dataset=D0_dataset,
            epochs=epochs,
            lr=lr,
            penalty_weight=penalty_weight
        )

        for i, var in enumerate(model.trainable_weights):
            if accumulated_gradients[i] is not None:
                var.assign_sub(lr * accumulated_gradients[i])  # Simulated mask gradient step

        print(f"Iteration {epoch + 1} completed. Avg KL Loss: {total_kl_loss / num_batches:.4f}, "
              f"Dynamic Penalty: {v:.4f}, Mask Gradient L1 Norm: {total_mask_norm:.2f}")
        print(f"  Batch KL Loss: {kl_loss.numpy():.4f}, L1 Norm: {l1_norm.numpy():.2f}")

    print("\nForsaken unlearning completed.")

    # End of apply_forsaken_tf
    print("\n Unlearning Configuration Summary:")
    print(f"{'Batch Size'}: {batch_size}")
    print(f"{'Sample Size'}: {sample_size}")
    print(f"{'Penalty Weight'}: {penalty_weight}")
    print(f"{'Epochs Dynamic Penalty'}: {epochs}")
    print(f"{'Lr'}: {lr}")
    print(f"{'Max Batches'}: {max_batches}")
    print(f"{'Unlearning Epochs'}: {epochs}")

def evaluate_accuracy_tf(model, dataset):
    total = 0
    correct = 0

    for images, labels in dataset:
        predictions = model(images, training=False)
        predicted_labels = tf.argmax(predictions, axis=1)
        correct += tf.reduce_sum(tf.cast(predicted_labels == labels, tf.int32)).numpy()
        total += labels.shape[0]

    accuracy = 100 * correct / total
    return accuracy

if __name__ == "__main__":
    start_time = time.time()

    # Normalization constants for CIFAR-10
    # Normalization helps stabilize training and improve convergence
    CIFAR10_MEAN = tf.constant([0.4914, 0.4822, 0.4465], dtype=tf.float32) 
    CIFAR10_STD = tf.constant([0.2023, 0.1994, 0.2010], dtype=tf.float32)

    monitoring = True
    max_cpu = [0.0]
    max_ram = [0.0]

    monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
    monitor_thread.start()

    batch_size = 64
    train_ds = (
        tfds.load("cifar10",data_dir=custom_dir, split="train", as_supervised=True)
        .shuffle(50000)
        .map(preprocess_train, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tfds.load("cifar10",data_dir=custom_dir, split="test", as_supervised=True)
        .map(preprocess_test, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Clear any old TF graphs/sessions
    # This is done to avoid memory leaks in interactive environments
    tf.keras.backend.clear_session()

    # Dont grab all GPU memory on startup
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            print(e)

    # Mixed precision
    mixed_precision.set_global_policy("mixed_float16")

    # Safe single-GPU strategy
    strategy = tf.distribute.OneDeviceStrategy(device="/GPU:0")

    # Load model (outside scope, no optimizer)
    original_model_path = "vgg16_baseline_18.keras"
    model = tf.keras.models.load_model( original_model_path , compile=False)
    print("Model loaded")

    # Save baseline ONCE if not already saved
    baseline_path = "vgg16_baseline_19.keras"
    if not os.path.exists(baseline_path):
        model.save(baseline_path, include_optimizer=False)
        print(f"Baseline model saved at: {baseline_path}")
    else:
        print(f"Baseline already exists at: {baseline_path} (not overwritten)")

    # Load classifier
    membership_clf = joblib.load("membership_classifier_xgb.pkl")

    # Load OOD data
    forget_samples = 1000
    nonmember_samples = 1000
    forget_data, forget_labels = simulate_ood_data_stl10_tf(n_samples=forget_samples)
    nonmember_data, _ = simulate_ood_data_stl10_tf(n_samples=nonmember_samples)

    # Load dataset
    def preprocess(example):
        x = tf.cast(example['image'], tf.float32) / 255.0
        x = (x - 0.5) / 0.5
        return x, example['label']

    D0_dataset = tfds.load("cifar10",data_dir=custom_dir, split="train", shuffle_files=True)
    batch_size = 32
    D0_dataset = (
        D0_dataset
        .map(preprocess)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Compile model inside scope
    with strategy.scope():
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            metrics=["accuracy"]
        )

    # Evaluate BEFORE unlearning
    loss_before, acc_before = model.evaluate(test_ds, verbose=0)
    print(f"Test Accuracy BEFORE Unlearning: {acc_before * 100:.2f}%")


    # Run Forsaken unlearning
    apply_forsaken_tf(
        model,
        forget_data, forget_labels,
        membership_clf,
        nonmember_data,
        D0_dataset,
        epochs=2,
        lr=3e-7,
        batch_size=32,
        penalty_weight=5e-10,
        min_threshold=0.05,
        max_threshold=0.3,
        sample_size=1000,
        max_batches=4,
        clip_norm=3.0
    )
    
    try:
        loss_after, acc_after = model.evaluate(test_ds, verbose=0)
        print(f"Test Accuracy AFTER Unlearning: {acc_after * 100:.2f}%")
    except Exception as e:
        print("Error during post-unlearning evaluation:", e)


    print(f"{'Forget Samples'}: {forget_samples}")
    print(f"{'Nonmember Samples'}: {nonmember_samples}")
    print(f"{'D0 Batch size'}: {batch_size}")

    monitoring = False
    monitor_thread.join()
    print("\nForsaken unlearning complete.")
    print(f"Max CPU Usage (this script): {max_cpu[0]:.2f}%")
    print(f"Max RAM Usage (this script): {max_ram[0]:.2f}%")


    # Load baseline model
    baseline_model = tf.keras.models.load_model(baseline_path, compile=False)

    # Extract weights
    baseline_weights = baseline_model.get_weights()
    new_weights = model.get_weights()

    if os.path.exists(original_model_path):
        os.remove(original_model_path)
        print(f"Deleted original model file: {original_model_path}")
    else:
        print(f"No original model file found at: {original_model_path}")
    
    end_time = time.time()
    elapsed_minutes = (end_time - start_time) / 60
    print(f"\n Total Execution Time: {elapsed_minutes:.2f} minutes")



