import tensorflow_datasets as tfds

DATASETS = ["cifar10", "stl10", "svhn_cropped"]
SPLITS = ["train", "test"]
DATA_DIR = "/home/vishal/tensorflow_datasets"

def download_all():
    for dataset in DATASETS:
        for split in SPLITS:
            try:
                print(f" Downloading {dataset}:{split}")
                tfds.load(dataset, split=split, data_dir=DATA_DIR, download=True, try_gcs=False)
                print(f"{dataset}:{split} downloaded successfully.\n")
            except Exception as e:
                print(f" Failed to download {dataset}:{split} — {e}")

if __name__ == "__main__":
    download_all()

