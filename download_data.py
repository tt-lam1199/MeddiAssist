import os
import subprocess

def download_dataset(dataset_name: str, output_path: str) -> None:
    os.makedirs(output_path, exist_ok=True)

    command = [
        "kaggle", "datasets", "download",
        "-d", dataset_name,
        "-p", output_path,
        "--unzip"
    ]

    try:
        subprocess.run(command, check=True)
        print(f"Downloaded {dataset_name} to {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"Failed to download {dataset_name}: {e}")

if __name__ == "__main__":
    download_dataset(
        "dhivyeshrk/diseases-and-symptoms-dataset",
        "data/raw/disease_symptom"
    )

    download_dataset(
        "nailasrivastava/drugs-side-effects-and-medical-conditions",
        "data/raw/drugs"
    )