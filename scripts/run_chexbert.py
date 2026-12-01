import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
import yaml

from lung_ai.text_cleaner import prepare_chexbert_csv

# Tự động xác định thư mục gốc dự án (multimodal-cxr-diagnosis)
ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


def setup_chexbert(cfg: dict) -> None:
    repo_dir = resolve_path(cfg["chexbert"]["repo_dir"])
    ckpt_path = resolve_path(cfg["chexbert"]["checkpoint_path"])
    patch_file = resolve_path(cfg["chexbert"]["patch_tokenizer_path"])

    # 1. Clone CheXbert vào eternal/CheXbert nếu chưa có
    if not repo_dir.exists():
        print(f"[Setup] Đang clone CheXbert vào {repo_dir}...")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", str(cfg["chexbert"]["repo_url"]), str(repo_dir)],
            check=True,
        )

    # 2. Tải weights nếu chưa tồn tại
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_path.exists():
        print("[Setup] Đang tải trọng số chexbert.pth từ Hugging Face...")
        urllib.request.urlretrieve(str(cfg["chexbert"]["weights_url"]), str(ckpt_path))

    # 3. Copy bản vá từ eternal/patches/bert_tokenizer.py đè vào eternal/CheXbert/src/
    target_tokenizer = repo_dir / "src" / "bert_tokenizer.py"
    shutil.copyfile(str(patch_file), str(target_tokenizer))
    print("[Setup] Đã áp dụng bản vá bert_tokenizer.py.")


def run_labeling(cfg: dict, cleaned_csv_path: str) -> None:
    chexbert_src_dir = resolve_path(cfg["chexbert"]["repo_dir"]) / "src"
    abs_csv_path = resolve_path(cleaned_csv_path)
    abs_out_dir = resolve_path(cfg["data"]["output_dir"])
    abs_ckpt_path = resolve_path(cfg["chexbert"]["checkpoint_path"])

    abs_out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "label.py",
        f"-d={abs_csv_path}",
        f"-o={abs_out_dir}",
        f"-c={abs_ckpt_path}",
    ]
    print("[Run] Đang chạy CheXbert labeling...")
    # Đặt cwd=chexbert_src_dir để Python ưu tiên import thư mục datasets nội bộ của CheXbert
    subprocess.run(cmd, cwd=str(chexbert_src_dir), check=True)
    print(f"[Done] Hoàn tất gán nhãn. Kết quả lưu tại: {abs_out_dir / 'labeled_reports.csv'}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline tiền xử lý và gán nhãn CheXbert")
    parser.add_argument(
        "--config",
        type=str,
        default="Configs/Chexbert.yaml",
        help="Đường dẫn file config",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    setup_chexbert(cfg)

    raw_input = str(resolve_path(cfg["data"]["raw_input_path"]))
    cleaned_output = str(resolve_path(cfg["data"]["cleaned_csv_path"]))

    cleaned_csv = prepare_chexbert_csv(
        input_path=raw_input,
        output_path=cleaned_output,
    )
    run_labeling(cfg, cleaned_csv)


if __name__ == "__main__":
    main()