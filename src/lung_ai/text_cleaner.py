import os
import re
import pandas as pd


def clean_medical_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'["\[\]]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def prepare_chexbert_csv(input_path: str, output_path: str) -> str:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {input_path}")

    if input_path.endswith('.csv'):
        df = pd.read_csv(input_path)
    elif input_path.endswith('.parquet'):
        df = pd.read_parquet(input_path)
    else:
        raise ValueError("Định dạng file không hỗ trợ! Vui lòng dùng .csv hoặc .parquet")

    col_id, col_text = None, None
    for col in df.columns:
        if col.lower() in ['subject_id', 'subjectid', 'id']:
            col_id = col
        if col.lower() in ['report impression', 'impression', 'text', 'report', 'findings', 'description']:
            col_text = col

    if not col_id or not col_text:
        col_id = 'subject_id' if 'subject_id' in df.columns else df.columns[0]
        col_text = 'text' if 'text' in df.columns else df.columns[1]

    print(f"[Data] Sử dụng cột định danh: '{col_id}' | cột văn bản: '{col_text}'")

    df_filtered = df[[col_id, col_text]].copy()
    df_filtered.columns = ['subject_id', 'Report Impression']
    df_filtered['Report Impression'] = df_filtered['Report Impression'].apply(clean_medical_text)

    initial_len = len(df_filtered)
    df_filtered = df_filtered[df_filtered['Report Impression'] != ""]
    if initial_len != len(df_filtered):
        print(f"[Data] Đã loại bỏ {initial_len - len(df_filtered)} dòng trống.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_filtered.to_csv(output_path, index=False)
    print(f"[Data] Đã lưu dữ liệu sạch tại: {output_path}")
    return output_path