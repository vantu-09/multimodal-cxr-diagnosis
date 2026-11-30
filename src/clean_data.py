import os
import re
from glob import glob
from tqdm import tqdm
import pandas as pd


# 1. Hàm Regex để bóc tách INDICATION (và CLINICAL HISTORY nếu có)
def extract_indication(text):
  pattern = (
      r'(?:INDICATION|CLINICAL HISTORY|HISTORY):\s*(.*?)(?=\n\s*(?:TECHNIQUE|COMPARISON|FINDINGS|IMPRESSION|REASON'
      r' FOR EXAM|PROCEDURE|$)|\Z)'
  )
  match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
  if match:
    indication_text = match.group(1).strip()
    # Làm sạch xuống dòng thừa, khoảng trắng thừa
    indication_text = re.sub(r'\s+', ' ', indication_text)
    return indication_text
  return ''


# 2. Quét toàn bộ các file .txt trong thư mục dataset
REPORTS_DIR = '../../mimic-cxr-dataset/mimic-cxr-reports/files'

report_files = glob(f'{REPORTS_DIR}/**/*.txt', recursive=True)
print(f'Tìm thấy tổng cộng: {len(report_files)} file báo cáo.')

extracted_data = []

for file_path in tqdm(report_files, desc='Đang trích xuất Indication'):
  filename = os.path.basename(file_path)
  study_id_str = filename.replace('.txt', '').replace('s', '')

  parent_dir = os.path.basename(os.path.dirname(file_path))
  subject_id_str = parent_dir.replace('p', '')

  try:
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
      content = f.read()

    indication = extract_indication(content)

    extracted_data.append({
        'subject_id': int(subject_id_str),
        'study_id': int(study_id_str),
        'Indication': indication,
    })
  except Exception as e:
    continue

df_indication = pd.DataFrame(extracted_data)

# 3. Đọc file nhãn hiện tại và gộp (Merge)
df_label = pd.read_csv('../../mimic_cxr_chexbert_final.csv')

if 'study_id' in df_label.columns:
  df_merged = pd.merge(
      df_label, df_indication, on=['subject_id', 'study_id'], how='left'
  )
else:

  df_merged = pd.merge(df_label, df_indication, on='subject_id', how='left')

if 'Report Impression' in df_merged.columns:
  df_merged = df_merged.drop(columns=['Report Impression'])

df_merged['Indication'] = df_merged['Indication'].fillna('No clinical history provided')
df_merged['Indication'] = df_merged['Indication'].replace('', 'No clinical history provided')

df_merged.to_csv('mimic_cxr_multimodal_clean.csv', index=False)
print('Đã xử lý xong! File mới: mimic_cxr_multimodal_clean.csv')