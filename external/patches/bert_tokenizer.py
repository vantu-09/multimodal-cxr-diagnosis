import pandas as pd
import torch
from tqdm import tqdm
from transformers import BertTokenizer


def get_impressions_from_csv(path):
    df = pd.read_csv(path)
    if 'Report Impression' in df.columns:
        imp = df['Report Impression']
    elif 'impression' in df.columns:
        imp = df['impression']
    else:
        imp = df.iloc[:, 1]
    imp = imp.fillna("").astype(str)
    return imp.tolist()


def tokenize(impressions, tokenizer):
    print("Tokenizing report impressions...")
    new_impressions = []
    for imp in tqdm(impressions):
        encoded = tokenizer(
            imp,
            padding='max_length',
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        new_impressions.append(encoded['input_ids'].squeeze(0))
    return torch.stack(new_impressions)