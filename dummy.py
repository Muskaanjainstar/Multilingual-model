"""
Multilingual Sentiment Project scaffold (generator file)

This single Python file is intentionally executable and will write the project
files to disk when run. That avoids syntax errors caused by non-code README
text being interpreted by Python.

Usage:
    python generate_project.py --out-dir ./multilingual-sentiment

After running, you will have the repository structure and scripts created on disk.
"""

import os
import argparse

FILES = {
    'README.md': """# Multilingual Sentiment Analysis (XLM-R)

This project trains a multilingual sentiment classifier for English, French,
Hindi, Spanish, and Arabic.

Quick start:
1. Create virtual environment: `python -m venv venv && source venv/bin/activate`
2. Install deps: `pip install -r requirements.txt`
3. Download datasets: `python scripts/download_datasets.py`
4. Merge + preprocess: `python scripts/merge_preprocess.py --data-dir data --out data/merged.csv`
5. Train: `python src/train.py --data-file data/merged.csv --output-dir checkpoints/xlmr-base`
6. Evaluate: `python src/evaluate.py --model-dir checkpoints/xlmr-base --data-file data/merged.csv`
7. Run demo: `streamlit run src/streamlit_app.py`

Outputs:
- `data/merged.csv` - cleaned dataset
- `checkpoints/` - model directory
- `reports/results.json` - evaluation metrics

License: MIT
""",

    'requirements.txt': """transformers>=4.30.0
datasets>=2.10.0
sentencepiece
scikit-learn
pandas
numpy
torch>=1.12
torchvision
accelerate
evaluate
streamlit
langdetect
tqdm
label-studio-sdk
pytest
""",

    'scripts/download_datasets.py': """#!/usr/bin/env python3
"""
Download example public datasets from Hugging Face and save per-language CSVs.
This script intentionally keeps dataset names as placeholders; replace them
with real dataset IDs if you want to fetch live data.
"""
import argparse
import os
import pandas as pd

try:
    from datasets import load_dataset
except Exception:
    load_dataset = None

LANG_DATASETS = {
    'english': [("sentiment140", None), ("imdb", None)],
    'french': [("allocine", None)],
    'spanish': [("tass", None)],
    'hindi': [("iitm/datasets", None)],
    'arabic': [("lad/test", None)],
}

TEXT_COL_CANDIDATES = ("text", "content", "tweet", "review")


def simple_extract(ds, candidates=TEXT_COL_CANDIDATES):
    for c in candidates:
        if c in ds.column_names:
            return c
    return ds.column_names[0]


def main(out_dir, languages):
    os.makedirs(out_dir, exist_ok=True)
    if load_dataset is None:
        print("datasets library not available. Install via `pip install datasets`")
        return

    for lang in languages:
        rows = []
        for name, _ in LANG_DATASETS.get(lang, []):
            try:
                ds = load_dataset(name)
            except Exception as e:
                print(f"Could not load {name}: {e}")
                continue
            for split in ds.keys():
                part = ds[split]
                text_col = simple_extract(part)
                label_col = None
                for c in ("label", "sentiment", "rating"):
                    if c in part.column_names:
                        label_col = c
                        break
                # take a small sample to avoid huge downloads
                n = min(20000, len(part))
                for ex in part.select(range(n)).to_dicts():
                    text = ex.get(text_col)
                    label = ex.get(label_col)
                    if text is None:
                        continue
                    rows.append({"text": str(text), "label": label, "language": lang})
        if rows:
            df = pd.DataFrame(rows)
            out_path = os.path.join(out_dir, f"{lang}.csv")
            df.to_csv(out_path, index=False)
            print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='data', help='output directory for CSVs')
    parser.add_argument('--languages', nargs='+', default=['english', 'french', 'hindi', 'spanish', 'arabic'])
    args = parser.parse_args()
    main(args.out_dir, args.languages)
""",

    'scripts/merge_preprocess.py': """#!/usr/bin/env python3
"""
Merge CSVs under data/, clean text, normalize labels to 0/1/2 and save merged CSV.
"""
import argparse
import os
import re
import pandas as pd

LABEL_MAP = {
    'negative': 0,
    'neutral': 1,
    'positive': 2,
    0: 0,
    1: 1,
    2: 2,
    3: 2,
}


def clean_text(s):
    s = str(s)
    s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r'@\w+', ' ', s)
    s = re.sub(r'#\w+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def normalize_label(raw):
    if pd.isna(raw):
        return None
    if isinstance(raw, str):
        v = raw.lower()
        if 'neg' in v:
            return 0
        if 'neu' in v:
            return 1
        if 'pos' in v:
            return 2
        try:
            return LABEL_MAP.get(int(v))
        except Exception:
            return None
    return LABEL_MAP.get(raw)


def main(data_dir, out_file, cap=5000):
    rows = []
    for fname in os.listdir(data_dir):
        if not fname.endswith('.csv'):
            continue
        df = pd.read_csv(os.path.join(data_dir, fname))
        for _, r in df.iterrows():
            text = r.get('text') or r.get('content') or r.get('tweet') or ''
            lang = r.get('language') or os.path.splitext(fname)[0]
            lab = normalize_label(r.get('label'))
            text = clean_text(text)
            if not text or lab is None:
                continue
            rows.append({'text': text, 'language': lang, 'label': int(lab)})
    if not rows:
        print('No rows found in data directory')
        return
    merged = pd.DataFrame(rows)
    targets = ['english', 'french', 'hindi', 'spanish', 'arabic']
    merged = merged[merged['language'].isin(targets)]
    out_rows = []
    for lang in targets:
        part = merged[merged['language'] == lang]
        if len(part) == 0:
            print(f'Warning: no data for {lang}')
            continue
        if len(part) > cap:
            part = part.sample(cap, random_state=42)
        out_rows.append(part)
    final = pd.concat(out_rows, ignore_index=True)
    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    final.to_csv(out_file, index=False)
    print(f'Wrote {out_file} with {len(final)} rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out', default='data/merged.csv')
    args = parser.parse_args()
    main(args.data_dir, args.out)
""",

    'scripts/make_splits.py': """#!/usr/bin/env python3
"""
Create train/val/test splits from merged CSV.
"""
import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def main(in_file, out_dir):
    df = pd.read_csv(in_file)
    train, test = train_test_split(df, test_size=0.1, stratify=df['label'], random_state=42)
    train, val = train_test_split(train, test_size=0.11, stratify=train['label'], random_state=42)
    os.makedirs(out_dir, exist_ok=True)
    train.to_csv(os.path.join(out_dir, 'train.csv'), index=False)
    val.to_csv(os.path.join(out_dir, 'val.csv'), index=False)
    test.to_csv(os.path.join(out_dir, 'test.csv'), index=False)
    print('Saved splits to', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-file', default='data/merged.csv')
    parser.add_argument('--out-dir', default='data/splits')
    args = parser.parse_args()
    main(args.in_file, args.out_dir)
""",

    'src/utils.py': """import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

class SentimentDataset(Dataset):
    def __init__(self, df, tokenizer_name='xlm-roberta-base', max_len=128):
        self.texts = df['text'].tolist()
        self.labels = df['label'].astype(int).tolist()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item
""",

    'src/train.py': """#!/usr/bin/env python3
"""
Fine-tune XLM-R using HuggingFace Trainer for multiclass sentiment.
"""
import argparse
import pandas as pd
from datasets import load_metric
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer


def compute_metrics(p):
    from datasets import load_metric
    metric_acc = load_metric('accuracy')
    metric_f1 = load_metric('f1')
    preds = p.predictions.argmax(-1)
    labels = p.label_ids
    acc = metric_acc.compute(predictions=preds, references=labels)['accuracy']
    f1_macro = metric_f1.compute(predictions=preds, references=labels, average='macro')['f1']
    return {'accuracy': acc, 'f1_macro': f1_macro}


def main(data_file, model_name, output_dir, epochs, batch_size, lr):
    df = pd.read_csv(data_file)
    from datasets import Dataset
    ds = Dataset.from_pandas(df)
    ds = ds.train_test_split(test_size=0.1, stratify_by_column='label')
    token = AutoTokenizer.from_pretrained(model_name)

    def preprocess(examples):
        return token(examples['text'], truncation=True, padding='max_length', max_length=128)

    tokenized_train = ds['train'].map(preprocess, batched=True)
    tokenized_val = ds['test'].map(preprocess, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='f1_macro',
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    print('Training complete. Model saved to', output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-file', default='data/merged.csv')
    parser.add_argument('--model-name', default='xlm-roberta-base')
    parser.add_argument('--output-dir', default='checkpoints/xlmr-base')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    args = parser.parse_args()
    main(args.data_file, args.model_name, args.output_dir, args.epochs, args.batch_size, args.lr)
""",

    'src/evaluate.py': """#!/usr/bin/env python3
"""
Simple evaluation script that loads a saved model and writes a classification report.
"""
import argparse
import pandas as pd
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import classification_report


def predict(model, tokenizer, texts, batch=32, device='cpu'):
    model.to(device)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            batch_texts = texts[i:i+batch]
            enc = tokenizer(batch_texts, truncation=True, padding=True, return_tensors='pt', max_length=128)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            p = out.logits.argmax(-1).cpu().numpy().tolist()
            preds.extend(p)
    return preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default='checkpoints/xlmr-base')
    parser.add_argument('--data-file', default='data/merged.csv')
    args = parser.parse_args()

    df = pd.read_csv(args.data_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    preds = predict(model, tokenizer, df['text'].tolist(), device='cuda' if torch.cuda.is_available() else 'cpu')
    report = classification_report(df['label'].tolist(), preds, target_names=['neg', 'neu', 'pos'], output_dict=True)
    os.makedirs('reports', exist_ok=True)
    with open('reports/results.json', 'w') as f:
        json.dump(report, f, indent=2)
    print('Saved report to reports/results.json')
""",

    'src/streamlit_app.py': """#!/usr/bin/env python3
"""
Minimal Streamlit demo to load a model and run predictions.
"""
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

st.set_page_config(page_title='Multilingual Sentiment Demo')
st.title('Multilingual Sentiment (XLM-R)')

model_dir = st.text_input('Model dir', 'checkpoints/xlmr-base')
if st.button('Load model'):
    with st.spinner('Loading...'):
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        st.session_state['tokenizer'] = tokenizer
        st.session_state['model'] = model
        st.success('Model loaded')

text = st.text_area('Enter text (one or multiple sentences)')
if st.button('Predict'):
    tokenizer = st.session_state.get('tokenizer', None)
    model = st.session_state.get('model', None)
    if tokenizer is None or model is None:
        st.error('Load a model first')
    else:
        enc = tokenizer([text], truncation=True, padding=True, return_tensors='pt', max_length=128)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        lab = out.logits.argmax(-1).item()
        label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
        st.write('Prediction:', label_map.get(lab))
""",

    'tests/test_merge_preprocess.py': """import os
import pandas as pd
from scripts.merge_preprocess import clean_text, normalize_label


def test_clean_text():
    s = 'Visit http://example.com @user #tag'
    out = clean_text(s)
    assert 'http' not in out and '@' not in out and '#' not in out


def test_normalize_label():
    assert normalize_label('positive') == 2
    assert normalize_label('neg') == 0
    assert normalize_label(1) == 1
""",

    'tests/test_utils.py': """import pandas as pd
from src.utils import SentimentDataset


def test_sentiment_dataset():
    df = pd.DataFrame({'text': ['hello', 'world'], 'label': [2, 0]})
    ds = SentimentDataset(df)
    assert len(ds) == 2
    item = ds[0]
    assert 'input_ids' in item and 'labels' in item
""",
}


def write_files(base_dir):
    for path, content in FILES.items():
        full = os.path.join(base_dir, path)
        d = os.path.dirname(full)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        with open(full, 'w', encoding='utf-8') as f:
            f.write(content)
    print(f'Wrote {len(FILES)} files to {base_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='multilingual-sentiment')
    args = parser.parse_args()
    write_files(args.out_dir)
