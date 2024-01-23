import torch
import numpy as np
from tqdm import tqdm
from utils.io import load_jsonl, write_jsonl
from transformers import AutoTokenizer, AutoModel

from components.models.module import cosine_scores
from components.loaders.utils import convert_text_to_features

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Running on {device}')

tokenizer = AutoTokenizer.from_pretrained('VoVanPhuc/sup-SimCSE-VietNamese-phobert-base')
model = AutoModel.from_pretrained('VoVanPhuc/sup-SimCSE-VietNamese-phobert-base').to(device)

data = load_jsonl(file_path='data/train/data_negative.jsonl')

final = []

for i in tqdm(range(0, len(data), 1000)):
    start = i
    end = i + 1000

    corpus = data[start:end]

    queries, documents = [], []
    batch_input_ids_queries, batch_input_ids_documents = [], []
    batch_attention_mask_queries, batch_attention_mask_documents = [], []

    for metadata in corpus:
        queries.append(metadata['query'])
        documents.append(metadata['document'])

    for query in queries:
        input_ids, attention_mask = convert_text_to_features(
            text=query,
            tokenizer=tokenizer,
            max_seq_len=64
        )

        batch_input_ids_queries.append(input_ids)
        batch_attention_mask_queries.append(attention_mask)

    for doc in documents:
        input_ids, attention_mask = convert_text_to_features(
            text=doc,
            tokenizer=tokenizer,
            max_seq_len=256
        )

        batch_input_ids_documents.append(input_ids)
        batch_attention_mask_documents.append(attention_mask)

    batch_input_ids_queries = torch.tensor(batch_input_ids_queries, dtype=torch.long).to(device)
    batch_attention_mask_queries = torch.tensor(batch_attention_mask_queries, dtype=torch.long).to(device)

    batch_input_ids_documents = torch.tensor(batch_input_ids_documents, dtype=torch.long).to(device)
    batch_attention_mask_documents = torch.tensor(batch_attention_mask_documents, dtype=torch.long).to(device)

    with torch.no_grad():
        inputs_queries = {
            'input_ids': batch_input_ids_queries,
            'attention_mask': batch_attention_mask_queries
        }

        inputs_documents = {
            'input_ids': batch_input_ids_documents,
            'attention_mask': batch_attention_mask_documents
        }

        outputs_queries = model(**inputs_queries, output_hidden_states=True, return_dict=True).pooler_output
        outputs_documents = model(**inputs_documents, output_hidden_states=True, return_dict=True).pooler_output

    scores = cosine_scores(outputs_queries, outputs_documents)

    for id, score in enumerate(scores):
        score = score.tolist()

        query = queries[id]
        document = documents[id]

        ind = np.argsort(score)[-20:][::-1]
        preds = list(map(documents.__getitem__, ind))

        try:
            preds.remove(document)
        except:
            print('Document not in list')

        negative = preds[:4]

        for doc in negative:
            result = {
                'query': query,
                'document': document,
                'negative': doc
            }

            final.append(result)

print(len(final))
write_jsonl(file_path='data_M11.jsonl', data=data)
