import os
import time
import json
import torch
import argparse
from tqdm import tqdm
from openai import OpenAI
from multiprocessing import Pool

from components.loaders.jsonl_loader import JsonLoader


def write_data_to_file(args):
    index, document = args
    response = None

    for i in range(10):
        try:
            response = get_answer(document)
            break
        except:
            time.sleep(5)

    if response:
        metadata = {
            'query': response,
            'document': document
        }

        if not os.path.exists('data/gen_gpt'):
            os.mkdir('data/gen_gpt')

        with open(f'data/gen_gpt/{index}.json', 'a', encoding='utf-8') as file:
            file.write(json.dumps(metadata, ensure_ascii=False, indent=4) + '\n')


def get_answer(document):
    prompt = f"""Bạn hãy đặt một câu hỏi có độ khó cao cho đoạn văn dưới đây.
                 Đoạn văn: {document}.
                 Câu hỏi:
            """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": prompt},
        ],
        temperature=1.0,
        top_p=1.0,
    )
    answer = response.choices[0].message.content

    return answer


def main(documents):
    documents = [(id, doc) for id, doc in enumerate(documents)]

    with Pool(processes=5) as p:
        max_iteration = len(documents)
        with tqdm(total=max_iteration) as pbar:
            for _ in p.imap_unordered(write_data_to_file, documents):
                pbar.update()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jsonl_path', default='data/rag/rag_data.jsonl', type=str)

    args = parser.parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'Running on {args.device}')

    jsonl_loader = JsonLoader(args=args)

    documents = jsonl_loader.load()

    print(f'Number of Documents: {len(documents)}')

    client = OpenAI(api_key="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")

    main(documents)
