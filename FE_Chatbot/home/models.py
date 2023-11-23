import re
import json
import torch
import chromadb
from rank_bm25 import BM25Okapi
from pyvi.ViTokenizer import tokenize
from transformers import AutoModel, AutoTokenizer

vowel = [
    ["a", "à", "á", "ả", "ã", "ạ", "a"],
    ["ă", "ằ", "ắ", "ẳ", "ẵ", "ặ", "aw"],
    ["â", "ầ", "ấ", "ẩ", "ẫ", "ậ", "aa"],
    ["e", "è", "é", "ẻ", "ẽ", "ẹ", "e"],
    ["ê", "ề", "ế", "ể", "ễ", "ệ", "ee"],
    ["i", "ì", "í", "ỉ", "ĩ", "ị", "i"],
    ["o", "ò", "ó", "ỏ", "õ", "ọ", "o"],
    ["ô", "ồ", "ố", "ổ", "ỗ", "ộ", "oo"],
    ["ơ", "ờ", "ớ", "ở", "ỡ", "ợ", "ow"],
    ["u", "ù", "ú", "ủ", "ũ", "ụ", "u"],
    ["ư", "ừ", "ứ", "ử", "ữ", "ự", "uw"],
    ["y", "ỳ", "ý", "ỷ", "ỹ", "ỵ", "y"],
]

vowel_to_idx = {}
for i in range(len(vowel)):
    for j in range(len(vowel[i]) - 1):
        vowel_to_idx[vowel[i][j]] = (i, j)


def load_jsonl(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def preprocessing(text):
    text = text.lower()
    text = text.replace('tui', 'tôi')
    text = text.replace('lệ phí', 'học phí')
    text = text.replace('toefl', 'abcdxyz')
    text = text.replace('ielts', 'jqkjqk')
    text = text.replace('web đăng ký', 'web đăng ký web đăng ký')
    text = text.replace('tool', 'tun tun')
    text = text.replace('cải thiện', 'caithien')
    text = text.replace('tín chỉ', 'tinchi')
    text = text.replace('đăng ký', 'dangky')
    punctuation = "[\".?!#$%&'()*+,:;<=>@[\\]^`{|}~]“”"
    text = text.translate(str.maketrans(' ', ' ', punctuation))

    # remove duplicate space
    text = re.sub(r"\s+", " ", text)
    return text


def load_data(file_path, col_meta):
    data = load_jsonl(file_path)
    results = []
    for sentence in data:
        results.append(sentence[col_meta])

    return results


class BM25:
    def __init__(self):
        self.questions = load_data(file_path="/u02/hoaf13/namnp/QA_PTIT/data/data.jsonl", col_meta='query')
        self.documents = load_data(file_path="/u02/hoaf13/namnp/QA_PTIT/data/data.jsonl",
                                   col_meta='document')
        self.corpus = list(map(preprocessing, self.questions))

        self.trans = dict(zip(self.corpus, self.documents))
        self.tokenize_corpus = list(map(tokenize, self.corpus))
        self.bm25 = BM25Okapi([doc.split() for doc in self.tokenize_corpus])

    def search(self, query):
        tokenize_query = tokenize(preprocessing(query)).split()

        results = self.bm25.get_top_n(tokenize_query, self.corpus, n=1)[0]

        return self.trans[results]


class Chromadb:
    def __init__(self):
        self.questions = load_data(file_path="/u02/hoaf13/namnp/QA_PTIT/data/data.jsonl", col_meta='query')
        self.documents = load_data(file_path="/u02/hoaf13/namnp/QA_PTIT/data/data.jsonl",
                                   col_meta='document')

        self.tokenizer = AutoTokenizer.from_pretrained('keepitreal/vietnamese-sbert')
        self.model = AutoModel.from_pretrained('keepitreal/vietnamese-sbert')

        self.client = chromadb.Client()
        self.client = self.client.get_or_create_collection(name="chatbot")

    def add_document(self):
        questions = [tokenize(preprocessing(query)) for query in self.questions]
        inputs = self.tokenizer(questions, padding=True, truncation=True, return_tensors="pt")

        with torch.no_grad():
            self.embeddings = self.model(**inputs, output_hidden_states=True, return_dict=True).pooler_output

        self.embeddings = [list(embedding) for embedding in self.embeddings]
        self.embeddings = [list(map(float, embedding)) for embedding in self.embeddings]

        self.client.add(
            embeddings=self.embeddings,
            documents=self.documents,
            ids=[str(i) for i in range(len(self.documents))]
        )

    def search(self, query, keyword_list):
        query_embeddings = self.tokenizer(preprocessing(query), padding=True, truncation=True, return_tensors="pt")

        with torch.no_grad():
            query_embeddings = self.model(**query_embeddings, output_hidden_states=True, return_dict=True).pooler_output

        query_embeddings = list(query_embeddings)
        query_embeddings = [list(embedding) for embedding in query_embeddings]
        query_embeddings = [list(map(float, embedding)) for embedding in query_embeddings]

        keyword_list = list(map(preprocessing, keyword_list))
        filters = [{"$contains": keywords} for keywords in keyword_list]

        if len(keyword_list) > 1:
            results = self.client.query(
                query_embeddings=query_embeddings,
                n_results=1,
                where_document={"$or": filters}
            )
        else:
            results = self.client.query(
                query_embeddings=query_embeddings,
                n_results=1,
            )

        if results['distances'][0][0] >= 30:
            return "Hiện tại tôi chưa thể trả lời được câu hỏi này. Tôi sẽ trau dồi thêm và phản hồi lại bạn trong thời gian sớm nhất. Xin lũi nhen!!"

        return results['documents'][0][0]
