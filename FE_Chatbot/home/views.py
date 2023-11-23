import os
import re
import openai
from openai import OpenAI

from home.models import Chromadb, BM25
from django.shortcuts import render
from django.views import View
from django.http import JsonResponse

#
# chroma = Chromadb()
# chroma.add_document()

client = OpenAI(
    api_key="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",
)


# Create your models here.
class IndexView(View):
    template_name = 'index.html'

    def __init__(self, **kwargs):
        super(IndexView).__init__(**kwargs)
        # self.chroma = chroma
        self.bm25 = BM25()

    def get(self, request):
        context = {
            'image_url': os.path.join('/static', 'ptit.png')
        }
        return render(request, self.template_name, context=context)

    def post(self, request):
        desc = request.POST['input']
        desc = re.sub(r'^\W+|\W+$', '', desc).strip()
        answer = self.bm25.search(query=desc)

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": f"Hãy diễn đạt lại câu sau bằng một cách khác nhưng phải đúng nội dung: {answer}",
                }
            ],
            model="gpt-3.5-turbo",
            stream=True
        )

        answer = ""

        for chunk in chat_completion:
            answer = answer + str(chunk.choices[0].delta.content or "")

        data = {
            'vi_text': desc,
            'answer': answer
        }
        return JsonResponse(data)
