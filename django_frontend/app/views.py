import os
import requests
from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from .utils import extract_text_from_file

# Note: when running with docker-compose, services are reachable by service name.
CNN_URL = 'http://cnn_service:8101/extract'
RNN_URL = 'http://rnn_service:8102/embed'
BERT_URL = 'http://bert_service:8103/summarize'

def index(request):
    return render(request, 'upload.html')

def process(request):
    if request.method == 'POST' and request.FILES.get('file'):
        f = request.FILES['file']
        fs = FileSystemStorage()
        filename = fs.save(f.name, f)
        filepath = fs.path(filename)
        text = extract_text_from_file(filepath)

        # Call CNN service (keywords)
        try:
            r1 = requests.post(CNN_URL, json={'text': text})
            cnn_res = r1.json() if r1.ok else {'error': r1.text}
        except Exception as e:
            cnn_res = {'error': str(e)}

        # Call RNN service (embeddings/features)
        try:
            r2 = requests.post(RNN_URL, json={'text': text})
            rnn_res = r2.json() if r2.ok else {'error': r2.text}
        except Exception as e:
            rnn_res = {'error': str(e)}

        # Call BERT summarizer
        try:
            r3 = requests.post(BERT_URL, json={'text': text})
            bert_res = r3.json() if r3.ok else {'error': r3.text}
        except Exception as e:
            bert_res = {'error': str(e)}

        context = {
            'filename': filename,
            'cnn': cnn_res,
            'rnn': rnn_res,
            'bert': bert_res,
        }
        return render(request, 'result.html', context)
    return redirect('index')
