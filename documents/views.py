"""Authenticated upload and question-answering views."""
import logging
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.shortcuts import get_object_or_404, redirect, render
from .forms import UploadForm, QuestionForm
from .models import Document, Message
from rag.pipeline import index_document, answer_question

logger = logging.getLogger(__name__)

def signup(request):
    form = UserCreationForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        login(request, form.save())
        return redirect('home')
    return render(request, 'signup.html', {'form': form})

@login_required
def home(request):
    return render(request, 'home.html', {'documents': Document.objects.filter(user=request.user).order_by('-created'), 'form': UploadForm()})

@login_required
def upload(request):
    if request.method != 'POST':
        return redirect('home')
    form = UploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, 'home.html', {'form': form, 'documents': Document.objects.filter(user=request.user)}, status=400)
    file = form.cleaned_data['file']
    document = Document.objects.create(user=request.user, title=file.name, file=file)
    try:
        index_document(document)
        document.ready = True
        document.save(update_fields=['ready'])
    except Exception:
        logger.exception('Indexing failed for document %s', document.pk)
        messages.error(request, 'Indexing failed. Check the document and server logs; upload again to retry.')
        return redirect('home')
    return redirect('chat', pk=document.pk)

@login_required
def chat(request, pk):
    document = get_object_or_404(Document, pk=pk, user=request.user, ready=True)
    form = QuestionForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        question = form.cleaned_data['question']
        try:
            history = list(document.messages.order_by('-created')[:3])[::-1]
            answer, sources = answer_question(document, question, history)
            Message.objects.create(document=document, question=question, answer=answer, sources=sources)
            return redirect('chat', pk=pk)
        except Exception:
            logger.exception('Answer generation failed for document %s', pk)
            messages.error(request, 'Could not generate an answer. Check API settings and server logs.')
    return render(request, 'chat.html', {'document': document, 'history': document.messages.order_by('created'), 'form': form})

