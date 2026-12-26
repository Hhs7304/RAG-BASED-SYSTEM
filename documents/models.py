"""Persistent documents and conversation messages."""
from django.conf import settings
from django.db import models

class Document(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to='documents/%Y/%m/')
    ready = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)

class Message(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='messages')
    question = models.TextField()
    answer = models.TextField()
    sources = models.JSONField(default=list)
    created = models.DateTimeField(auto_now_add=True)
