"""Web workflow tests; external AI calls mocked."""
from unittest.mock import patch
from tempfile import TemporaryDirectory
from django.test import TestCase, override_settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from .models import Document, Message

class WorkflowTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        override = override_settings(MEDIA_ROOT=self.temp.name)
        override.enable()
        self.addCleanup(override.disable)
        self.user = get_user_model().objects.create_user('alice', password='Strong-pass123')
        self.client.force_login(self.user)

    @patch('documents.views.index_document')
    def test_upload(self, index):
        response = self.client.post(reverse('upload'), {'file': SimpleUploadedFile('a.txt', b'Example text')})
        self.assertEqual(response.status_code, 302)
        self.assertTrue(Document.objects.get().ready)
        index.assert_called_once()

    def test_invalid_upload(self):
        response = self.client.post(reverse('upload'), {'file': SimpleUploadedFile('a.exe', b'bad')})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(Document.objects.exists())

    def test_isolation(self):
        other = get_user_model().objects.create_user('bob')
        doc = Document.objects.create(user=other, title='Private', file='private.txt', ready=True)
        self.assertEqual(self.client.get(reverse('chat', args=[doc.pk])).status_code, 404)

    @patch('documents.views.answer_question', return_value=('Answer [1]', [{'page': 1, 'text': 'Evidence'}]))
    def test_chat_persists(self, answer):
        doc = Document.objects.create(user=self.user, title='Test', file='test.txt', ready=True)
        response = self.client.post(reverse('chat', args=[doc.pk]), {'question': 'What?'})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(Message.objects.get().answer, 'Answer [1]')
        self.assertContains(self.client.get(reverse('chat', args=[doc.pk])), 'Evidence')
        answer.assert_called_once()

    def test_requires_login(self):
        self.client.logout()
        self.assertEqual(self.client.get(reverse('home')).status_code, 302)
