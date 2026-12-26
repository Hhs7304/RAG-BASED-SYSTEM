from pathlib import Path
from django import forms

class UploadForm(forms.Form):
    file = forms.FileField()
    def clean_file(self):
        file = self.cleaned_data['file']
        if Path(file.name).suffix.lower() not in {'.pdf', '.txt'}:
            raise forms.ValidationError('Upload a PDF or TXT file.')
        if file.size > 10 * 1024 * 1024:
            raise forms.ValidationError('Maximum file size is 10 MB.')
        return file

class QuestionForm(forms.Form):
    question = forms.CharField(max_length=2000, widget=forms.Textarea(attrs={'rows': 2, 'placeholder': 'Ask about this document…'}))
