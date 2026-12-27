"""Evaluate retrieval against a JSONL dataset for one indexed document."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from django.core.management.base import BaseCommand, CommandError

from documents.models import Document
from rag.evaluation import embedding_retrieve, judge_answer, retrieval_metrics
from rag.pipeline import answer_question, retrieve


class Command(BaseCommand):
    help = 'Compare vector and hybrid retrieval using labeled JSONL questions.'

    def add_arguments(self, parser):
        parser.add_argument('document_id', type=int)
        parser.add_argument('dataset')
        parser.add_argument('--k', type=int, default=5)
        parser.add_argument('--judge', action='store_true', help='Generate answers and use the configured LLM judge.')
        parser.add_argument('--embedding-model', help='Also compare a sentence-transformers model (optional dependency).')

    def handle(self, *args, **options):
        k = options['k']
        if k < 1:
            raise CommandError('k must be positive.')
        try:
            document = Document.objects.get(pk=options['document_id'], ready=True)
            rows = [json.loads(line) for line in Path(options['dataset']).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            if not rows:
                raise ValueError('Dataset is empty.')
            for row in rows:
                if not isinstance(row.get('question'), str) or not row.get('expected_pages'):
                    raise ValueError('Each row needs question and expected_pages.')
                if not isinstance(row['expected_pages'], list) or not all(type(p) is int and p > 0 for p in row['expected_pages']):
                    raise ValueError('expected_pages must be a list of positive integers.')
        except (OSError, ValueError, AttributeError, Document.DoesNotExist) as exc:
            raise CommandError(str(exc)) from exc
        results = defaultdict(list)
        try:
            for row in rows:
                question = row['question']
                modes = ['vector', 'hybrid']
                for mode in modes:
                    sources = retrieve(document, question, limit=k, mode=mode)
                    results[mode].append(retrieval_metrics(sources, row['expected_pages'], k))
                if options['embedding_model']:
                    sources = embedding_retrieve(document, question, options['embedding_model'], k)
                    results['alternate_embedding'].append(retrieval_metrics(sources, row['expected_pages'], k))
                if options['judge']:
                    answer, sources = answer_question(document, question)
                    results['answer_judge'].append(judge_answer(question, answer, sources, row.get('reference', '')))
        except (ValueError, ImportError, OSError) as exc:
            raise CommandError(str(exc)) from exc
        summary = {}
        for mode, values in results.items():
            keys = sorted({key for value in values for key in value})
            summary[mode] = {key: round(mean(v[key] for v in values if key in v), 4) for key in keys}
        self.stdout.write(json.dumps({'questions': len(rows), 'k': k, 'mean_scores': summary}, indent=2))

