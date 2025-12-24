import os, re
from pathlib import Path
from itertools import product
from flask import Flask, render_template, request, send_from_directory
from lab9.lexer import RussianLexer, EnglishLexer
from lab9.index import Index
from lab9.abstractor import SentenceAbstractor, KeywordAbstractor, LLMAbstractor

app = Flask(__name__)

# Настройки
DATA_DIR = Path('data')
UPLOAD_DIR, ABSTRACTS_DIR, ARTICLES_DIR = DATA_DIR/'uploads', DATA_DIR/'abstracts', DATA_DIR/'articles'
STOPWORDS_DIR = DATA_DIR/'stopwords'
THEMES, LANGS = ['art', 'medicine'], ['ru', 'en']
API_KEY = os.getenv("GROQ_API_KEY")

for d in [UPLOAD_DIR, ABSTRACTS_DIR]: d.mkdir(parents=True, exist_ok=True)

# Глобальная инициализация индексов
lexers = {'ru': RussianLexer(), 'en': EnglishLexer()}
indexes = {l: {} for l in LANGS}

for l, th in product(LANGS, THEMES):
    sw_path = (STOPWORDS_DIR / l).with_suffix('.txt')
    sw = sw_path.read_text(encoding='utf-8').splitlines() if sw_path.exists() else []
    
    idx = Index(lexers[l], stopwords=sw)
    idx.add(*(ARTICLES_DIR/th/l).glob('*.txt'))
    idx.update_terms()
    indexes[l][th] = idx
    
LLM_SUMMARY_PROMPT = {
    'ru': "Напиши реферат ({} предложений) для текста: {}",
    'en': "Write a summary (around {} sentences) for the following text: {}"
}

LLM_KEYWORDS_PROMPT = {
    'ru': "Выдели {} ключевых слов через запятую для текста: {}",
    'en': "Extract {} keywords separated by commas for the following text: {}"
}

def detect_language(text):
    ru = sum(1 for c in text.lower() if 'а' <= c <= 'я')
    en = sum(1 for c in text.lower() if 'a' <= c <= 'z')
    return 'ru' if ru >= en else 'en'

@app.route('/')
def index_page(): # Переименовано, чтобы не конфликтовать с Index
    return render_template('index.html', themes=THEMES)

@app.route('/upload', methods=['POST'])
def upload_files():
    files = request.files.getlist('files')
    method = request.form.get('method', 'statistical')
    theme = request.form.get('theme', THEMES[0]) # Выбор темы из формы
    
    if not files or files[0].filename == '':
        return render_template('index.html', error="Файлы не выбраны", themes=THEMES)

    results = []
    for file in files:
        path = UPLOAD_DIR / re.sub(r'[^\w\.\-]', '_', file.filename)
        file.save(path)
        text = path.read_text(encoding='utf-8')
        lang = detect_language(text)

        try:
            if method == 'llm':
                if not API_KEY: raise ValueError("Нет API ключа")
                # LLMAbstractor теперь не берет index в __init__
                sum_tool = LLMAbstractor(LLM_SUMMARY_PROMPT[lang], API_KEY, n=5)
                key_tool = LLMAbstractor(LLM_KEYWORDS_PROMPT[lang], API_KEY, n=10)
            else:
                # Используем предзагруженный индекс по языку и теме
                current_idx = indexes[lang][theme]
                sum_tool = SentenceAbstractor('russian' if lang=='ru' else 'english', current_idx, n=5)
                key_tool = KeywordAbstractor(current_idx, k=10)
            
            summary, keywords = sum_tool.abstract(text), key_tool.abstract(text)
            
            abs_fn = f"abs_{path.name}"
            (ABSTRACTS_DIR/abs_fn).write_text(f"Summary:\n{summary}\n\nKeywords: {keywords}", encoding='utf-8')
            results.append({'filename': file.filename, 'summary': summary, 'keywords': keywords, 'download': abs_fn})
        except Exception as e:
            results.append({'filename': file.filename, 'error': str(e)})

    return render_template('index.html', results=results, themes=THEMES)

@app.route('/download/<filename>')
def download(filename):
    return send_from_directory(ABSTRACTS_DIR, filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)