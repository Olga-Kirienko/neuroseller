import faiss
import numpy as np
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import MarkdownHeaderTextSplitter


DATA_DIR = Path("data")
FINAL_BASE_PATH = DATA_DIR / "final_base.txt"
INDEX_PATH = DATA_DIR / "knowledge_base.index"
CHUNKS_PATH = DATA_DIR / "chunk_texts.pkl"

# загружаем текст из файла
def load_txt_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

# разделение по заголовкам
def split_by_headers(text):

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    md_header_splits = markdown_splitter.split_text(text)

    chunks = []
    for doc in md_header_splits:
        chunks.append(doc.page_content)

    return chunks

# создание Faiss 
def create_faiss_from_txt(txt_file_path,
                          model,
                          index_filename=str(INDEX_PATH),
                          texts_filename=str(CHUNKS_PATH)):
    """Создает Faiss базу из txt файла с заголовками"""

    text = load_txt_file(txt_file_path)
    chunks = split_by_headers(text)
    print(f"Создано {len(chunks)} чанков")

    for i, chunk in enumerate(chunks[:3]):
        first_line = chunk.split('\n')[0]
        print(f"Чанк {i+1}: {first_line}")

    embeddings = model.encode(chunks).astype('float32')
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    faiss.write_index(index, index_filename)
    with open(texts_filename, 'wb') as f:
        pickle.dump(chunks, f)

    print(f"✅ База создана!")
    print(f"Индекс: {index_filename}")
    print(f"Тексты: {texts_filename}")
    return index, chunks


# загрузка готовой базы
def load_faiss_base(model,
                    index_filename=str(INDEX_PATH),
                    texts_filename=str(CHUNKS_PATH)):
    print("Загружаем базу...")

    index = faiss.read_index(index_filename)

    with open(texts_filename, 'rb') as f:
        chunks = pickle.load(f)

    print(f"✅ База загружена! Чанков: {len(chunks)}")
    return index, chunks


# запуск бота
if __name__ == "__main__":
    from models import load_model
    try:
        print("🔄 Загружаем модель...")
        model = load_model()
        print("✅ Модель загружена")

        print(f"📄 Проверяем наличие файла: {FINAL_BASE_PATH}")
        if not FINAL_BASE_PATH.exists():
            raise FileNotFoundError(f"Файл {FINAL_BASE_PATH} не найден!")

        print("🧠 Создаём векторную БД...")
        index, chunks = create_faiss_from_txt(str(FINAL_BASE_PATH), model)

        print("🔍 Сохранённые чанки:")
        for i, chunk in enumerate(chunks[:5]):
            print(f"{i+1}. {chunk[:100]}...")

    except Exception as e:
        print(f"❌ Ошибка при создании базы: {e}")