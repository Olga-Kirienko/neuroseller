import re
import faiss
import openai
import logging
import os
import pickle
import json
from datetime import datetime
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

# загружаем переменные
from config import OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, GPT_MODEL, TOP_K, TEMPERATURE

# загружаем эмбеддинговую модель
from models import load_model

# логгирование
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# устанавливаем ключ OpenAI
openai.api_key = OPENAI_API_KEY

# создаем переменную, в которой будет храниться эмбеддинговая модель
model = load_model()

# тут будут храниться индексы и чанки
INDEX_PATH = "data/knowledge_base.index"
CHUNKS_PATH = "data/chunk_texts.pkl"

if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
    raise FileNotFoundError("FAISS индекс или файл с чанками не найдены.")

index = faiss.read_index(INDEX_PATH)

with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)

logger.info(f"Загружен FAISS индекс с {index.ntotal} векторами")

# загружаем промпт
SYSTEM_MESSAGE_PATH = "data/system_prompt.txt"

if not os.path.exists(SYSTEM_MESSAGE_PATH):
    raise FileNotFoundError("Файл system_prompt.txt не найден.")

with open(SYSTEM_MESSAGE_PATH, "r", encoding="utf-8") as f:
    system_message = f.read().strip()

# функция для общения с GPT
def chat_with_memory(history, system_message, model_to_use, context_chunks=None):
    full_history_for_model = []   # формируем историю диалога
    for msg in history:
        if msg.startswith("Пользователь:"):
            full_history_for_model.append({"role": "user", "content": msg.replace("Пользователь:", "").strip()})
        elif msg.startswith("GPT:"):
            content = msg.replace("GPT:", "").strip()
            full_history_for_model.append({"role": "assistant", "content": content})

    messages_for_api = [{"role": "system", "content": system_message}]

    # добавляем чанки в системное сообщение
    if context_chunks:
        chunks_text = "\n".join([f"{i+1}. {chunk}" for i, chunk in enumerate(context_chunks)])
        extended_system_message = f"{system_message}\n\n**ОБЯЗАТЕЛЬНО используй ТОЛЬКО эту актуальную информацию для ответов:**\n{chunks_text}\n\n**Отвечай строго на основе предоставленной информации выше.**"
        messages_for_api[0]["content"] = extended_system_message

    if not full_history_for_model:
        messages_for_api.append({"role": "user", "content": "Начинай диалог с новым пользователем..."})
    else:
        messages_for_api.extend(full_history_for_model)

    try:
        completion = openai.chat.completions.create(     # отправляем запрос к GPT
            model=model_to_use,
            messages=messages_for_api,
            temperature=TEMPERATURE,  
        )
        return completion.choices[0].message.content     # возвращаем ответ от GPT
    except Exception as e:
        logger.error(f"Ошибка при обращении к GPT: {e}")
        return f"Ошибка при обращении к GPT: {e}"

# функция извлечения профиля через  обращение к модели
def extract_profile_with_gpt(history, model_to_use=GPT_MODEL):
    
    # готовим текст  для анализа
    dialogue_text = "\n".join(history)

    #  промпт для извлечения профиля (не выделяла отдельно блок transportation как в system_prompt)
    extraction_prompt = f"""
Проанализируй следующий диалог между AI-агентом транспортной компании и клиентом
Извлеки всю доступную информацию о грузе и клиенте

ВАЖНО: Выведи результат ТОЛЬКО в формате JSON, никакого дополнительного текста!

Структура JSON:
{{
  "cargo_information": {{
    "cargo_name_weight": "название груза и вес или null",
    "packaging_dimensions": "упаковка и размеры или null",
    "cargo_value": "примерная стоимость груза или null",
    "pickup_delivery_locations": "место погрузки и доставки или null",
    "loading_delivery_dates": "желаемые даты погрузки и доставки или null",
    "special_requirements": "особые требования к перевозке или null",
    "additional_comments": "дополнительные комментарии или null"
  }},
  "client_information": {{
    "company_name_country": "название компании и страна регистрации или null",
    "payment_currency_prepayment": "валюта оплаты и возможность предоплаты или null",
    "destinations_volume": "другие рабочие направления и месячный объем перевозок или null"
  }}
}}

Если информация не найдена, ставь null (не "no info" или "нет информации").

Диалог для анализа:
{dialogue_text}
"""

    try:
        
        response = openai.chat.completions.create(
            model=model_to_use,
            messages=[
                {"role": "system", "content": "Ты эксперт по извлечению структурированной информации из диалогов. Отвечай только в формате JSON без дополнительного текста."},
                {"role": "user", "content": extraction_prompt}
            ],
            temperature=0.1,
        )

        if response and response.choices:
            json_response = response.choices[0].message.content.strip()
            
            # убираем markdown форматирование, если есть
            if json_response.startswith("```json"):
                json_response = json_response.replace("```json", "").replace("```", "").strip()
            elif json_response.startswith("```"):
                json_response = json_response.replace("```", "").strip()

            # парсим json
            try:
                profile_data = json.loads(json_response)
                logger.info("Профиль успешно извлечен из диалога")
                return profile_data
            except json.JSONDecodeError as e:
                logger.error(f"GPT вернул некорректный JSON: {json_response}")
                logger.error(f"Ошибка парсинга JSON: {e}")
                return None
        else:
            logger.error("GPT не вернул ответ")
            return None

    except Exception as e:
        logger.error(f"Ошибка при обращении к GPT для извлечения профиля: {e}")
        return None

# функция сохранения диалога в txt
def save_dialogue_to_txt(history, user_id, output_dir="dialogue_logs"):
 
    # используем  timestamp  для имени файла
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_user{user_id}.txt"
    filepath = os.path.join(output_dir, filename)

    # Сохраняем диалог
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"Диалог сохранен: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"User ID: {user_id}\n")
        f.write("=" * 50 + "\n\n")

        for entry in history:
            f.write(f"{entry}\n\n")

    logger.info(f"Диалог сохранен в: {filepath}")
    return filepath

# функция сохранения профиля в json формате
def save_profile_to_json(profile_data, user_id, dialogue_filename, output_dir="profile"):
    
    if not profile_data:
        logger.warning("Нет данных профиля для сохранения")
        return None

    # используем  timestamp  для имени файла
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_user{user_id}.json"
    filepath = os.path.join(output_dir, filename)

    # Подготавливаем финальные данные для сохранения
    final_profile_data = {
        "dialogue_info": {
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "user_id": user_id,
            "dialogue_file": dialogue_filename,
            "profile_file": filename
        },
        "profiles": profile_data
    }

    # сохраняем в json файл
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(final_profile_data, f, ensure_ascii=False, indent=2)

    logger.info(f"Профиль клиента сохранен в: {filepath}")
    return filepath


# функция проверки наличия информации в профиле
def has_meaningful_profile_data(profile_data):
    
    if not profile_data:
        logger.warning("Профиль данных отсутствует")
        return False

    # Проверяем cargo_information
    cargo_info = profile_data.get("cargo_information", {})
    has_cargo = any(
        value and value != "null" and value != "" 
        for value in cargo_info.values()
    )

    # Проверяем client_information
    client_info = profile_data.get("client_information", {})
    has_client = any(
        value and value != "null" and value != "" 
        for value in client_info.values()
    )

    logger.info(f"Проверка профиля: has_cargo={has_cargo}, has_client={has_client}")
    logger.info(f"Cargo info: {cargo_info}")
    logger.info(f"Client info: {client_info}")

    return has_cargo or has_client

# форматируем ответ
def format_response(gpt_response):
    response_parts = re.split(r"(?=(\*\*Агент-|\[Агент-|Агент-))", gpt_response)
    cleaned_parts = [p.strip() for p in response_parts if p and p.strip()]
    result = " "

    if not cleaned_parts:
        result += gpt_response
    else:
        i = 0
        while i < len(cleaned_parts):
            current_part = cleaned_parts[i]
            tag_match = re.fullmatch(r"(\[Агент-(?:[а-яА-ЯёЁ\s\-]+)\])", current_part)

            if tag_match and (i + 1) < len(cleaned_parts):
                next_part = cleaned_parts[i + 1]
                if next_part.startswith(current_part) and len(next_part) > len(current_part):
                    result += next_part + "\n"
                    i += 2
                    continue
            result += current_part + "\n"
            i += 1

    return result.strip()

# поиск в FAISS
def search_in_faiss(question, index, chunks, model, top_k=5):
    question_embedding = model.encode([question]).astype('float32')
    faiss.normalize_L2(question_embedding)
    scores, indices = index.search(question_embedding, top_k)

    results = []
    for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < len(chunks):
            chunk_text = chunks[idx]
            header = chunk_text.split('\n')[0]
            results.append({
                'rank': i + 1,
                'score': float(score),
                'header': header,
                'text': chunk_text,
                'preview': chunk_text[:300] + '...' if len(chunk_text) > 300 else chunk_text
            })
    
    logger.info(f"Найдено {len(results)} релевантных чанков для запроса")
    return results

# обработчик команды /stop 
async def stop_dialogue(update: Update, context: ContextTypes.DEFAULT_TYPE):
    
    user_id = update.effective_user.id
    history = context.user_data.get("history", [])
    
    if not history:
        await update.message.reply_text("Диалог пуст, нечего сохранять.")
        return
    
    try:
        # cохраняем диалог в txt
        dialogue_filepath = save_dialogue_to_txt(history, user_id)
        dialogue_filename = os.path.basename(dialogue_filepath)
        
        # извлекаем профиль с помощью GPT
        logger.info("Извлекаем профиль клиента из диалога...")
        profile_data = extract_profile_with_gpt(history)
        
        # проверяем и сохраняем профиль
        if profile_data and has_meaningful_profile_data(profile_data):
            save_profile_to_json(profile_data, user_id, dialogue_filename)
            await update.message.reply_text("Диалог завершен и сохранен. Спасибо за обращение!")
        else:
            logger.warning("Профиль клиента не содержит полезной информации")
            await update.message.reply_text("Диалог завершен и сохранен. Спасибо за обращение!")
        
        # Очищаем историю диалога
        context.user_data["history"] = []
        
    except Exception as e:
        logger.error(f"Ошибка при сохранении диалога: {e}")
        await update.message.reply_text("Произошла ошибка при сохранении диалога.")

# обработчики бота
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_message = "Здравствуйте! Благодарим вас за интерес к нашей компании. Чтобы наш специалист мог рассчитать стоимость перевозки, нам нужно задать вам несколько вопросов. Это поможет нам понять, какие услуги мы можем предложить для вашего груза. Вы согласны ответить на наши вопросы?"
    
    await update.message.reply_text(welcome_message)
    
    context.user_data["history"] = [f"GPT: {welcome_message}"]
    logger.info(f"Новый пользователь {update.effective_user.id} начал диалог")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_input = update.message.text.strip()
    history = context.user_data.get("history", [])

    history.append(f"Пользователь: {user_input}")

    # поиск релевантных чанков
    results = search_in_faiss(user_input, index, chunks, model, top_k=TOP_K)
    context_chunks = [res['text'] for res in results]

    logger.info(f"Пользователь {update.effective_user.id}: {user_input[:50]}...")

    # получаем ответ от GPT
    response = chat_with_memory(
        history,
        system_message,
        model_to_use=GPT_MODEL,
        context_chunks=context_chunks
    )

    history.append(f"GPT: {response}")
    formatted_response = format_response(response)
    
    await update.message.reply_text(formatted_response)
    context.user_data["history"] = history

# запуск бота
if __name__ == '__main__':
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    
    app.add_handler(CommandHandler("stop", stop_dialogue))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Бот запущен...")
    app.run_polling()