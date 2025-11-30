"""
FastAPI приложение для анализа тональности русскоязычных текстов
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import pandas as pd
import numpy as np
import io
import os
import sys
from pathlib import Path
from typing import Optional
import tempfile

# Добавляем путь к model для импорта классификатора
model_path = Path(__file__).parent.parent / 'model'
sys.path.insert(0, str(model_path))
try:
    from train_model import SentimentClassifier
except ImportError:
    # Альтернативный путь
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model.train_model import SentimentClassifier

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")

# Настройка CORS для работы с фронтендом
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене указать конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальная переменная для модели
classifier: Optional[SentimentClassifier] = None


def load_model():
    """Загрузка модели при старте приложения"""
    global classifier
    model_path = Path(__file__).parent.parent / 'model' / 'sentiment_model.pkl'
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Модель не найдена по пути {model_path}. "
            "Пожалуйста, сначала обучите модель, запустив model/train_model.py"
        )
    
    print(f"Загрузка модели из {model_path}...")
    classifier = SentimentClassifier.load(str(model_path))
    print("Модель успешно загружена!")


@app.on_event("startup")
async def startup_event():
    """Инициализация при запуске приложения"""
    try:
        load_model()
    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")
        print("Приложение запущено, но модель не загружена. Некоторые эндпоинты могут не работать.")


@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - предсказание тональности для CSV файла",
            "/evaluate": "POST - оценка качества модели (macro-F1)",
            "/visualize": "GET - данные для визуализации",
            "/health": "GET - проверка здоровья API"
        }
    }


@app.get("/health")
async def health():
    """Проверка здоровья API"""
    model_loaded = classifier is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Предсказание тональности для текстов в CSV файле
    
    Принимает CSV файл с колонками: ID, text, src (опционально)
    Возвращает CSV файл с добавленной колонкой pred_label
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    
    # Проверка формата файла
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Файл должен быть в формате CSV")
    
    try:
        # Чтение CSV файла
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Проверка наличия необходимых колонок
        if 'text' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV файл должен содержать колонку 'text'")
        
        if 'ID' not in df.columns:
            # Если нет ID, создаем его
            df['ID'] = range(len(df))
        
        # Предсказание
        texts = df['text'].fillna('').astype(str).tolist()
        print(f"Обработка {len(texts)} текстов...")
        
        predictions = classifier.predict(texts)
        df['pred_label'] = predictions.astype(int)
        
        # Сохранение результата во временный файл
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        # Создание временного файла для ответа
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_file:
            df.to_csv(tmp_file.name, index=False)
            tmp_path = tmp_file.name
        
        return FileResponse(
            tmp_path,
            media_type='text/csv',
            filename='predictions.csv',
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )
    
    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="CSV файл пуст")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при обработке файла: {str(e)}")


@app.post("/evaluate")
async def evaluate(
    predictions_file: UploadFile = File(...),
    validation_file: UploadFile = File(...)
):
    """
    Оценка качества модели по метрике macro-F1
    
    Принимает два CSV файла:
    1. predictions_file - файл с предсказаниями (колонки: ID, pred_label)
    2. validation_file - валидационная выборка (колонки: ID, label)
    
    Возвращает значение macro-F1
    """
    from sklearn.metrics import f1_score
    
    try:
        # Чтение файла с предсказаниями
        pred_contents = await predictions_file.read()
        df_pred = pd.read_csv(io.BytesIO(pred_contents))
        
        # Чтение валидационного файла
        val_contents = await validation_file.read()
        df_val = pd.read_csv(io.BytesIO(val_contents))
        
        # Проверка колонок
        if 'pred_label' not in df_pred.columns:
            raise HTTPException(status_code=400, detail="Файл предсказаний должен содержать колонку 'pred_label'")
        
        if 'label' not in df_val.columns:
            raise HTTPException(status_code=400, detail="Валидационный файл должен содержать колонку 'label'")
        
        # Объединение по ID
        if 'ID' in df_pred.columns and 'ID' in df_val.columns:
            merged = pd.merge(df_pred, df_val, on='ID', how='inner')
        else:
            # Если нет ID, используем индексы
            merged = pd.DataFrame({
                'pred_label': df_pred['pred_label'].values,
                'label': df_val['label'].values
            })
        
        if len(merged) == 0:
            raise HTTPException(status_code=400, detail="Не удалось сопоставить предсказания и валидационные данные")
        
        # Вычисление macro-F1
        y_true = merged['label'].astype(int).values
        y_pred = merged['pred_label'].astype(int).values
        
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        
        # Дополнительная статистика
        per_class_f1 = f1_score(y_true, y_pred, average=None)
        
        return {
            "macro_f1": float(macro_f1),
            "per_class_f1": {
                "class_0": float(per_class_f1[0]),
                "class_1": float(per_class_f1[1]),
                "class_2": float(per_class_f1[2])
            },
            "num_samples": int(len(merged))
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при вычислении метрики: {str(e)}")


@app.get("/visualize")
async def visualize():
    """
    Возвращает данные для визуализации на фронтенде
    
    Если есть последний обработанный файл, возвращает статистику по нему
    """
    # В реальном приложении здесь можно хранить статистику последних предсказаний
    # Для примера возвращаем заглушку
    return {
        "message": "Используйте /predict для получения предсказаний, затем визуализируйте результаты на фронтенде",
        "example_data": {
            "distribution": {
                "0": 100,
                "1": 150,
                "2": 200
            }
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

