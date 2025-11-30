"""
Скрипт для обучения модели классификации тональности
Использует scikit-learn и transformers для создания модели
"""
import pandas as pd
import numpy as np
import pickle
import os
import sys
from pathlib import Path

# Добавляем путь к backend для импорта предобработки
backend_path = Path(__file__).parent.parent / 'backend'
sys.path.insert(0, str(backend_path))
try:
    from text_preprocessing import RussianTextPreprocessor
except ImportError:
    # Если не удалось импортировать, добавляем текущую директорию
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from backend.text_preprocessing import RussianTextPreprocessor

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.pipeline import Pipeline

# Для более продвинутой модели можно использовать transformers
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers не установлен, будет использована модель на TF-IDF + LogisticRegression")


class SentimentClassifier:
    """Классификатор тональности для русскоязычных текстов"""
    
    def __init__(self, use_transformers=False, model_name='cointegrated/rubert-tiny2'):
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        self.preprocessor = RussianTextPreprocessor()
        
        if self.use_transformers:
            print(f"Используется модель transformers: {model_name}")
            # Для CPU используем легкую модель
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=3
            )
            self.pipeline = hf_pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1  # CPU
            )
        else:
            print("Используется модель TF-IDF + LogisticRegression")
            self.vectorizer = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            self.classifier = LogisticRegression(
                max_iter=1000,
                random_state=42,
                multi_class='multinomial',
                solver='lbfgs'
            )
            self.pipeline = Pipeline([
                ('vectorizer', self.vectorizer),
                ('classifier', self.classifier)
            ])
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Обучение модели"""
        print("Начало обучения модели...")
        
        if self.use_transformers:
            # Для transformers нужна специальная подготовка данных
            # Упрощенный вариант - используем fine-tuning (требует больше времени)
            print("Fine-tuning transformers модели...")
            # Здесь можно добавить fine-tuning, но для быстрого запуска
            # используем предобученную модель как есть
            pass
        else:
            print("Предобработка текстов для обучения...")
            # Предобработка обучающих данных
            X_train_processed = [self.preprocessor.preprocess(text) for text in X_train]
            print(f"Обработано {len(X_train_processed)} текстов")
            
            print("Обучение TF-IDF + LogisticRegression...")
            self.pipeline.fit(X_train_processed, y_train)
            
            if X_val is not None:
                print("Предобработка валидационных данных...")
                X_val_processed = [self.preprocessor.preprocess(text) for text in X_val]
                y_pred = self.pipeline.predict(X_val_processed)
                f1 = f1_score(y_val, y_pred, average='macro')
                print(f"Macro-F1 на валидации: {f1:.4f}")
                print("\nClassification Report:")
                print(classification_report(y_val, y_pred))
    
    def predict(self, texts):
        """Предсказание для списка текстов"""
        if isinstance(texts, str):
            texts = [texts]
        
        if self.use_transformers:
            # Предобработка не нужна для transformers (модель сама обрабатывает)
            results = self.pipeline(texts)
            # Преобразуем результаты transformers в формат 0, 1, 2
            predictions = []
            for result in results:
                if isinstance(result, list):
                    result = result[0]
                label_str = result['label']
                # Преобразуем LABEL_0 -> 0, LABEL_1 -> 1, LABEL_2 -> 2
                label = int(label_str.split('_')[1]) if '_' in label_str else 0
                predictions.append(label)
            return np.array(predictions)
        else:
            # Предобработка текстов
            processed_texts = [self.preprocessor.preprocess(text) for text in texts]
            return self.pipeline.predict(processed_texts)
    
    def save(self, model_path='model/sentiment_model.pkl'):
        """Сохранение модели"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        if self.use_transformers:
            # Сохраняем transformers модель
            self.model.save_pretrained(os.path.dirname(model_path) + '_transformer')
            self.tokenizer.save_pretrained(os.path.dirname(model_path) + '_transformer')
            # Сохраняем метаданные
            with open(model_path, 'wb') as f:
                pickle.dump({'use_transformers': True, 'model_name': 'cointegrated/rubert-tiny2'}, f)
        else:
            with open(model_path, 'wb') as f:
                pickle.dump({
                    'pipeline': self.pipeline,
                    'preprocessor': self.preprocessor,
                    'use_transformers': False
                }, f)
        print(f"Модель сохранена в {model_path}")
    
    @staticmethod
    def load(model_path='model/sentiment_model.pkl'):
        """Загрузка модели"""
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        
        if data.get('use_transformers', False):
            model_name = data.get('model_name', 'cointegrated/rubert-tiny2')
            classifier = SentimentClassifier(use_transformers=True, model_name=model_name)
            # Загружаем сохраненную модель
            transformer_path = os.path.dirname(model_path) + '_transformer'
            if os.path.exists(transformer_path):
                classifier.model = AutoModelForSequenceClassification.from_pretrained(transformer_path)
                classifier.tokenizer = AutoTokenizer.from_pretrained(transformer_path)
                classifier.pipeline = hf_pipeline(
                    "text-classification",
                    model=classifier.model,
                    tokenizer=classifier.tokenizer,
                    device=-1
                )
        else:
            classifier = SentimentClassifier(use_transformers=False)
            classifier.pipeline = data['pipeline']
            classifier.preprocessor = data['preprocessor']
        
        return classifier


def main():
    """Основная функция для обучения модели"""
    print("Загрузка данных...")
    train_df = pd.read_csv('train.csv')
    
    print(f"Загружено {len(train_df)} примеров")
    print(f"Распределение меток:\n{train_df['label'].value_counts().sort_index()}")
    
    # Разделение на train и validation
    X = train_df['text'].fillna('').astype(str)
    y = train_df['label'].astype(int)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nРазмер обучающей выборки: {len(X_train)}")
    print(f"Размер валидационной выборки: {len(X_val)}")
    
    # Создание и обучение модели
    # Используем TF-IDF + LogisticRegression для быстрой работы на CPU
    classifier = SentimentClassifier(use_transformers=False)
    
    print("\nОбучение модели (это может занять несколько минут)...")
    print("Предобработка текстов выполняется автоматически внутри модели")
    
    classifier.train(X_train, y_train, X_val, y_val)
    
    # Сохранение модели
    classifier.save('model/sentiment_model.pkl')
    
    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()

