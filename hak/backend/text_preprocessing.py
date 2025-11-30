"""
Модуль для предобработки русского текста
Включает очистку, токенизацию и лемматизацию
"""
import re
import pymorphy3
from typing import List


class RussianTextPreprocessor:
    """Класс для предобработки русскоязычных текстов"""
    
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()
    
    def clean_text(self, text: str) -> str:
        """
        Очистка текста от лишних символов
        """
        if not isinstance(text, str):
            return ""
        
        # Удаление URL
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Удаление email
        text = re.sub(r'\S+@\S+', '', text)
        
        # Удаление лишних пробелов и переносов строк
        text = re.sub(r'\s+', ' ', text)
        
        # Удаление специальных символов, оставляем только буквы, цифры и основные знаки препинания
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        
        return text.strip()
    
    def lemmatize(self, text: str) -> str:
        """
        Лемматизация текста
        """
        if not text:
            return ""
        
        # Токенизация по пробелам
        words = text.split()
        
        lemmatized_words = []
        for word in words:
            # Приведение к нижнему регистру
            word_lower = word.lower()
            
            # Пропускаем слова, состоящие только из цифр или знаков препинания
            if not re.match(r'^[а-яёa-z]+$', word_lower):
                lemmatized_words.append(word_lower)
                continue
            
            # Лемматизация
            parsed = self.morph.parse(word_lower)[0]
            lemma = parsed.normal_form
            lemmatized_words.append(lemma)
        
        return ' '.join(lemmatized_words)
    
    def preprocess(self, text: str) -> str:
        """
        Полная предобработка текста
        """
        text = self.clean_text(text)
        text = self.lemmatize(text)
        return text
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Предобработка списка текстов
        """
        return [self.preprocess(text) for text in texts]


if __name__ == "__main__":
    # Тестирование
    preprocessor = RussianTextPreprocessor()
    test_text = "Ребёнок в садик отходил год, из них пол года просто на больничном."
    print(f"Исходный текст: {test_text}")
    print(f"Обработанный: {preprocessor.preprocess(test_text)}")

