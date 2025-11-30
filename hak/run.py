"""
Скрипт для быстрого запуска приложения
"""
import subprocess
import sys
import os
from pathlib import Path

def check_model():
    """Проверка наличия обученной модели"""
    model_path = Path('model/sentiment_model.pkl')
    if not model_path.exists():
        print("⚠️  Модель не найдена!")
        print("Запустите обучение модели:")
        print("  python model/train_model.py")
        response = input("\nОбучить модель сейчас? (y/n): ")
        if response.lower() == 'y':
            print("\nОбучение модели...")
            subprocess.run([sys.executable, 'model/train_model.py'])
        else:
            print("Приложение запустится, но эндпоинт /predict не будет работать без модели.")
    else:
        print("✅ Модель найдена")

def main():
    """Главная функция"""
    print("=" * 50)
    print("Запуск приложения анализа тональности")
    print("=" * 50)
    
    # Проверка модели
    check_model()
    
    print("\nЗапуск FastAPI сервера...")
    print("API будет доступен по адресу: http://localhost:8000")
    print("Документация API: http://localhost:8000/docs")
    print("\nДля остановки нажмите Ctrl+C\n")
    
    # Запуск uvicorn
    os.chdir(Path(__file__).parent)
    subprocess.run([
        sys.executable, '-m', 'uvicorn',
        'backend.main:app',
        '--host', '0.0.0.0',
        '--port', '8000',
        '--reload'
    ])

if __name__ == "__main__":
    main()

