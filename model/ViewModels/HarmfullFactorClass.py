import pandas as pd
from pathlib import Path
import csv
import os

# Самый явный способ - полный путь от корня
SOURCE_PATH_CLASS = Path(__file__).resolve().parent.parent.parent / 'imports' / 'classificators' / 'encoded-assigned_harmful_factors.csv'

def findHarmDescription(target_id: str, id_column: str = 'id', desc_column: str = 'description'):
    """
    Поиск описания по ID в CSV файле
    
    Args:
        target_id: искомый ID
        id_column: название столбца с ID (по умолчанию 'id')
        desc_column: название столбца с описанием (по умолчанию 'description')
    
    Returns:
        str: описание вредного фактора или None если не найдено
    """
    try:
        # Конвертируем Path в строку
        source_path = str(SOURCE_PATH_CLASS)
        
        # Проверяем существование файла
        if not Path(SOURCE_PATH_CLASS).exists():
            print(f"Файл не найден: {SOURCE_PATH_CLASS}")
            return None
        # Пробуем разные кодировки
        encodings = ['utf-8', 'cp1251', 'latin1']
        
        for encoding in encodings:
            try:
                with open(source_path, 'r', encoding=encoding) as file:
                    reader = csv.DictReader(file, delimiter=';')
                    
                    # Очищаем названия столбцов от пробелов
                    if reader.fieldnames:
                        reader.fieldnames = [name.strip() for name in reader.fieldnames]
                    
                    # Ищем строку с нужным ID
                    for row in reader:
                        row_id = str(row.get(id_column, '')).strip()
                        if row_id == str(target_id):
                            return row.get(desc_column, '').strip()
                    
                    print(f"ID '{target_id}' не найден в таблице")
                    return None
                    
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"Ошибка при чтении с кодировкой {encoding}: {e}")
                continue
        
        print(f"Не удалось прочитать файл с доступными кодировками")
        return None
        
    except Exception as e:
        print(f"Ошибка при чтении файла: {e}")
        return None