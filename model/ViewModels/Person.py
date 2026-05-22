import csv
from io import StringIO
import pandas as pd
from pathlib import Path
import os

SOURCE_PATH = Path(__file__).resolve().parent.parent.parent / 'imports' / 'classificators' / 'encoded-persons.csv'

class Person:
    def __init__(self, patient_id, name, sex=None, age=None):
        self.patient_id = patient_id
        self.name = name
        self.sex = sex
        self.age = age
    
    @classmethod
    def from_csv(cls, csv_string):
        """
        Создает экземпляр Person из CSV строки с поддержкой кавычек.
        Ожидает формат: patient_id,name,sex,age
        """
        # Используем стандартный csv reader для правильного парсинга
        reader = csv.reader(StringIO(csv_string))
        parts = next(reader)
        
        if len(parts) < 2:
            raise ValueError(f"Ожидалось минимум 2 поля в CSV строке, получено {len(parts)}")
        
        patient_id, name = parts[0], parts[1]
        sex = parts[2] if len(parts) > 2 else None
        age = parts[3] if len(parts) > 3 else None
        
        # Преобразуем age в int, если он указан
        if age is not None and age.strip():
            try:
                age = int(age.strip())
            except ValueError:
                raise ValueError(f"Некорректное значение age: {age}")
        else:
            age = None
        
        return cls(patient_id.strip(), name.strip(), 
                   sex.strip() if sex else None, age)
    
    @classmethod
    def from_csv_file(cls, file_path, encoding='utf-8'):
        """
        Создает список экземпляров Person из CSV файла.
        
        Args:
            file_path (str): Путь к CSV файлу
            encoding (str): Кодировка файла (по умолчанию 'utf-8')
        
        Returns:
            list: Список объектов Person
        """
        persons = []
        
        with open(file_path, 'r', encoding=encoding) as file:
            csv_reader = csv.reader(file)
            
            # Пропускаем заголовок, если он есть (опционально)
            # next(csv_reader, None)
            
            for row_num, row in enumerate(csv_reader, start=1):
                if len(row) < 2:
                    raise ValueError(f"Строка {row_num}: ожидалось минимум 2 поля, получено {len(row)}")
                
                patient_id, name = row[0], row[1]
                sex = row[2] if len(row) > 2 else None
                age = row[3] if len(row) > 3 else None
                
                # Преобразуем age в int, если он указан
                if age is not None and age.strip():
                    try:
                        age = int(age.strip())
                    except ValueError:
                        raise ValueError(f"Строка {row_num}: некорректное значение age: {age}")
                else:
                    age = None
                
                persons.append(cls(patient_id.strip(), name.strip(),
                                   sex.strip() if sex else None, age))
        
        return persons
    
    @classmethod
    def from_csv_file_generator(cls, file_path, encoding='utf-8'):
        """
        Генератор для построчного чтения CSV файла (экономит память при больших файлах).
        
        Args:
            file_path (str): Путь к CSV файлу
            encoding (str): Кодировка файла
        
        Yields:
            Person: Объект Person
        """
        with open(file_path, 'r', encoding=encoding) as file:
            csv_reader = csv.reader(file)
            
            for row in csv_reader:
                if len(row) < 2:
                    continue  # Пропускаем некорректные строки
                
                patient_id, name = row[0], row[1]
                sex = row[2] if len(row) > 2 else None
                age = row[3] if len(row) > 3 else None
                
                # Преобразуем age в int, если он указан
                if age is not None and age.strip():
                    try:
                        age = int(age.strip())
                    except ValueError:
                        continue  # Пропускаем строки с некорректным age
                else:
                    age = None
                
                yield cls(patient_id.strip(), name.strip(),
                         sex.strip() if sex else None, age)
    
    def __repr__(self):
        return f"Person(patient_id='{self.patient_id}', name='{self.name}', sex='{self.sex}', age={self.age})"
    
    def get_info(self):
        """Возвращает информацию о человеке в виде строки"""
        age_str = f"{self.age} лет" if self.age is not None else "возраст не указан"
        sex_str = {None: "не указан", 'M': 'Мужской', 'F': 'Женский'}.get(self.sex, self.sex)
        return f"Пациент: {self.name} (ID: {self.patient_id}), Пол: {sex_str}, Возраст: {age_str}"
def clean_value(value):
    """
    Очищает значение от пробелов и возвращает None для пустых значений
    """
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None

def find_person_by_id(target_id: str, id_column: str = 'id', encoding: str = 'utf-8'):
    """
    Поиск Person по ID в CSV файле
    
    Args:
        target_id: искомый ID пациента
        file_path: путь к CSV файлу
        id_column: название столбца с ID (по умолчанию 'patient_id')
        name_column: название столбца с именем (по умолчанию 'name')
        encoding: кодировка файла (по умолчанию 'utf-8')
    
    Returns:
        Person: объект Person или None если не найдено
    """
    try:
        # Пробуем разные кодировки
        encodings = [encoding, 'cp1251', 'latin1', 'utf-8-sig']
        
        for enc in encodings:
            try:
                with open(SOURCE_PATH, 'r', encoding=enc) as file:
                    reader = csv.DictReader(file, delimiter=';')
                    # Очищаем названия столбцов от пробелов
                    if reader.fieldnames:
                        reader.fieldnames = [name.strip() for name in reader.fieldnames]
                    row_count = 0
                    # Ищем строку с нужным ID
                    for row in reader:
                        row_count += 1
                        # Очищаем значения во всей строке
                        cleaned_row = {}
                        for key, value in row.items():
                            cleaned_row[key.strip()] = clean_value(value)
                        current_id = cleaned_row.get(id_column, '')
                        
                        # Сравниваем ID
                        if str(current_id) == str(target_id):
                            name = cleaned_row.get('description', None)
                            sex = cleaned_row.get('sex', None)
                            age_str = cleaned_row.get('age', None)
                            
                            age = None
                            if age_str and str(age_str).isdigit():
                                age = int(age_str)
                            elif age_str:
                                try:
                                    # Пробуем преобразовать даже если есть точка (например, "19.0")
                                    age = int(float(age_str))
                                except (ValueError, TypeError):
                                    print(f"Предупреждение: некорректное значение возраста '{age_str}'")
                            
                            return {
                                'name': name,
                                'sex': sex if sex else None,
                                'age': age
                            }
                    
                    print(f"ID '{target_id}' не найден в таблице")
                    return None
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"Ошибка при чтении с кодировкой {enc}: {e}")
                continue
        
        print(f"Не удалось прочитать файл с доступными кодировками")
        return None
        
    except Exception as e:
        print(f"Ошибка при чтении файла: {e}")
        return None