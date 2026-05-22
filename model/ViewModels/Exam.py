from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
import json
import csv

import pandas as pd
import sys
import os
from io import StringIO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from Person import *
from HarmfullFactorClass import *

@dataclass
class SpecialistConclusion:
    """
    Заключение одного профильного врача.
    Соответствует объекту внутри JSON-массива specialist_conclusions.
    """
    specialist: str
    consultation_date: datetime
    conclusion: str
    health_group: str
    mkb_code: str
    mkb_description: str

    @classmethod
    def from_dict(cls, data: dict) -> 'SpecialistConclusion':
        """Создаёт объект из словаря, преобразуя строку даты в datetime."""
        return cls(
            specialist=data['specialist'],
            consultation_date=datetime.fromisoformat(data['consultation_date'].replace(' ', 'T')),
            conclusion=data['conclusion'],
            health_group=data['health_group'],
            mkb_code=data['mkb_code'],
            mkb_description=data['mkb_description']
        )

    def to_dict(self) -> dict:
        """Преобразует объект обратно в словарь для сериализации."""
        return {
            'specialist': self.specialist,
            'consultation_date': self.consultation_date.isoformat(sep=' ', timespec='milliseconds'),
            'conclusion': self.conclusion,
            'health_group': self.health_group,
            'mkb_code': self.mkb_code,
            'mkb_description': self.mkb_description
        }
@dataclass
class Exam:
    """
    Класс, представляющий заключение профпатолога (одна строка).
    Содержит информацию о профосмотре, вредных факторах и заключениях врачей.
    """
    exam_row_id: str
    medical_exam_id: str
    patient_id: str
    consultation_date: datetime
    assigned_harmful_factors: str  # Коды через '; '
    specialist_conclusions_raw: str  # JSON-строка из базы
    contraindicated_factors: str     # Целевая колонка (коды через '; ')
    has_contraindications: bool      # Бинарный таргет
    profpathologist_conclusion: str = ""
    profpathologist_health_group: str = ""
    profpathologist_mkb_code: str = ""
    profpathologist_mkb_description: str = ""

    # Дополнительные поля, заполняемые после парсинга
    specialist_conclusions: List[SpecialistConclusion] = field(default_factory=list, repr=False)

    def __post_init__(self):
        """Автоматически парсим JSON при создании объекта."""
        if self.specialist_conclusions_raw and isinstance(self.specialist_conclusions_raw, str):
            self.parse_specialist_conclusions()

    def parse_specialist_conclusions(self) -> None:
        """Преобразует JSON-строку в список объектов SpecialistConclusion."""
        try:
            data = json.loads(self.specialist_conclusions_raw)
            self.specialist_conclusions = [SpecialistConclusion.from_dict(item) for item in data]
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Ошибка парсинга JSON для exam_row_id={self.exam_row_id}: {e}")
            self.specialist_conclusions = []

    @property
    def harmful_factors_list(self) -> List[str]:
        """Возвращает список вредных факторов (разбивает строку с разделителем '; ')."""
        if not self.assigned_harmful_factors:
            return []
        return [f.strip() for f in self.assigned_harmful_factors.split(';') if f.strip()]

    @property
    def contraindicated_factors_list(self) -> List[str]:
        """Возвращает список противопоказанных факторов."""
        if not self.contraindicated_factors:
            return []
        return [f.strip() for f in self.contraindicated_factors.split(';') if f.strip()]

    @classmethod
    def from_row(cls, row: dict) -> 'Exam':
        """
        Создаёт объект Exam из сырого словаря строки БД.
        Предполагается, что ключи совпадают с именами полей.
        """
        return cls(
            exam_row_id=row['exam_row_id'],
            medical_exam_id=row['medical_exam_id'],
            patient_id=row['patient_id'],
            consultation_date=datetime.fromisoformat(row['consultation_date'].replace(' ', 'T')),
            assigned_harmful_factors=row.get('assigned_harmful_factors', ''),
            specialist_conclusions_raw=row.get('specialist_conclusions', '[]'),
            contraindicated_factors=row.get('contraindicated_factors', ''),
            has_contraindications=row.get('has_contraindications', False)
        )

    def to_dict(self, include_parsed: bool = False) -> dict:
        """
        Преобразует объект в словарь для сохранения.
        Если include_parsed=True, добавляет поле с разобранными заключениями.
        """
        result = {
            'exam_row_id': self.exam_row_id,
            'medical_exam_id': self.medical_exam_id,
            'patient_id': self.patient_id,
            'consultation_date': self.consultation_date.isoformat(sep=' ', timespec='milliseconds'),
            'assigned_harmful_factors': self.assigned_harmful_factors,
            'specialist_conclusions': self.specialist_conclusions_raw,
            'contraindicated_factors': self.contraindicated_factors,
            'has_contraindications': self.has_contraindications
        }
        if include_parsed:
            result['parsed_specialist_conclusions'] = [c.to_dict() for c in self.specialist_conclusions]
        return result

    def get_specialists_summary(self) -> str:
        """Возвращает краткую сводку по заключениям врачей (для отладки/логов)."""
        if not self.specialist_conclusions:
            return "Нет заключений"
        return "; ".join([
            f"{c.specialist}: {c.conclusion} (группа {c.health_group})"
            for c in self.specialist_conclusions
        ])
    
    @classmethod
    def from_csv_row(cls, csv_row: str) -> 'Exam':
        """
        Альтернативный метод с использованием pandas для надёжного парсинга.
        """
        try:
            # Читаем строку как DataFrame
            df = pd.read_csv(
                StringIO(csv_row),
                header=None,
                names=['exam_row_id', 'medical_exam_id', 'patient_id', 'consultation_date',
                       'profpathologist_conclusion', 'health_group', 'mkb_code', 'mkb_description',
                       'assigned_harmful_factors', 'specialist_conclusions',
                       'contraindicated_factors', 'has_contraindications'],
                dtype=str,
                keep_default_na=False,
                na_filter=False
            )
            
            row = df.iloc[0]
            
            # Парсим дату
            consultation_date = datetime.min
            if row['consultation_date']:
                try:
                    consultation_date = cls._parse_datetime(row['consultation_date'])
                except ValueError:
                    consultation_date = datetime.min
            
            # Преобразуем has_contraindications
            has_contraindications_str = row['has_contraindications'].strip().lower()
            has_contraindications = has_contraindications_str in ('true', '1', 'yes', 't')
            
            # Создаём объект
            exam = cls(
                exam_row_id=row['exam_row_id'],
                medical_exam_id=row['medical_exam_id'],
                patient_id=row['patient_id'],
                consultation_date=consultation_date,
                assigned_harmful_factors=row['assigned_harmful_factors'],
                specialist_conclusions_raw=row['specialist_conclusions'] if row['specialist_conclusions'] else '[]',
                contraindicated_factors=row['contraindicated_factors'],
                has_contraindications=has_contraindications
            )
            
            # Сохраняем данные профпатолога
            exam.profpathologist_conclusion = row['profpathologist_conclusion']
            exam.profpathologist_health_group = row['health_group']
            exam.profpathologist_mkb_code = row['mkb_code']
            exam.profpathologist_mkb_description = row['mkb_description']
            
            return exam
            
        except Exception as e:
            print(f"Ошибка при обработке: {e}")
            return None

    @staticmethod
    def _parse_datetime(datetime_str: str) -> datetime:
        """
        Парсит дату/время из различных форматов.
        Корректно обрабатывает ведущие нули в часах, минутах, секундах.
        
        Args:
            datetime_str: Строка с датой и временем
        
        Returns:
            datetime: Распарсенный объект datetime
        """
        if not datetime_str:
            raise ValueError("Пустая строка даты/времени")
        
        # Удаляем лишние пробелы
        datetime_str = datetime_str.strip()
        
        # Пробуем различные форматы даты
        formats = [
            '%Y-%m-%d %H:%M:%S.%f',  # 2025-05-27 13:56:10.000
            '%Y-%m-%d %H:%M:%S',     # 2025-05-27 13:56:10
            '%Y-%m-%d %H:%M',        # 2025-05-27 13:56
            '%Y-%m-%d',              # 2025-05-27
            '%d.%m.%Y %H:%M:%S',     # 27.05.2025 13:56:10
            '%d.%m.%Y',              # 27.05.2025
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(datetime_str, fmt)
            except ValueError:
                continue
        
        # Если ни один формат не подошёл, пробуем через fromisoformat
        try:
            # Заменяем пробел на T для ISO формата
            return datetime.fromisoformat(datetime_str.replace(' ', 'T'))
        except ValueError:
            raise ValueError(f"Не удалось распарсить дату/время: {datetime_str}")
  
    def get_patient_info(self) -> Optional[dict]:
        """
        Returns:
            Информация о пациенте или None, если функция вернула None
        """
        if not self.patient_id:
            return None
        return find_person_by_id(self.patient_id)
@dataclass
class Consultation:
    """
    Вспомогательный класс для работы с отдельным заключением профильного врача.
    Позволяет группировать и анализировать данные по специалистам независимо от Exam.
    """
    consultation_id: str  # Можно составить как f"{exam_row_id}_{specialist}"
    exam_row_id: str
    medical_exam_id: str
    patient_id: str
    specialist: str
    consultation_date: datetime
    conclusion: str
    health_group: str
    mkb_code: str
    mkb_description: str

    @classmethod
    def from_specialist_conclusion(cls, exam_row_id: str, medical_exam_id: str,
                                   patient_id: str, specialist_conclusion: SpecialistConclusion,
                                   idx: int) -> 'Consultation':
        """Создаёт Consultation из объекта SpecialistConclusion и родительских ID."""
        return cls(
            consultation_id=f"{exam_row_id}_{idx}_{specialist_conclusion.specialist.replace(' ', '_')}",
            exam_row_id=exam_row_id,
            medical_exam_id=medical_exam_id,
            patient_id=patient_id,
            specialist=specialist_conclusion.specialist,
            consultation_date=specialist_conclusion.consultation_date,
            conclusion=specialist_conclusion.conclusion,
            health_group=specialist_conclusion.health_group,
            mkb_code=specialist_conclusion.mkb_code,
            mkb_description=specialist_conclusion.mkb_description
        )

    def to_dict(self) -> dict:
        """Преобразует в словарь для экспорта (например, в CSV или другую БД)."""
        return {
            'consultation_id': self.consultation_id,
            'exam_row_id': self.exam_row_id,
            'medical_exam_id': self.medical_exam_id,
            'patient_id': self.patient_id,
            'specialist': self.specialist,
            'consultation_date': self.consultation_date.isoformat(sep=' ', timespec='milliseconds'),
            'conclusion': self.conclusion,
            'health_group': self.health_group,
            'mkb_code': self.mkb_code,
            'mkb_description': self.mkb_description
        }
