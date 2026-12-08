# ДТП в Брянской области
Исследование 10 114 ДТП за полные 2015–2025 годы. Интерактивный дашборд на Streamlit объединяет временные срезы, географические карты и статистические проверки. Подготовка данных, размеры эффектов и доверительные интервалы описаны в [отчёте](solution/analysis.md).

![Число зарегистрированных ДТП по годам](docs/result.png)

## Запуск
Скачайте GeoJSON Брянской области с [Карты ДТП](https://dtp-stat.ru/opendata/) и поместите файл в `data/raw/brianskaia-oblast.geojson`. Из корня проекта выполните:

```bash
python -m pip install -r solution/requirements.txt
python -m streamlit run solution/app.py
```
