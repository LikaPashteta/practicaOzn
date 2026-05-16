import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------- 1. ЗАГРУЗКА И ПРЕОБРАЗОВАНИЕ ДАННЫХ -----------------------------
# Файл numbcsv содержит числа в формате 1.0 (каждое на новой строке или в виде списка)
file_path = "numb.csv"
data_raw = []

try:
    with open(file_path, "r") as f:
        content = f.read()
        # Попробуем найти все числа с плавающей точкой в содержимом
        # (сработает как для списка [1.0, 2.3,...], так и для чисел по одному на строку)
        import re
        numbers = re.findall(r"[-+]?\d*\.\d+|\d+", content)
        data_raw = [float(x) for x in numbers]
    print(f"[ЛОГ] Загружено {len(data_raw)} чисел из файла {file_path}")
except FileNotFoundError:
    print(f"[ЛОГ] Файл {file_path} не найден. Генерируем тестовые данные (1000 чисел).")
    # Генерация демонстрационных данных (нормальное распределение + выбросы)
    np.random.seed(42)
    data_raw = list(np.random.normal(100, 15, 950)) + [500, -200, 300, 1500, -500, 1000, 2000, -1000, 750, 1250]
    np.random.shuffle(data_raw)
    print(f"[ЛОГ] Сгенерировано {len(data_raw)} чисел.")

# Округление каждого числа в большую сторону (ceil) и преобразование в int
data_rounded = [math.ceil(x) for x in data_raw]
print(f"[ЛОГ] После округления вверх получено {len(data_rounded)} целых чисел.")
print(f"Первые 10 значений: {data_rounded[:10]}")

# ----------------------------- 2. ОЧИСТКА ДАННЫХ -----------------------------
# Преобразуем в Series для удобства
series_raw = pd.Series(data_rounded)

# 2.1 Удаление "мусора" — нечисловые значения (у нас уже числа, пропускаем)
# 2.2 Типизация — убедимся, что тип int
series_clean = series_raw.copy()

# 2.3 Удаление экстремальных значений (выбросов) по методу IQR
Q1 = series_clean.quantile(0.25)
Q3 = series_clean.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = series_clean[(series_clean < lower_bound) | (series_clean > upper_bound)]
print(f"[ЛОГ] Обнаружено {len(outliers)} выбросов (по правилу 1.5*IQR).")
print(f"  Границы: нижняя = {lower_bound:.2f}, верхняя = {upper_bound:.2f}")
print(f"  Удалённые значения: {outliers.tolist() if len(outliers) <= 20 else outliers[:20].tolist() + ['...']}")

# Удаляем выбросы
series_clean = series_clean[(series_clean >= lower_bound) & (series_clean <= upper_bound)]
print(f"[ЛОГ] После удаления выбросов осталось {len(series_clean)} значений.")

# ----------------------------- 3. ФОРМИРОВАНИЕ ОБЪЕКТА ДЛЯ РАБОТЫ -----------------------------
# Используем массив numpy и Series pandas (для удобства статистик)
data_array = np.array(series_clean)
data_series = series_clean.copy()  # уже Series
print(f"[ЛОГ] Сформирован массив NumPy размером {data_array.size} и Pandas Series.")

# ----------------------------- 4. РАСЧЁТ СТАТИСТИЧЕСКИХ ХАРАКТЕРИСТИК -----------------------------
# Интерквартильный размах
q1 = np.percentile(data_array, 25)
q3 = np.percentile(data_array, 75)
iqr_val = q3 - q1

# Мода (может быть несколько значений, возьмём первое)
mode_res = data_series.mode()
mode_val = mode_res.iloc[0] if not mode_res.empty else None

# Асимметрия (skew)
skew_val = stats.skew(data_array)

# Дисперсия
variance_val = np.var(data_array, ddof=1)  # ddof=1 для выборочной дисперсии

# Среднеквадратическое отклонение
std_val = np.std(data_array, ddof=1)

print("\n=== РАССЧИТАННЫЕ СТАТИСТИКИ ===")
print(f"Интерквартильный размах (IQR): {iqr_val:.4f}")
print(f"Мода: {mode_val}")
print(f"Асимметрия: {skew_val:.6f}")
print(f"Дисперсия: {variance_val:.4f}")
print(f"Среднеквадратическое отклонение: {std_val:.4f}")
print("================================\n")

# ----------------------------- 5. ВИЗУАЛИЗАЦИЯ -----------------------------
plt.style.use('ggplot')
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# 5.1 Линейный график исходных (очищенных) данных
axes[0].plot(data_series.index, data_series.values, color='blue', linewidth=0.8)
axes[0].set_title('Линейный график исходных данных')
axes[0].set_xlabel('Индекс')
axes[0].set_ylabel('Значение')

# 5.2 График отсортированных значений (по возрастанию)
sorted_vals = np.sort(data_array)
axes[1].plot(sorted_vals, color='green', marker='.', linestyle='-', markersize=2)
axes[1].set_title('График отсортированных значений (по возрастанию)')
axes[1].set_xlabel('Порядковый номер')
axes[1].set_ylabel('Значение')

# 5.3 График кумулятивной суммы
cumsum_vals = np.cumsum(data_array)
axes[2].plot(cumsum_vals, color='red', linewidth=1)
axes[2].set_title('График кумулятивной суммы')
axes[2].set_xlabel('Индекс')
axes[2].set_ylabel('Накопленная сумма')

plt.tight_layout()
plt.savefig('visualization.png', dpi=150)
plt.show()
print("[ЛОГ] Визуализации сохранены в файл visualization.png и показаны на экране.")

# ----------------------------- 6. АНАЛИЗ ПРОПУСКОВ -----------------------------
# Проверим, есть ли NaN в нашей Series (после очистки их быть не должно, но для демонстрации)
missing = data_series.isna().sum()
print(f"\n[ЛОГ] Пропуски в данных: {missing}")

if missing > 0:
    print("[ЛОГ] Обнаружены пропуски. Заполняем медианным значением.")
    median_val = data_series.median()
    data_series_filled = data_series.fillna(median_val)
    print(f"  Заполнено {missing} пропусков медианой = {median_val}")
else:
    print("[ЛОГ] Пропусков нет. Заполнение не требуется.")
    data_series_filled = data_series.copy()

# ----------------------------- 7. ГРУППИРОВКА ПО КАТЕГОРИАЛЬНОМУ ПРИЗНАКУ -----------------------------
# Создадим признак "день недели" на основе индекса (предполагаем, что данные идут подряд по дням)
# Первый элемент — понедельник (0=Mon, 1=Tue, ..., 6=Sun)
weekdays = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
data_with_dow = data_series_filled.to_frame(name='value')
data_with_dow['day_of_week'] = [weekdays[i % 7] for i in range(len(data_with_dow))]

# Группировка и вывод статистик по группам
grouped = data_with_dow.groupby('day_of_week')['value'].agg(['count', 'mean', 'std', 'median'])
print("\n=== ГРУППИРОВКА ПО ДНЯМ НЕДЕЛИ ===")
print(grouped)
print("==================================\n")

# ----------------------------- 8. НАИБОЛЬШИЕ И НАИМЕНЬШИЕ ЗНАЧЕНИЯ -----------------------------
unique_vals = np.unique(data_array)  # уникальные, чтобы не дублировать при топ-3
top3 = np.sort(unique_vals)[-3:][::-1]   # три наибольших
bottom3 = np.sort(unique_vals)[:3]        # три наименьших

print("=== ЭКСТРЕМАЛЬНЫЕ ЗНАЧЕНИЯ ===")
print(f"Три наибольших значения: {top3}")
print(f"Три наименьших значения: {bottom3}")
print("==============================\n")

# ----------------------------- 9. ФОРМУЛИРОВКА И ПРОВЕРКА ГИПОТЕЗЫ -----------------------------
# Гипотеза H0: средние значения по дням недели равны (нет сезонности)
# Альтернатива H1: хотя бы один день отличается
# Используем однофакторный дисперсионный анализ (ANOVA)

groups = [group['value'].values for name, group in data_with_dow.groupby('day_of_week')]
f_stat, p_value = stats.f_oneway(*groups)

print("=== ПРОВЕРКА ГИПОТЕЗЫ ===")
print("Гипотеза H0: средние значения показателя по дням недели одинаковы (сезонность отсутствует).")
print(f"Результат ANOVA: F-статистика = {f_stat:.4f}, p-value = {p_value:.6f}")
alpha = 0.05
if p_value < alpha:
    print("Отвергаем H0: данные свидетельствуют о наличии сезонных различий (p-value < 0.05).")
else:
    print("Нет оснований отвергнуть H0: статистически значимых различий по дням недели не обнаружено.")
print("========================\n")

print("Все задания успешно выполнены.")