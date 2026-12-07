import numpy as np

MIN_LENGTH = 256


def prepare_signal(arr, n_leads):
    """Приводит загруженный массив к форме (отведения, отсчёты) и типу float32."""
    arr = np.asarray(arr)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("Массив должен быть числовым.")
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError("Ожидается массив из двух осей: отведения и отсчёты.")
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    if arr.shape[0] != n_leads:
        raise ValueError(f"Модель ждёт {n_leads} отведений, а в файле {arr.shape[0]}.")
    if arr.shape[1] < MIN_LENGTH:
        raise ValueError(f"Запись слишком короткая: нужно не меньше {MIN_LENGTH} отсчётов.")
    return np.ascontiguousarray(np.nan_to_num(arr.astype(np.float32)))


def preview(x, points=600):
    """Первое отведение, сжатое до нескольких сотен точек для рисунка на странице."""
    lead = x[0]
    step = max(1, len(lead) // points)
    return [round(float(v), 4) for v in lead[::step][:points]]
