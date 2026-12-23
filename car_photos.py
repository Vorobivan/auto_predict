"""Прямые ссылки на фотографии из открытых данных объявления."""

import json
import re


INDIRECT_INTERIOR_VIEW = re.compile(
    r"\b(?:через(?: \w+){0,2} (?:стекл\w*|окн\w*)|из багажника"
    r"|through (?:the )?(?:windshield|windscreen|windows?|glass)|from (?:the )?(?:trunk|boot))\b",
    re.IGNORECASE,
)


def image_urls(images):
    """Выбирает наибольший размер каждого снимка; ID изображения не считает URL."""
    urls = []
    for image in images:
        url = None
        if isinstance(image, str) and image.startswith(("https://", "//")):
            url = image
        elif isinstance(image, dict):
            sizes = image.get("sizes", image)
            dimensions = [size for size in sizes if re.fullmatch(r"\d+x\d+", size)]
            if dimensions:
                largest = max(dimensions, key=lambda size: int(size.split("x")[0]) * int(size.split("x")[1]))
                url = sizes[largest]
        if url is not None:
            urls.append("https:" + url if url.startswith("//") else url)
    return list(dict.fromkeys(urls))


def urls_json(urls):
    """Хранит список в CSV как JSON; неизвестные ссылки оставляет пропуском."""
    return json.dumps(urls, ensure_ascii=False) if urls is not None else None


def interior_photo_numbers(notes, photo_count):
    """Возвращает номера кадров с водительским сиденьем и рулём."""
    views = notes.get("interior_views")
    if not isinstance(views, dict):
        return ()
    numbers = (views.get("driver_seat"), views.get("steering_wheel"))
    if not all(type(number) is int and 1 <= number <= photo_count for number in numbers):
        return ()

    explanation = notes.get("notes")
    if isinstance(explanation, str) and INDIRECT_INTERIOR_VIEW.search(explanation):
        return ()
    return numbers
