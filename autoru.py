"""Получение ответов Auto.ru и чистый разбор HTML без сетевых вызовов в парсере."""


import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pandas as pd
from bs4 import BeautifulSoup
from car_photos import urls_json


class AutoRuAccessError(ValueError):
    """Выдача или карточка недоступна из текущей сессии."""


class CaptchaRequiredError(AutoRuAccessError):
    """Auto.ru требует подтверждения перед продолжением сбора."""


class AutoRuBlockedError(AutoRuAccessError):
    """Сайт явно ограничил доступ. Повторять запросы в этом запуске нельзя."""


BLOCKED_MESSAGE = "Доступ к сервису временно запрещён"


def check_access_limit(status, html=""):
    if status in (403, 429):
        raise AutoRuBlockedError(f"Auto.ru ограничил доступ (HTTP {status}). Сбор остановлен.")
    if BLOCKED_MESSAGE in html and 'class="RIS"' not in html:
        raise AutoRuBlockedError(f"Auto.ru: {BLOCKED_MESSAGE}. Сбор остановлен.")


def is_captcha_url(url):
    page = urlsplit(url)
    return page.hostname == "auto.ru" and page.path.rstrip("/").endswith(("/showcaptcha", "/showcaptchafast"))


def fetch_curl(url):
    """Получает текст ответа через системный curl и возвращает метаданные."""
    # Тело ответа пишется отдельно, а stdout остаётся для метаданных curl.
    with tempfile.TemporaryDirectory() as directory:
        body_path = Path(directory) / "response.txt"
        command = [
            "curl", "--disable", "--url", url,
            "--silent", "--show-error", "--connect-timeout", "10", "--max-time", "40",
            "--proto", "=https", "--output", str(body_path), "--write-out", "%{json}",
            "--location", "--max-redirs", "3", "--proto-redir", "=https",
        ]
        result = subprocess.run(command, text=True, capture_output=True, timeout=45)
        if result.returncode != 0:
            raise RuntimeError(f"curl завершился с кодом {result.returncode}: {result.stderr.strip()}")
        text = body_path.read_text(encoding="utf-8")

    # Сохраняем происхождение ответа и контрольную сумму его содержимого.
    stats = json.loads(result.stdout)
    metadata = {
        "requested_url": url,
        "effective_url": stats["url_effective"],
        "http_status": stats["http_code"],
        "content_type": stats["content_type"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "request_seconds": stats["time_total"],
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    return text, metadata


def read_snapshot(path):
    """Читает сохранённый ответ и проверяет его контрольную сумму."""
    # Читаем байты, чтобы CRLF в HTML не превратился в LF при чтении.
    text = path.read_bytes().decode("utf-8")
    metadata = json.loads(path.with_suffix(path.suffix + ".meta.json").read_text(encoding="utf-8"))
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != metadata["sha256"]:
        raise ValueError(f"Контрольная сумма не совпала: {path.name}")
    return text, metadata


def save_snapshot(path, text, metadata):
    """Сохраняет проверенный ответ вместе с метаданными."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.with_suffix(path.suffix + ".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def cleanup_snapshots(directory):
    """Удаляет HTML и их метаданные из папки сохранённого сбора."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Папка снимков не должна быть символической ссылкой")
    deleted_files = deleted_bytes = 0
    for path in directory.rglob("*"):
        if not path.name.endswith((".html", ".html.meta.json")):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        path.unlink()
        deleted_files += 1
        deleted_bytes += size
    return {"raw_files_deleted": deleted_files, "raw_bytes_deleted": deleted_bytes}


def prepare_card_cache(raw_dir, day):
    """Дневной кеш разобранных карточек общий для всех периодов одной площадки."""
    root = Path(raw_dir) / ".parsed_cards"
    directory = root / str(day)
    directory.mkdir(parents=True, exist_ok=True)
    for previous in root.iterdir():
        if (re.fullmatch(r"\d{4}-\d{2}-\d{2}", previous.name) and previous.name < str(day)
                and previous.is_dir() and not previous.is_symlink()):
            shutil.rmtree(previous)
    return directory


def read_cached_card(path, url):
    """Возвращает уже разобранную карточку; повреждённый кеш заполняется заново."""
    if not path.exists():
        return None
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
        card = records[0]
        if (isinstance(card, dict) and card.get("url") == url and str(card.get("offer_id")) == path.stem
                and "published_date" in card and "make" in card):
            if card["published_date"] is not None:
                card["published_date"] = pd.Timestamp(card["published_date"])
            return card
    except (ValueError, IndexError, KeyError, TypeError):
        return None
    return None


def save_cached_card(path, card):
    """Атомарно сохраняет поля карточки сразу после успешного разбора."""
    value = pd.DataFrame([card]).to_json(orient="records", date_format="iso", force_ascii=False)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as temporary:
        temporary.write(value)
    Path(temporary.name).replace(path)


def check_response(metadata, expected_url, html=""):
    """Останавливает разбор при HTTP-ошибке или переходе на другую страницу."""
    check_access_limit(metadata["http_status"], html)
    if is_captcha_url(metadata["effective_url"]):
        raise CaptchaRequiredError(
            f"Auto.ru запросил капчу (HTTP {metadata['http_status']}). "
            "Сбор остановлен до восстановления доступа для HTTP-сессии парсера."
        )
    if metadata["http_status"] != 200:
        raise ValueError(f"HTTP {metadata['http_status']}; ответ не используем как данные")
    if metadata["requested_url"] != expected_url or metadata["effective_url"] != expected_url:
        raise ValueError("Получен другой URL: возможны капча, вход или снятое объявление")


def get_text(parent, selector):
    """Извлекает текст элемента; отсутствие дополнительного поля оставляет пустым."""
    node = parent.select_one(selector)
    if node is None:
        return None
    return " ".join(node.get_text(" ", strip=True).split())


def integer_from_text(value):
    """Убирает единицу измерения и пробелы из одного целого числа."""
    if value is None:
        return None
    return int(re.sub(r"\D", "", value))

def read_product(html, html_meta, url):
    """Проверяет ответ карточки и читает её JSON-LD."""
    check_response(html_meta, url)
    soup = BeautifulSoup(html, "lxml")
    json_ld = [json.loads(node.get_text()) for node in soup.select('script[type="application/ld+json"]')]
    products = [item for item in json_ld if item.get("@type") == "Product"]

    if len(products) != 1 or soup.select_one('[data-testid="cardInfoSummary"]') is None:
        raise ValueError("Нет данных карточки: возможны капча, удаление или новая разметка Auto.ru")

    product = products[0]
    offer = product["offers"]
    if offer["url"] != url:
        raise ValueError("JSON-LD относится к другому объявлению")
    if offer["priceCurrency"] not in {"RUR", "RUB"}:
        raise ValueError("Валюта объявления изменилась; цену нельзя считать рублёвой")
    return soup, product


def read_properties(soup):
    """Читает характеристики по подписям строк."""
    summary = soup.select_one('[data-testid="cardInfoSummary"]')
    properties = {}
    for row in summary.select("li"):
        label = get_text(row, '[class*="SimpleRow__label-"], [class*="ComplexRow__cellTitle-"]')
        value = get_text(row, '[class*="SimpleRow__content-"], [class*="ComplexRow__cellValue-"]')
        if label is None or value is None:
            raise ValueError("Изменилась разметка строки характеристик")
        properties[label] = value
    return properties


def build_card(soup, product, properties, url, fetched_at):
    """Собирает поля одной карточки без сетевых запросов."""
    offer = product["offers"]
    offer_id = urlsplit(url).path.strip("/").split("/")[-1]

    # Форматы строки двигателя различаются: объём и л.с. либо л.с. и кВт.
    engine_text = properties["Двигатель"]
    engine_match = re.fullmatch(r"([\d.,]+) л, ([\d ]+) л\.с\., (.+)", engine_text)
    electric_match = re.fullmatch(r"([\d ]+) л\.с\., ([\d ]+) кВт, (.+)", engine_text)
    engine_volume_l = None
    engine_power_kw = None
    if engine_match:
        engine_l, engine_hp, fuel_type = engine_match.groups()
        engine_volume_l = float(engine_l.replace(",", "."))
    elif electric_match:
        engine_hp, engine_kw, fuel_type = electric_match.groups()
        engine_power_kw = integer_from_text(engine_kw)
    else:
        raise ValueError(f"Новый формат двигателя: {engine_text}")

    # Сохраняем число владельцев только при точном значении в карточке.
    owners_match = re.fullmatch(r"(\d+) (?:владелец|владельца|владельцев)", properties.get("Владельцы", ""))
    owners_count = int(owners_match.group(1)) if owners_match else None

    # Марку, модель и модификацию читаем из цепочки хлебных крошек.
    breadcrumbs = soup.select(".CardBreadcrumbs a[href]")
    catalog = {}
    for link in breadcrumbs:
        parts = urlsplit(link["href"]).path.strip("/").split("/")
        if "cars" not in parts or parts[-1] != "used":
            continue
        catalog_parts = parts[parts.index("cars") + 1:-1]
        catalog[len(catalog_parts)] = " ".join(link.get_text(" ", strip=True).split())

    # Дату сохраняем только когда в тексте указан полный год.
    published_text = get_text(soup, ".CardHead__creationDate")
    published_date = None
    date_match = re.fullmatch(r"(\d+) (\w+) (\d{4})", published_text or "")
    if date_match:
        day_text, month_text, year_text = date_match.groups()
        months = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
        published_date = pd.Timestamp(year=int(year_text), month=months.index(month_text) + 1, day=int(day_text))

    # Название продавца и его тип берём из отдельных блоков карточки.
    seller_link = soup.select_one("a.CardSellerNamePlace2__name[href], .CardSellerNamePlace2__name a[href]")
    seller_type = None
    if soup.select_one('[class*="CardSellerNamePrivate-"]') is not None:
        seller_type = "private"
    elif soup.select_one(".CardSellerNamePlace2__name_type_commercial") is not None:
        seller_type = "commercial"
    seller_name = seller_link.get("title") if seller_link else None

    card = {
        "source": "auto.ru",
        "offer_id": offer_id,
        "url": url,
        "observed_at": fetched_at,
        "published_date": published_date,
        "published_date_text": published_text,
        "title": get_text(soup, ".CardHead__title"),
        "make": catalog[1],
        "model": catalog[2],
        "generation": catalog.get(3),
        "modification": catalog.get(5),
        "year": int(product["productionDate"]),
        "price_rub": int(offer["price"]),
        "currency": "RUB",
        "currency_raw": offer["priceCurrency"],
        "availability": offer["availability"],
        "mileage_km": integer_from_text(properties["Пробег"]),
        "owners_count": owners_count,
        "owners_text": properties.get("Владельцы"),
        "engine_volume_l": engine_volume_l,
        "engine_power_hp": integer_from_text(engine_hp),
        "engine_power_kw": engine_power_kw,
        "fuel_type": fuel_type,
        "transmission": properties["Коробка"],
        "drive": properties["Привод"],
        "steering_wheel": properties["Руль"],
        "body_type": properties["Кузов"],
        "color": properties["Цвет"],
        "condition_text": properties.get("Состояние"),
        "pts_text": properties.get("ПТС"),
        "customs_text": properties.get("Таможня"),
        "trim": properties.get("Комплектация"),
        "annual_tax_rub": integer_from_text(properties.get("Налог")),
        "licence_plate_masked": properties.get("Госномер"),
        "vin_masked": get_text(soup, '[class*="CardVinReport2__vin-"]'),
        "city": get_text(soup, ".CardOwner .MetroListPlace__regionName"),
        "address": get_text(soup, ".CardOwner .MetroListPlace__address"),
        "metro": get_text(soup, ".CardOwner .MetroList__stationFirstName"),
        "seller_type": seller_type,
        "seller_name": seller_name,
        "seller_profile_url": seller_link["href"] if seller_link else None,
        "description": product["description"],
    }
    return card


def read_photos(product, offer_id):
    """Выбирает наибольший доступный размер каждого фото."""
    photos_df = pd.DataFrame([{
        "offer_id": offer_id,
        "photo_url": item["contentUrl"],
        "width": int(item["width"]),
        "height": int(item["height"]),
    } for item in product["image"]])
    photos_df["photo_key"] = photos_df["photo_url"].str.rsplit("/", n=1).str[0]
    photos_df["pixels"] = photos_df["width"] * photos_df["height"]
    photos_df = photos_df.sort_values("pixels", ascending=False).drop_duplicates("photo_key")
    photos_df = photos_df.drop(columns=["pixels"]).reset_index(drop=True)
    return photos_df


def check_card(card, soup, properties):
    """Сверяет основные поля между блоками HTML."""
    html_checks = pd.Series({
        "price_matches_html": card["price_rub"] == integer_from_text(get_text(soup, ".CardHead__price .OfferPriceCaption__price")),
        "year_matches_html": card["year"] == int(properties["Год выпуска"]),
        "id_matches_html": card["offer_id"].split("-")[0] == str(integer_from_text(get_text(soup, ".CardHead__id"))),
        "price_positive": card["price_rub"] > 0,
        "mileage_nonnegative": card["mileage_km"] >= 0,
        "photos_present": card["photo_count"] > 0,
    }, name="passed")
    if not html_checks.all():
        raise ValueError(f"Не прошли проверки: {html_checks[~html_checks].index.tolist()}")
    return html_checks



def parse_card(html, metadata, url):
    """Разбирает готовый HTML в словарь; не читает файлы и не обращается к сети."""
    soup, product = read_product(html, metadata, url)
    properties = read_properties(soup)
    card = build_card(soup, product, properties, url, metadata["fetched_at"])
    photos = read_photos(product, card["offer_id"])
    card["photo_count"] = len(photos)
    card["photo_urls"] = urls_json(photos["photo_url"].tolist())
    check_card(card, soup, properties)
    return card


def extract_listing_urls(html, metadata, url):
    """Извлекает только ссылки основного списка на одной загруженной странице."""
    check_response(metadata, url)
    soup = BeautifulSoup(html, "lxml")
    links = soup.select(".ListingCars__items .ListingItemTitle__link[href]")
    if not links:
        raise ValueError("Основной список объявлений отсутствует: проверьте ответ сайта")
    listing_parts = urlsplit(url).path.strip("/").split("/")
    make_slug = listing_parts[listing_parts.index("cars") + 1]
    urls = [urljoin(url, link["href"]).split("?")[0] for link in links]
    for offer_url in urls:
        parts = urlsplit(offer_url)
        if parts.scheme != "https" or parts.netloc != "auto.ru":
            raise ValueError("В списке найдена ссылка на другой сайт")
        if not re.fullmatch(rf"/cars/used/sale/{re.escape(make_slug)}/[^/]+/\d+-[0-9a-f]+/", parts.path):
            raise ValueError(f"Неожиданная ссылка в списке объявлений: {parts.path}")
    return list(dict.fromkeys(urls))


def extract_model_listing_routes(html, metadata, listing_url):
    """Извлекает модельные разделы марки из исходного адреса выдачи."""
    check_response(metadata, listing_url)
    soup = BeautifulSoup(html, "lxml")
    prefix = urlsplit(listing_url).path.rsplit("/used/", 1)[0] + "/"
    suffix = "/used/"
    routes = {}
    for link in soup.select("a[href]"):
        url = urljoin(listing_url, link["href"]).split("?")[0]
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != "auto.ru":
            continue
        if not parts.path.startswith(prefix) or not parts.path.endswith(suffix):
            continue
        slug = parts.path[len(prefix):-len(suffix)]
        if not slug or "/" in slug or slug == "all":
            continue
        routes.setdefault(slug, {
            "model_slug": slug,
            "model_name": " ".join(link.get_text(" ", strip=True).split()),
            "listing_url": url,
        })
    if not routes:
        raise ValueError("В HTML не найдены ссылки на модельные разделы")
    return list(routes.values())


def preprocess_cars_dataset(cars_df):
    """Готовит таблицу карточек к анализу; возвращает новую таблицу.

    На входе — исходный DataFrame парсера. На выходе — очищенные строки,
    даты без времени, числовые признаки и несколько признаков из текста.
    Исходный DataFrame сохраняется: можно сравнить данные до и после очистки.
    Пропуски и дорогие автомобили остаются в данных для дальнейшего анализа.
    """
    prepared_df = cars_df.copy().convert_dtypes()
    # Старые DataFrame в памяти ещё не содержат новую колонку ссылок.
    if "photo_urls" not in prepared_df.columns:
        prepared_df["photo_urls"] = pd.NA

    # Неразрывный пробел визуально похож на обычный, но мешает сравнивать строки.
    # Убираем пробелы по краям; пустую строку считаем отсутствующим значением.
    # В описании сохраняем переносы строк, в коротких полях схлопываем пробелы.
    for column in prepared_df.select_dtypes(include=["object", "string", "str"]).columns:
        values = prepared_df[column].astype("string")
        values = values.str.replace("\u00a0", " ", regex=False).str.strip()
        if column != "description":
            values = values.str.replace(r"\s+", " ", regex=True)
        prepared_df[column] = values.replace("", pd.NA)

    # Время загрузки хранится в UTC. Сначала переводим его в Москву, затем
    # берём календарную дату: поздний вечер UTC может быть следующим днём в Москве.
    # Дата размещения уже календарная; отсутствующий год остаётся неизвестным.
    observed = pd.to_datetime(prepared_df["observed_at"], utc=True)
    prepared_df["observed_at"] = observed.dt.tz_convert("Europe/Moscow").dt.tz_localize(None).dt.normalize()
    prepared_df["published_date"] = pd.to_datetime(prepared_df["published_date"]).dt.normalize()

    # Int64 с большой буквы поддерживает пропуски: неизвестное число владельцев
    # остаётся пустым, а известное число записывается в CSV как 3, а не 3.0.
    integer_columns = [
        "year", "price_rub", "mileage_km", "owners_count", "engine_power_hp",
        "engine_power_kw", "annual_tax_rub", "photo_count",
    ]
    prepared_df[integer_columns] = prepared_df[integer_columns].astype("Int64")
    prepared_df["engine_volume_l"] = prepared_df["engine_volume_l"].astype("Float64")

    # Для «4 и более» известно только минимальное число. Сохраняем это отдельно
    # от точного owners_count, чтобы модель не считала такую запись ровно четырьмя.
    prepared_df["owners_count_min"] = prepared_df["owners_text"].str.extract(r"^(\d+)", expand=False).astype("Int64")
    prepared_df["owners_count_is_lower_bound"] = prepared_df["owners_text"].str.contains("и более", regex=False)

    # «Бензин, газобаллонное оборудование» описывает сразу два признака.
    # Оставляем базовое топливо и отдельный флаг оборудования; тип газа неизвестен.
    prepared_df["has_gas_equipment"] = prepared_df["fuel_type"].str.contains("газобаллонное оборудование", regex=False)
    prepared_df["fuel_type"] = prepared_df["fuel_type"].str.split(",", n=1).str[0]
    prepared_df["availability"] = prepared_df["availability"].replace({
        "https://schema.org/InStock": "in_stock",
        "https://schema.org/PreOrder": "preorder",
    })
    prepared_df["pts_is_duplicate"] = prepared_df["pts_text"].map({
        "Дубликат": True, "Оригинал/Электронный": False,
    }).astype("boolean")

    # В trim сайт иногда пишет «17 опций» вместо названия комплектации.
    # Переносим счётчик в числовую колонку, а имя комплектации оставляем пустым.
    options = prepared_df["trim"].str.extract(r"^(\d+) опци(?:я|и|й)$", expand=False)
    prepared_df["equipment_options_count"] = options.astype("Int64")
    prepared_df["trim"] = prepared_df["trim"].mask(options.notna())

    # Из «8 августа» можно надёжно получить день и месяц, но нельзя получить год.
    # Эти два признака доступны даже там, где полная published_date отсутствует.
    date_parts = prepared_df["published_date_text"].str.extract(r"^(\d+) ([а-яё]+)")
    month_names = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
    month_numbers = dict(zip(month_names, range(1, 13)))
    prepared_df["published_day"] = date_parts[0].astype("Int64")
    prepared_df["published_month"] = date_parts[1].map(month_numbers).astype("Int64")
    # Возраст в календарных годах рассчитан на дату получения конкретной карточки.
    prepared_df["car_age_years"] = (prepared_df["observed_at"].dt.year - prepared_df["year"]).astype("Int64")

    # Все булевые признаки переводим в числа: True → 1, False → 0.
    # Int64 сохраняет пропуски: неизвестное значение не превращается в «нет».
    # В CSV получим 1/0 и пустые поля, без True/False и десятичного суффикса.
    boolean_columns = prepared_df.select_dtypes(include=["bool", "boolean"]).columns
    prepared_df[boolean_columns] = prepared_df[boolean_columns].astype("Int64")

    # Происхождение и позиции выдачи остаются в исходной таблице парсера.
    # Для анализа сохраняем ID и URL объявления, но убираем служебную пагинацию.
    # errors='ignore' позволяет применить функцию и к одной карточке без пагинации.
    prepared_df = prepared_df.drop(columns=[
        "source", "currency_raw", "listing_position", "model_slug",
        "listing_page_number", "listing_page_url", "listing_observed_at",
    ], errors="ignore")
    photo_urls = prepared_df.pop("photo_urls")
    prepared_df["photo_urls"] = photo_urls
    return prepared_df
