"""Асинхронный сбор по датам публикации и обновление общего CSV."""

import asyncio
import hashlib
import json
import os
import ssl
from contextlib import asynccontextmanager
from datetime import datetime
from email.utils import formatdate
from http.cookies import SimpleCookie
from itertools import batched
from pathlib import Path
from time import time
from urllib.parse import parse_qs, urlencode, urlsplit
from zoneinfo import ZoneInfo

import aiohttp
import certifi
import pandas as pd
from bs4 import BeautifulSoup, SoupStrainer
from yarl import URL
from car_photos import image_urls, urls_json

from autoru import (
    AutoRuAccessError, AutoRuBlockedError, CaptchaRequiredError, BLOCKED_MESSAGE,
    check_access_limit, check_response, is_captcha_url,
    extract_listing_urls, extract_model_listing_routes,
    build_card, check_card, get_text, read_properties,
    cleanup_snapshots, preprocess_cars_dataset, read_snapshot, save_snapshot,
    prepare_card_cache, read_cached_card, save_cached_card,
)


LISTING_URL = "https://auto.ru/moskva/cars/mercedes/used/"
MANUFACTURERS = {
    "Mercedes-Benz": "mercedes",
    "Skoda": "skoda",
    "BMW": "bmw",
    "Kia": "kia",
    "Hyundai": "hyundai",
    "Chery": "chery",
    "Toyota": "toyota",
    "Volkswagen": "volkswagen",
    "Nissan": "nissan",
    "Ford": "ford",
    "Audi": "audi",
    "Renault": "renault",
    "Mitsubishi": "mitsubishi",
    "Chevrolet": "chevrolet",
    "Mazda": "mazda",
    "Geely": "geely",
    "Haval": "haval",
}
HISTORY_START_DAY = "2026-01-01"
REQUEST_PAUSE_SECONDS = 2
MOSCOW = ZoneInfo("Europe/Moscow")
STATE_ROOT = Path(os.getenv("AUTO_PREDICT_STATE_DIR", str(Path(__file__).resolve().parent)))
SESSION_PATH = STATE_ROOT / "data/processed/autoru_browser_session.json"
# Обычный браузерный User-Agent позволяет получить JSON страницы вместе с HTML.
# После ручного подтверждения Auto.ru используем сохранённую браузерную сессию.
PUBLIC_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
}


@asynccontextmanager
async def chrome_page(session_path, headless):
    """Открывает одну вкладку в профиле проекта и закрывает Chrome при выходе."""
    from playwright.async_api import Error as PlaywrightError, async_playwright

    profile_path = Path(session_path).parent / "autoru_browser_profile"
    try:
        async with async_playwright() as playwright:
            context = await playwright.chromium.launch_persistent_context(
                str(profile_path), channel="chrome", headless=headless,
            )
            try:
                page = context.pages[0] if context.pages else await context.new_page()
                yield page
            finally:
                await context.close()
    except PlaywrightError as error:
        # Диагностика Playwright может включать адрес капчи с параметрами сессии.
        reason = str(error).partition("\n")[0].split("https://")[0].strip() or type(error).__name__
        raise AutoRuAccessError(f"Ошибка Chrome при загрузке Auto.ru: {reason}") from error


async def open_browser_url(page, url, *, headless=False, timeout=300):
    """Дожидается решения пользователя и берёт ответ после проверки без перезагрузки."""
    response = None

    def track_document(incoming):
        nonlocal response
        if incoming.request.is_navigation_request() and incoming.frame == page.main_frame:
            response = incoming

    page.on("response", track_document)
    try:
        initial = await page.goto(url, wait_until="domcontentloaded", timeout=40_000)
        if initial is None:
            raise AutoRuAccessError("Chrome не получил ответ Auto.ru.")
        check_access_limit(initial.status)
        if not is_captcha_url(initial.url):
            return initial

        deadline = asyncio.get_running_loop().time() + timeout
        if not headless:
            print("Auto.ru запросил проверку. Если в Chrome появилась капча, пройдите её.", flush=True)
        while asyncio.get_running_loop().time() < deadline:
            if response is not None:
                check_access_limit(response.status)
                if response.url == url and page.url == url:
                    return response
            if await page.get_by_text(BLOCKED_MESSAGE).count():
                raise AutoRuBlockedError(f"Auto.ru: {BLOCKED_MESSAGE}. Сбор остановлен.")
            if headless and is_captcha_url(page.url) and urlsplit(page.url).path.rstrip("/").endswith("/showcaptcha"):
                raise CaptchaRequiredError("Auto.ru требует ручную капчу. Запустите сбор в терминале или тетрадке.")
            await asyncio.sleep(1)
        raise CaptchaRequiredError("Истекло время ожидания проверки Auto.ru.")
    finally:
        page.remove_listener("response", track_document)


async def restore_browser_session(session_path=SESSION_PATH, timeout=300, headless=False):
    """Обновляет сессию через Chrome; видимый режим позволяет пройти капчу вручную."""
    session_path = Path(session_path)
    async with chrome_page(session_path, headless) as page:
        await open_browser_url(page, LISTING_URL, headless=headless, timeout=timeout)
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if await page.get_by_text(BLOCKED_MESSAGE).count():
                raise AutoRuBlockedError(f"Auto.ru: {BLOCKED_MESSAGE}. Сбор остановлен.")
            if urlsplit(page.url).hostname == "auto.ru" and await page.locator(".ListingCars__items").count():
                # HeadlessChrome получает HTML без JSON карточек: сохраняем обычный UA HTTP-парсера.
                if headless:
                    user_agent = PUBLIC_HEADERS["User-Agent"]
                    if session_path.exists():
                        user_agent = json.loads(session_path.read_text(encoding="utf-8"))["user_agent"]
                else:
                    user_agent = await page.evaluate("navigator.userAgent")
                state = {
                    "user_agent": user_agent,
                    "cookies": await page.context.cookies(["https://auto.ru/"]),
                    "saved_at": datetime.now(MOSCOW).isoformat(),
                }
                session_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = session_path.with_suffix(".tmp")
                temporary_path.touch(mode=0o600)
                temporary_path.chmod(0o600)
                temporary_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
                temporary_path.replace(session_path)
                print("Выдача открылась в Chrome. Сессия Auto.ru сохранена.", flush=True)
                return
            await asyncio.sleep(2)
        raise TimeoutError("Ожидание выдачи Auto.ru истекло. Повторите восстановление сессии.")


def load_browser_session(session_path=SESSION_PATH):
    """Читает User-Agent и cookies Auto.ru для текущего HTTP-клиента."""
    headers = PUBLIC_HEADERS.copy()
    cookie_jar = aiohttp.CookieJar()
    if session_path is None or not Path(session_path).exists():
        return headers, cookie_jar

    state = json.loads(Path(session_path).read_text(encoding="utf-8"))
    headers["User-Agent"] = state["user_agent"]
    for cookie in state["cookies"]:
        if cookie["domain"].lstrip(".") != "auto.ru":
            continue
        expires = cookie.get("expires", -1)
        if expires > 0 and expires <= time():
            continue
        scoped = SimpleCookie()
        scoped[cookie["name"]] = cookie["value"]
        scoped[cookie["name"]]["path"] = cookie.get("path", "/")
        scoped[cookie["name"]]["secure"] = cookie.get("secure", True)
        if expires > 0:
            scoped[cookie["name"]]["expires"] = formatdate(expires, usegmt=True)
        cookie_jar.update_cookies(scoped, response_url=URL("https://auto.ru/"))
    return headers, cookie_jar


def read_page_state(html):
    """Читает открытый JSON страницы: сайт разбивает его на перемешанные части."""
    soup = BeautifulSoup(html, "lxml", parse_only=SoupStrainer("script"))
    chunks = soup.select('script.RIS[type="application/json"]')
    if not chunks:
        raise ValueError("Нет JSON с точными датами: возможны капча или новая разметка")
    # Порядок задаёт сама страница: ID части XOR ключ webpack даёт её позицию.
    # Ключ меняется; простая сортировка ID работала только для прежнего значения.
    # Один цельный JSON в учебном HTML не требует сборки из частей.
    if len(chunks) > 1:
        config = json.loads(soup.select_one("#app-config-client").get_text())
        webpack_key = config["webpack"]
        chunks = sorted(chunks, key=lambda node: int(node["data-webpack-chunk-id"]) ^ webpack_key)
    return json.loads("".join(node.get_text() for node in chunks))


def offer_publication_day(offer):
    """Возвращает точный день даты размещения, которую сейчас показывает Auto.ru."""
    # displayed_creation_date — Unix-время в миллисекундах, с известным годом.
    # Не используем update_date и не угадываем год из текста «10 октября».
    milliseconds = int(offer["additional_info"]["displayed_creation_date"])
    timestamp = pd.to_datetime(milliseconds, unit="ms", utc=True)
    return timestamp.tz_convert("Europe/Moscow").tz_localize(None).normalize()


def read_dated_listing(html, metadata, page_url, page_number, allow_tail=False, *, require_date_sort=False):
    """Читает даты основной выдачи и её доступную пагинацию."""
    check_response(metadata, page_url)
    data = read_page_state(html)["listing"]["data"]
    pagination = data["pagination"]
    current_page = int(pagination["current"])
    # На дополнительной последней странице сайт иногда ошибочно пишет current=1.
    # Её счётчик и новые ID отдельно проверяет parse_cars перед добавлением строк.
    if current_page != page_number and not (allow_tail and current_page == 1):
        raise ValueError(f"Запрошена страница {page_number}, получена {pagination['current']}")
    # Фильтр обязательно сохраняем и проверяем на каждой следующей странице.
    requested_filters = parse_qs(urlsplit(page_url).query)
    if require_date_sort and data["search_parameters"].get("sort") != "cr_date-desc":
        raise ValueError("Auto.ru не подтвердил сортировку от новых объявлений к старым")
    requested_window = requested_filters.get("top_days", ["off"])[0]
    if str(data["search_parameters"].get("top_days", "off")) != requested_window:
        raise ValueError("Auto.ru не применил фильтр времени размещения")
    for bound in ("price_from", "price_to"):
        requested = requested_filters.get(bound)
        if requested and str(data["original_search_parameters"].get(bound)) != requested[0]:
            raise ValueError(f"Auto.ru не применил фильтр {bound}")

    # JSON также может содержать рекомендации. Берём только URL основной выдачи.
    urls = extract_listing_urls(html, metadata, page_url) if data["offers"] else []
    offers = {offer["url"]: offer for offer in data["offers"]}
    rows = [{
        "url": url,
        "offer_id": urlsplit(url).path.strip("/").split("/")[-1],
        "published_date": offer_publication_day(offers[url]),
    } for url in urls]

    # В JSON может быть общий счётчик больше доступной пагинации. Смотрим ссылки HTML.
    soup = BeautifulSoup(html, "lxml")
    pages = [int(parse_qs(urlsplit(link["href"]).query)["page"][0])
             for link in soup.select(".ListingPagination__page[href]")
             if "page" in parse_qs(urlsplit(link["href"]).query)]
    return rows, max(pages, default=1), pagination


def publication_period(dataset_df, make, today=None, last_completed_day=None, source=None,
                       initial_start_day=None):
    """Последняя известная дата этой марки включительно — вчера по Москве."""
    make_df = dataset_df.loc[dataset_df["make"] == make]
    if source is not None:
        # Для разных площадок ведём независимые периоды: свежая дата другой площадки
        # не должна перескочить через ещё не собранные дни Auto.ru.
        domains = make_df["url"].str.extract(r"^https?://(?:www\.)?([^/]+)", expand=False)
        make_df = make_df.loc[domains == source]
    # При неизвестном годе публикации используем дату парсинга только как границу сбора.
    # Само поле published_date остаётся пустым: observed_at не является датой публикации.
    dates = pd.to_datetime(make_df["published_date"])
    dates = dates.fillna(pd.to_datetime(make_df["observed_at"]))
    start = dates.max()
    # Явная граница применяется только по запросу вызывающего кода.
    # Обычный recent Auto.ru её не передаёт и берёт максимум дат CSV.
    if last_completed_day is not None:
        start = pd.Timestamp(last_completed_day)
    if pd.isna(start):
        if initial_start_day is None:
            raise ValueError(f"У {make} нет дат публикации или парсинга; задайте начало сбора явно")
        start = pd.Timestamp(initial_start_day)
    today = pd.Timestamp(today or datetime.now(MOSCOW).date()).normalize()
    return start.normalize(), today - pd.Timedelta(days=1)


def parse_dated_card(html, metadata, url, offer, published_date=None):
    """Разбирает карточку; published_date передаёт проверенную дату из выдачи."""
    check_response(metadata, url)
    soup = BeautifulSoup(html, "lxml")
    if soup.select_one('[data-testid="cardInfoSummary"]') is None:
        raise ValueError("Нет характеристик карточки")
    if offer["url"] != url or f"{offer['id']}-{offer['hash']}" != urlsplit(url).path.strip('/').split('/')[-1]:
        raise ValueError("JSON относится к другому объявлению")
    price = offer["price_info"]
    if price["currency"] not in {"RUB", "RUR"}:
        raise ValueError("Цена карточки указана не в рублях")
    # Публичная браузерная версия HTML не содержит Product JSON-LD.
    # Данные цены и года берём из её JSON, характеристики — из прежних HTML-строк.
    product = {
        "offers": {"price": price["price"], "priceCurrency": price["currency"],
                   # Auto.ru также обозначает «в пути» как InStock в своём JSON-LD.
                   "availability": {"IN_STOCK": "https://schema.org/InStock",
                                    "IN_TRANSIT": "https://schema.org/InStock",
                                    "ON_ORDER": "https://schema.org/PreOrder"}[offer["availability"]]},
        "productionDate": offer["documents"]["year"],
        "description": get_text(soup, ".CardDescription__text"),
    }
    properties = read_properties(soup)
    card = build_card(soup, product, properties, url, metadata["fetched_at"])
    card["photo_count"] = len(offer["state"]["image_urls"])
    card["photo_urls"] = urls_json(image_urls(offer["state"]["image_urls"]))
    check_card(card, soup, properties)
    card["published_date"] = offer_publication_day(offer) if published_date is None else published_date
    return card


@asynccontextmanager
async def page_loader(session_path, concurrent_requests, use_browser):
    """Один способ загрузки на попытку сбора. Оба возвращают исходный HTML и статус ответа."""
    if use_browser:
        async with chrome_page(session_path, headless=False) as page:
            async def fetch_in_chrome(url):
                response = await open_browser_url(page, url)
                return await response.text(), response.url, response.status

            yield fetch_in_chrome
        return

    headers, cookie_jar = load_browser_session(session_path)
    connector = aiohttp.TCPConnector(
        limit=concurrent_requests, ssl=ssl.create_default_context(cafile=certifi.where()),
    )
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=40),
        headers=headers, cookie_jar=cookie_jar,
    ) as session:
        async def fetch_http(url):
            try:
                async with session.get(url) as response:
                    check_access_limit(response.status)
                    return await response.text(encoding="utf-8"), str(response.url), response.status
            except aiohttp.TooManyRedirects as error:
                raise AutoRuAccessError("HTTP-парсер получил слишком много перенаправлений от Auto.ru.") from error

        yield fetch_http


async def fetch_batch(requests):
    """Дожидается текущей пачки. Запрет доступа имеет приоритет над капчей и ошибками разбора."""
    results = await asyncio.gather(*requests, return_exceptions=True)
    for error_type in (AutoRuBlockedError, AutoRuAccessError, asyncio.CancelledError):
        for result in results:
            if isinstance(result, error_type):
                raise result
    return results


async def _parse_cars_once(*, verified_pages, mode="recent", start_day=None, end_day=None, concurrent_requests=1,
                     raw_dir=STATE_ROOT / "data/raw/daily",
                     make="Mercedes-Benz", first_page=None, resume=False,
                     session_path=SESSION_PATH, use_browser=False, saved_df=None):
    """recent читает начало выдачи, history проверяет весь каталог за заданные даты.

    Без end_day собирается start_day. Режим all снимает ограничение по датам.
    Общий CSV эта функция не меняет. Разобранные сегодня карточки берём из дневного кеша.
    Обычное обновление получает свежую выдачу; на следующий день обновляет и карточки.
    resume=True продолжает прерванный исторический сбор по сохранённым HTML.
    """
    today = pd.Timestamp(datetime.now(MOSCOW).date())
    make_slug = MANUFACTURERS[make]
    listing_url = f"https://auto.ru/moskva/cars/{make_slug}/used/"
    if mode not in {"all", "recent", "history"}:
        raise ValueError("mode должен быть 'all', 'recent' или 'history'")
    start = end = None
    # Короткий top_days пропускал объявления с нужной датой размещения.
    window = "off"
    recent = mode == "recent"
    if mode != "all":
        if start_day is None:
            raise ValueError(f"Для {mode} задайте start_day, автоматические даты даёт publication_period")
        start = pd.Timestamp(start_day).normalize()
        end = pd.Timestamp(end_day if end_day is not None else start_day).normalize()
        if end > today:
            raise ValueError("Нельзя собирать объявления за будущий день")
        if start > end:
            raise ValueError("Начало периода позже его конца")
    if concurrent_requests < 1:
        raise ValueError("Число одновременных запросов должно быть положительным")

    run_label = f"{start.date()}_{end.date()}" if start is not None else f"all_{today.date()}"
    day_dir = Path(raw_dir) / make_slug / run_label
    cache_dir = prepare_card_cache(raw_dir, today.date())
    cached_cards = 0
    # В одной вкладке одновременно может идти только одна навигация.
    if use_browser:
        concurrent_requests = 1
    listing_rows = []
    errors = []
    pagination_issues = set()
    listing_count_differences = []
    pagination_structure_valid = True
    changed_day_cards = []
    later_day_cards = []
    unavailable_cards = []
    card_dates_from_listing = []
    pages_loaded = 0

    def page_url(base_url, page_number):
        # Ссылки пагинации сайта иногда теряют top_days; собираем query сами.
        parameters = {"sort": "cr_date-desc", "top_days": window}
        # page=1 сайт удаляет редиректом, поэтому для первой страницы его не передаём.
        if page_number != 1:
            parameters["page"] = page_number
        separator = "&" if "?" in base_url else "?"
        return base_url + separator + urlencode(parameters)

    async with page_loader(session_path, concurrent_requests, use_browser) as load_page:
        request_started = False

        async def fetch_html(url, snapshot_path):
            nonlocal request_started
            if (resume or snapshot_path in verified_pages) and snapshot_path.exists():
                html, metadata = read_snapshot(snapshot_path)
                try:
                    check_response(metadata, url)
                    if 'class="RIS"' not in html and "offer_is_banned=true" not in html:
                        raise ValueError("Нет JSON страницы")
                    return html, metadata
                except ValueError:
                    # Сайт иногда отвечает HTTP 200 с пустой страницей после ошибки SSR.
                    # Такой снимок запрашиваем заново, остальные не трогаем.
                    pass
            if request_started and concurrent_requests == 1 and REQUEST_PAUSE_SECONDS:
                await asyncio.sleep(REQUEST_PAUSE_SECONDS)
            request_started = True
            html, effective_url, status = await load_page(url)
            metadata = {
                "requested_url": url, "effective_url": effective_url,
                "http_status": status,
                "fetched_at": datetime.now(MOSCOW).isoformat(),
                "sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
            }
            check_response(metadata, url, html)
            if 'class="RIS"' not in html and "offer_is_banned=true" not in html:
                raise ValueError("Нет JSON страницы")
            save_snapshot(snapshot_path, html, metadata)
            return html, metadata

        async def fetch_listing(base_url, page_number, slug, allow_tail=False):
            url = page_url(base_url, page_number)
            path = day_dir / f"{slug}_page{page_number}.html"
            html, metadata = await fetch_html(url, path)
            listing = read_dated_listing(html, metadata, url, page_number, allow_tail, require_date_sort=recent)
            verified_pages.add(path)
            return listing

        async def fetch_listings(pages):
            results = []
            for batch in batched(pages, concurrent_requests):
                loaded = await fetch_batch(fetch_listing(*page) for page in batch)
                for result in loaded:
                    if isinstance(result, Exception):
                        raise result
                results.extend(loaded)
            return results

        first_url = page_url(listing_url, 1)
        first_path = day_dir / "all_page1.html"
        if first_page is None:
            first_html, first_meta = await fetch_html(first_url, first_path)
        else:
            first_html, first_meta = first_page
            check_response(first_meta, first_url)
            save_snapshot(first_path, first_html, first_meta)
        rows, last_page, pagination = read_dated_listing(first_html, first_meta, first_url, 1, require_date_sort=recent)
        verified_pages.add(first_path)
        listing_rows.extend(rows)
        sections = {"all": {"url": listing_url, "rows": rows.copy(), "last_rows": rows,
                            "last_page": last_page, "pagination": pagination}}
        pages_loaded += 1
        advertised_count = int(pagination["total_offers_count"])
        page_size = int(pagination["page_size"])
        if page_size < 1 and advertised_count:
            raise ValueError("Auto.ru вернул некорректный размер страницы")
        truncated = advertised_count > last_page * page_size
        stopped_at_start = False
        used_price_ranges = False

        # При обходе моделей сохраняем и общие страницы: на них встречаются
        # объявления, отсутствующие в модельных разделах.
        remaining_pages = [(listing_url, number, "all") for number in range(2, last_page + 1)]
        if truncated and not recent:
            # Если общее окно упёрлось в предел страниц, используем те же модельные разделы,
            # что и полный сбор. Общие страницы остаются в сборе.
            routes = extract_model_listing_routes(first_html, first_meta, first_url)
            print(f"{make}: общий счётчик {advertised_count}; модельных разделов {len(routes)}", flush=True)
            model_first_pages = await fetch_listings(
                (route["listing_url"], 1, route["model_slug"]) for route in routes
            )
            pages_loaded += len(model_first_pages)
            model_total = sum(int(result[2]["total_offers_count"]) for result in model_first_pages)
            if model_total >= advertised_count:
                for route, (rows, model_last, model_pagination) in zip(routes, model_first_pages):
                    listing_rows.extend(rows)
                    sections[route["model_slug"]] = {
                        "url": route["listing_url"], "rows": rows.copy(), "last_rows": rows,
                        "last_page": model_last, "pagination": model_pagination,
                    }
                    if int(model_pagination["total_offers_count"]) > model_last * int(model_pagination["page_size"]):
                        raise ValueError(f"Выдача модели {route['model_slug']} тоже ограничена страницами")
                    remaining_pages.extend((route["listing_url"], number, route["model_slug"])
                                           for number in range(2, model_last + 1))
            else:
                # Для некоторых марок HTML показывает только одну модель.
                # Делим всю выдачу по цене, пока каждая часть помещается в пагинацию.
                used_price_ranges = True
                print(f"{make}: модельные ссылки охватывают {model_total} из {advertised_count}; делим по цене", flush=True)
                remaining_pages = []

                async def add_price_range(lower, upper):
                    nonlocal pages_loaded
                    bounds = {}
                    if lower is not None:
                        bounds["price_from"] = lower
                    if upper is not None:
                        bounds["price_to"] = upper
                    base_url = listing_url + ("?" + urlencode(bounds) if bounds else "")
                    slug = f"price_{lower or 0}_{upper or 'max'}"
                    url = page_url(base_url, 1)
                    if bounds:
                        path = day_dir / f"{slug}_page1.html"
                        html, metadata = await fetch_html(url, path)
                        pages_loaded += 1
                    else:
                        path = first_path
                        html, metadata = first_html, first_meta
                    price_rows, price_last, price_pagination = read_dated_listing(html, metadata, url, 1)
                    verified_pages.add(path)
                    count = int(price_pagination["total_offers_count"])
                    capacity = price_last * int(price_pagination["page_size"])

                    if count > capacity:
                        price_range = read_page_state(html)["listing"]["data"]["price_range"]
                        minimum = max(lower or 0, int(price_range["min"]["price"]))
                        maximum = min(upper or int(price_range["max"]["price"]),
                                      int(price_range["max"]["price"]))
                        if minimum >= maximum:
                            raise ValueError(f"Диапазон цен {slug} всё ещё ограничен страницами")
                        middle = (minimum + maximum) // 2
                        await add_price_range(lower, middle)
                        await add_price_range(middle + 1, upper)
                        return

                    listing_rows.extend(price_rows)
                    sections[slug] = {
                        "url": base_url, "rows": price_rows.copy(), "last_rows": price_rows,
                        "last_page": price_last, "pagination": price_pagination,
                    }
                    remaining_pages.extend((base_url, number, slug)
                                           for number in range(2, price_last + 1))

                await add_price_range(None, None)

        if recent:
            # Старые объявления могут попадать в начало выдачи из-за продвижения.
            # Дожидаемся двух полных страниц подряд и не запрашиваем следующие заранее.
            def older_page(items):
                return 0 < len(items) == page_size and all(item["published_date"] < start for item in items)

            previous_old = older_page(rows)
            other_pages = []
            for base_url, number, slug in remaining_pages:
                result = await fetch_listing(base_url, number, slug)
                other_pages.append(result)
                current_old = older_page(result[0])
                if previous_old and current_old:
                    stopped_at_start = truncated or number < last_page
                    break
                previous_old = current_old
            if truncated and not stopped_at_start:
                raise ValueError("Достигнут лимит страниц Auto.ru до начала периода. Для догрузки используйте history.")
        else:
            other_pages = await fetch_listings(remaining_pages)
        for (_, number, slug), (rows, _, page_pagination) in zip(remaining_pages, other_pages):
            listing_rows.extend(rows)
            sections[slug]["rows"].extend(rows)
            expected = int(sections[slug]["pagination"]["total_offers_count"])
            observed = int(page_pagination["total_offers_count"])
            listing_count_differences.append(abs(observed - expected))
            if observed != expected:
                pagination_issues.add(f"{slug}: счётчик изменился с {expected} до {observed}")
            if number == sections[slug]["last_page"]:
                sections[slug]["last_rows"] = rows
            pages_loaded += 1

        # При ранней остановке старую часть каталога намеренно не запрашивали.
        # Проверяем число ID на прочитанных страницах и изменения счётчика сайта.
        expected_ids = pages_loaded * page_size if stopped_at_start else advertised_count
        complete_sections = () if stopped_at_start else sections.items()

        # Поднятые объявления повторяются и иногда вытесняют несколько машин
        # за последнюю ссылку пагинации. Это встретилось на Skoda Rapid:
        # 17 полных страниц и ещё 3 объявления на странице 18 без ссылки на неё.
        for slug, section in complete_sections:
            if truncated and slug == "all":
                continue
            expected = int(section["pagination"]["total_offers_count"])
            size = int(section["pagination"]["page_size"])
            known_ids = {row["offer_id"] for row in section["rows"]}
            missing = expected - len(known_ids)
            if not (0 < missing <= size and len(section["last_rows"]) == size):
                continue
            tail, _, tail_pagination = await fetch_listing(
                section["url"], section["last_page"] + 1, slug, allow_tail=True,
            )
            pages_loaded += 1
            tail_ids = {row["offer_id"] for row in tail}
            observed = int(tail_pagination["total_offers_count"])
            listing_count_differences.append(abs(observed - expected))
            if observed != expected:
                pagination_issues.add(f"{slug}: счётчик изменился с {expected} до {observed}")
            if (not tail_ids or len(tail_ids) != len(tail)
                    or len(tail) > missing or tail_ids & known_ids):
                pagination_issues.add(f"{slug}: дополнительная страница не подтверждает недостающие объявления")
                # Дополнительная страница может вернуть повторы или изменившуюся
                # выдачу. Это предупреждение о полноте, а не ошибка основных страниц.
                # Допуск к постингу ниже определяет итоговое расхождение счётчиков.

            # Выдача меняется во время обхода. Сохраняем новые ID даже при
            # расхождении счётчика; такой сбор не продвигает границу обновления.
            new_rows = [row for row in tail if row["offer_id"] not in known_ids]
            listing_rows.extend(new_rows)
            section["rows"].extend(new_rows)

        for slug, section in complete_sections:
            if truncated and slug == "all":
                continue
            expected = int(section["pagination"]["total_offers_count"])
            collected = len({row["offer_id"] for row in section["rows"]})
            listing_count_differences.append(abs(collected - expected))
            if collected != expected:
                pagination_issues.add(f"{slug}: найдено {collected} ID при начальном счётчике {expected}")

        listing_df = pd.DataFrame(listing_rows, columns=["url", "offer_id", "published_date"])
        # Сначала отбираем даты, потом убираем повторные появления объявлений.
        # Дата могла измениться между страницами; проверка самой карточки ниже обязательна.
        selected_df = listing_df
        if start is not None:
            selected_df = listing_df.loc[listing_df["published_date"].between(start, end)]
        selected_df = selected_df.drop_duplicates("offer_id", keep="last")
        listing_days = selected_df.set_index("url")["published_date"]
        unique_listing_ids = listing_df["offer_id"].nunique()
        if stopped_at_start and unique_listing_ids != expected_ids:
            pagination_issues.add(f"На {pages_loaded} страницах найдено {unique_listing_ids} ID из {expected_ids}")
        latest_listing_day = listing_df["published_date"].max()
        # Полный режим включает сегодня, но граница обновления закрывается до вчера.
        last_day_to_close = end if end is not None else today - pd.Timedelta(days=1)
        listing_reaches_end_day = pd.notna(latest_listing_day) and latest_listing_day >= last_day_to_close
        # Совпавший счётчик ещё не подтверждает актуальность периода.
        # Если последние объявления старше конца периода, повторим его позже.
        publication_counts = selected_df["published_date"].value_counts().sort_index()
        if start is not None:
            publication_counts = publication_counts.reindex(pd.date_range(start, end), fill_value=0)
        # Повторно проверяем первый день в выдаче. Карточка нужна только при новой
        # дате публикации или если объявление за этот день ещё не попало в CSV.
        to_fetch = selected_df
        if recent and saved_df is not None and not selected_df.empty:
            saved = saved_df.loc[(saved_df["make"] == make) & saved_df["published_date"].notna()]
            known_days = pd.Series(pd.to_datetime(saved["published_date"]).array, index=offer_keys(saved))
            known_days = known_days.loc[~known_days.index.duplicated(keep="last")]
            already_saved = offer_keys(selected_df).map(known_days) == selected_df["published_date"]
            to_fetch = selected_df.loc[~already_saved]
        selected_urls = to_fetch["url"].tolist()
        print(f"{make}: сбор {run_label}; страниц: {pages_loaded}; подходящих карточек: {len(selected_urls)}", flush=True)

        async def fetch_card(url):
            nonlocal cached_cards
            offer_id = urlsplit(url).path.strip("/").split("/")[-1]
            cache_path = cache_dir / f"{offer_id}.json"
            card = read_cached_card(cache_path, url)
            if card is not None:
                actual_day = pd.Timestamp(card["published_date"])
                cached_cards += 1
            else:
                html, metadata = await fetch_html(url, day_dir / "cards" / f"{offer_id}.html")
                if "offer_is_banned=true" in html:
                    unavailable_cards.append(url)
                    return None
                # Дата могла измениться между загрузкой выдачи и карточки. Сверяем её снова.
                offer = read_page_state(html)["card"]
                if offer["url"] != url:
                    raise ValueError("JSON даты относится к другому объявлению")
                if offer.get("status") != "ACTIVE":
                    unavailable_cards.append(url)
                    return None
                if "displayed_creation_date" in offer["additional_info"]:
                    actual_day = offer_publication_day(offer)
                else:
                    # Точный год уже известен из JSON выдачи по тому же URL и ID.
                    actual_day = listing_days[url]
                    card_dates_from_listing.append(url)
            if end is not None and actual_day > end:
                # Дата переместилась в следующий период: его цикл разберёт карточку.
                later_day_cards.append(url)
                return None
            if start is not None and actual_day < start:
                # Более ранний день мог остаться неполным; границу пока не двигаем.
                changed_day_cards.append(url)
                return None
            if card is None:
                card = parse_dated_card(html, metadata, url, offer, published_date=actual_day)
                if card["make"] != make:
                    raise ValueError(f"Ожидалась марка {make}, получена {card['make']}")
                save_cached_card(cache_path, card)
            return card

        # Ограничение соединений действует и для выдачи, и для карточек.
        records = []
        for first in range(0, len(selected_urls), concurrent_requests):
            batch = selected_urls[first:first + concurrent_requests]
            results = await fetch_batch(fetch_card(url) for url in batch)
            for url, result in zip(batch, results):
                if isinstance(result, Exception):
                    errors.append({"url": url, "error_type": type(result).__name__, "error": str(result)})
                elif result is not None:
                    records.append(result)
            if first % (concurrent_requests * 10) == 0:
                print(f"{make}: карточек {len(records)}/{len(selected_urls)}; ошибок {len(errors)}", flush=True)
            if errors:
                break

    daily_df = preprocess_cars_dataset(pd.DataFrame(records)) if records else pd.DataFrame()
    status = {
        "make": make, "make_slug": make_slug,
        "raw_dir": str(day_dir.resolve()),
        "mode": mode, "start_day": str(start.date()) if start is not None else None,
        "end_day": str(end.date()) if end is not None else str(today.date()), "top_days": str(window),
        "pages_loaded": pages_loaded, "advertised_window_count": advertised_count,
        "stopped_at_start": stopped_at_start, "expected_listing_ids": expected_ids,
        "unique_listing_ids": unique_listing_ids, "matching_period_ids": len(selected_df),
        "skipped_saved_cards": len(selected_df) - len(selected_urls),
        "parsed_cards": len(daily_df), "changed_day_cards": changed_day_cards,
        "cached_cards": cached_cards,
        "later_day_cards": later_day_cards,
        "unavailable_cards": unavailable_cards,
        "card_dates_from_listing": card_dates_from_listing,
        "errors": errors, "used_model_sections": truncated and not recent and not used_price_ranges,
        "used_price_ranges": used_price_ranges,
        "pagination_issues": sorted(pagination_issues),
        "pagination_structure_valid": pagination_structure_valid,
        "max_listing_count_difference": max(
            [abs(unique_listing_ids - expected_ids), *listing_count_differences]
        ),
        "listing_counts_match": not stopped_at_start and unique_listing_ids == advertised_count,
        "latest_listing_day": str(latest_listing_day.date()) if pd.notna(latest_listing_day) else None,
        "last_day_to_close": str(last_day_to_close.date()),
        "listing_reaches_end_day": bool(listing_reaches_end_day),
        "publication_counts": {str(day.date()): int(count) for day, count in publication_counts.items()},
    }
    return daily_df, status


async def parse_cars(mode="recent", start_day=None, end_day=None, concurrent_requests=1,
                     raw_dir=STATE_ROOT / "data/raw/daily",
                     make="Mercedes-Benz", first_page=None, resume=False,
                     session_path=SESSION_PATH, max_attempts=3, recover_session=False, interactive=False,
                     saved_df=None):
    """В recent пропускает карточки из saved_df с той же датой. Для полного обхода есть history и all."""
    if not 1 <= max_attempts <= 3:
        raise ValueError("Число попыток должно быть от 1 до 3")
    session_restored = False
    use_browser = False
    # Только для повторов внутри одного вызова. Следующий запуск заново проверит выдачу.
    verified_pages = set()
    for attempt in range(1, max_attempts + 1):
        try:
            frame, status = await _parse_cars_once(
                mode=mode, start_day=start_day, end_day=end_day, concurrent_requests=concurrent_requests,
                raw_dir=raw_dir, make=make, first_page=first_page, resume=resume, session_path=session_path,
                use_browser=use_browser, verified_pages=verified_pages, saved_df=saved_df,
            )
        except AutoRuBlockedError:
            raise
        except AutoRuAccessError as access_error:
            if session_restored:
                raise AutoRuAccessError(
                    f"Выдача открылась в Chrome, но доступ в HTTP-парсере не восстановился. {access_error}"
                ) from access_error
            if not recover_session or session_path is None or use_browser or attempt == max_attempts:
                raise
            if interactive:
                print(f"{make}: повторяем сбор через Chrome с профилем проекта.", flush=True)
                use_browser = True
            elif isinstance(access_error, CaptchaRequiredError):
                print(f"{make}: обновляем сессию через Chrome в фоне.", flush=True)
                try:
                    await restore_browser_session(session_path=session_path, headless=True, timeout=30)
                except AutoRuBlockedError:
                    raise
                except Exception as error:
                    reason = str(error).strip().partition("\n")[0] or type(error).__name__
                    raise CaptchaRequiredError(f"Не удалось восстановить сессию Auto.ru: {reason}") from error
                session_restored = True
            elif attempt == 1:
                print(f"{make}: {access_error} Повторим сбор после паузы.", flush=True)
            else:
                raise
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, OSError) as error:
            if attempt == max_attempts:
                raise
            print(f"{make}: попытка {attempt}/{max_attempts} завершилась ошибкой {error}", flush=True)
        else:
            status["attempts"] = attempt
            if not status["errors"] or attempt == max_attempts:
                return frame, status
            print(f"{make}: попытка {attempt}/{max_attempts}, ошибок сбора {len(status['errors'])}", flush=True)
        print(f"{make}: повторяем сбор, попытка {attempt + 1}/{max_attempts}.", flush=True)
        await asyncio.sleep(2)


def offer_keys(cars_df):
    """Площадка + ID: одинаковые номера на разных сайтах — разные объявления."""
    domains = cars_df["url"].str.extract(r"^https?://(?:www\.)?([^/]+)", expand=False)
    return domains + ":" + cars_df["offer_id"].astype("string")


def update_dataset(csv_path, daily_df, raw_dir=None):
    """Обновляет CSV по площадке и ID, затем очищает снимки переданного сбора."""
    result = {"added_rows": 0, "updated_rows": 0}
    if not daily_df.empty:
        csv_path = Path(csv_path)
        # Читаем текущий файл непосредственно перед записью: за время запросов он мог измениться.
        if csv_path.exists():
            existing_df = pd.read_csv(csv_path, dtype_backend="numpy_nullable", low_memory=False,
                                      parse_dates=["observed_at", "published_date"])
        else:
            existing_df = daily_df.iloc[:0]
        # Однократное расширение прежнего CSV: остальные колонки должны совпасть.
        if "photo_urls" not in existing_df.columns:
            existing_df["photo_urls"] = pd.NA
        if "photo_urls" not in daily_df.columns:
            daily_df = daily_df.assign(photo_urls=pd.NA)
        if set(existing_df.columns) != set(daily_df.columns):
            raise ValueError("Схема дневной таблицы отличается от общего CSV")
        daily_df = daily_df.loc[~offer_keys(daily_df).duplicated(keep="last")]
        # Старый DataFrame без ссылок не должен стереть уже заполненные фотографии.
        saved_photos = pd.Series(existing_df["photo_urls"].array, index=offer_keys(existing_df))
        saved_photos = saved_photos.loc[~saved_photos.index.duplicated(keep="last")]
        daily_df = daily_df.copy()
        daily_df["photo_urls"] = daily_df["photo_urls"].fillna(offer_keys(daily_df).map(saved_photos))
        updated_rows = int(offer_keys(daily_df).isin(offer_keys(existing_df)).sum())
        combined_df = pd.concat([existing_df, daily_df[existing_df.columns]], ignore_index=True)
        combined_df = combined_df.loc[~offer_keys(combined_df).duplicated(keep="last")]
        # Очистка начинается только после атомарной замены общего CSV.
        temporary_path = csv_path.with_suffix(".csv.tmp")
        combined_df.to_csv(temporary_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d", na_rep="")
        temporary_path.replace(csv_path)
        result = {"added_rows": len(daily_df) - updated_rows, "updated_rows": updated_rows}
    if raw_dir is not None:
        result.update(cleanup_snapshots(raw_dir))
        count = f"{result['raw_files_deleted']:,}".replace(",", " ")
        megabytes = f"{result['raw_bytes_deleted'] / 1024 ** 2:.1f}".replace(".", ",")
        print(f"Очищено HTML и метаданных {count} файлов, освобождено {megabytes} МиБ.", flush=True)
    return result
