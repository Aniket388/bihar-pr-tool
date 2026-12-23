import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urljoin, urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi

try:
    import yt_dlp
except Exception:
    yt_dlp = None

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

st.set_page_config(page_title="Bihar PR & Video Visual Studio", layout="wide")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"
}
WIKI_HEADERS = {
    "User-Agent": "BiharPRVisualStudio/2.1 (https://streamlit.app; contact@biharpr.local)"
}

# Verified fallback chain if one Gemini model hits 503 High Demand or 429 Rate Limit
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-helium",
    "gemini-4-hydrogen",
]

BAD_IMAGE_WORDS = (
    "logo", "icon", "avatar", "sprite", "badge", "pixel", "blank", "spacer",
    "poster", "infographic", "chart", "diagram", "newspaper", "banner", "ad-",
    "ads/", "watermark", "thumbnail-text", "subscribe", "button", "favicon",
    "coat_of_arms", "flag_of", ".svg", "doubleclick", "gravatar",
)


def looks_like_clean_photo_url(url: str, title: str = "") -> bool:
    if not url or not url.startswith("http"):
        return False
    check = f"{url} {title}".lower()
    return not any(bad in check for bad in BAD_IMAGE_WORDS)


def generate_with_fallback(client: genai.Client, preferred_model: str, contents, config: types.GenerateContentConfig):
    """Automatically retries and switches to backup Gemini models on 503/429 spikes."""
    ordered_models = [preferred_model] + [m for m in FALLBACK_MODELS if m != preferred_model]
    last_error = None

    for model_name in ordered_models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return resp, model_name
            except Exception as e:
                last_error = e
                err_str = str(e).upper()
                transient = any(
                    code in err_str
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "HIGH DEMAND", "OVERLOADED", "500", "504", "404", "NOT_FOUND")
                )
                if not transient:
                    # Permanent error like invalid API key (400/403) — stop immediately
                    raise e
                if attempt == 0 and ("503" in err_str or "UNAVAILABLE" in err_str):
                    time.sleep(1.5)
                    continue
                # Move directly to the next healthy fallback model
                break

    raise RuntimeError(
        f"All Gemini backup models are currently busy. Wait 30 seconds and try again. Last error: {last_error}"
    )


# ---------- 1. CLEAN MEDIA & LINK EXTRACTORS ----------

def detect_platform(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if any(d in host for d in ("x.com", "twitter.com", "fxtwitter.com", "vxtwitter.com")):
        return "x"
    if "threads.net" in host or "threads.com" in host:
        return "threads"
    if any(d in host for d in ("youtube.com", "youtu.be")):
        return "youtube"
    return "web"


def extract_ytdlp_media(url: str) -> tuple[list[dict], list[str], dict]:
    video_links, image_urls, meta = [], [], {}
    if not yt_dlp:
        return video_links, image_urls, meta
    try:
        opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                return video_links, image_urls, meta

            meta = {
                "title": info.get("title", ""),
                "uploader": info.get("uploader", ""),
                "description": (info.get("description") or "")[:3000],
                "duration": info.get("duration", ""),
                "view_count": info.get("view_count", "N/A"),
            }

            formats = info.get("formats") or []
            ranked = []
            for f in formats:
                f_url = f.get("url")
                vcodec = f.get("vcodec") or "none"
                height = f.get("height") or 0
                ext = f.get("ext") or ""
                if f_url and vcodec != "none" and height >= 480 and ext in ("mp4", "webm"):
                    has_audio = (f.get("acodec") or "none") != "none"
                    ranked.append({
                        "quality": f"{height}p {ext.upper()} ({'Video+Audio' if has_audio else 'Video Only'})",
                        "height": height,
                        "has_audio": has_audio,
                        "url": f_url,
                    })
            ranked.sort(key=lambda x: (x["has_audio"], x["height"]), reverse=True)
            seen_q = set()
            for item in ranked:
                if item["quality"] not in seen_q:
                    seen_q.add(item["quality"])
                    video_links.append(item)
                if len(video_links) >= 4:
                    break

            thumbs = info.get("thumbnails") or []
            thumbs_sorted = sorted(thumbs, key=lambda t: (t.get("width") or 0), reverse=True)
            for t in thumbs_sorted[:3]:
                if t.get("url"):
                    image_urls.append(t["url"])
            if info.get("thumbnail"):
                image_urls.append(info["thumbnail"])
    except Exception:
        pass
    return video_links, list(dict.fromkeys(image_urls)), meta


def extract_x_post(url: str) -> dict:
    match = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", url)
    status_match = re.search(r"status/(\d+)", url)
    if not status_match:
        raise ValueError("Could not find a valid X/Twitter post ID in that link.")
    tweet_id = match.group(2) if match else status_match.group(1)
    user = match.group(1) if match else "i"

    video_links, images, page_links = [], [], []
    resp = requests.get(f"https://api.fxtwitter.com/{user}/status/{tweet_id}", headers=WIKI_HEADERS, timeout=12)
    if resp.ok:
        payload = resp.json()
        tweet = payload.get("tweet") or payload.get("status") or {}
        if tweet:
            media = tweet.get("media") or {}
            for p in media.get("photos") or []:
                if p.get("url"):
                    images.append(p["url"])
            for v in media.get("videos") or []:
                if v.get("url"):
                    w, h = v.get("width", ""), v.get("height", "")
                    video_links.append({"quality": f"X HD Video ({w}x{h})", "url": v["url"]})
                if v.get("thumbnail_url"):
                    images.append(v["thumbnail_url"])

            quote_text = ""
            if tweet.get("quote"):
                q = tweet["quote"]
                quote_text = f"\n\n[Quoted Post by @{q.get('author', {}).get('screen_name', '')}]: {q.get('text', '')}"
                for p in (q.get("media") or {}).get("photos") or []:
                    if p.get("url"):
                        images.append(p["url"])
                for v in (q.get("media") or {}).get("videos") or []:
                    if v.get("url"):
                        video_links.append({"quality": "Quoted X Video", "url": v["url"]})

            full_text = (tweet.get("text") or "") + quote_text
            page_links = re.findall(r"https?://[^\s<>\"']+", full_text)

            return {
                "platform": "X (Twitter)",
                "author": f"{tweet.get('author', {}).get('name', '')} (@{tweet.get('author', {}).get('screen_name', '')})",
                "created_at": tweet.get("created_at", ""),
                "text": full_text,
                "metrics": {
                    "likes": tweet.get("likes", 0),
                    "reposts": tweet.get("retweets", tweet.get("reposts", 0)),
                    "replies": tweet.get("replies", 0),
                    "views": tweet.get("views", "N/A"),
                },
                "image_urls": list(dict.fromkeys(images))[:8],
                "video_links": video_links,
                "extracted_links": list(dict.fromkeys(page_links))[:15],
            }

    vx = requests.get(f"https://api.vxtwitter.com/{user}/status/{tweet_id}", headers=WIKI_HEADERS, timeout=12)
    vx.raise_for_status()
    data = vx.json()
    for m in data.get("media_extended", []):
        if m.get("type") == "video" and m.get("url"):
            video_links.append({"quality": "X Video", "url": m["url"]})
            if m.get("thumbnail_url"):
                images.append(m["thumbnail_url"])
        elif m.get("url"):
            images.append(m["url"])
    full_text = data.get("text", "")
    return {
        "platform": "X (Twitter)",
        "author": f"{data.get('user_name', '')} (@{data.get('user_screen_name', '')})",
        "created_at": data.get("date", ""),
        "text": full_text,
        "metrics": {"likes": data.get("likes", 0), "reposts": data.get("retweets", 0), "replies": data.get("replies", 0)},
        "image_urls": list(dict.fromkeys(images))[:8],
        "video_links": video_links,
        "extracted_links": list(dict.fromkeys(re.findall(r"https?://[^\s<>\"']+", full_text)))[:15],
    }


def extract_youtube(url: str) -> dict:
    parsed = urlparse(url)
    if "youtu.be" in parsed.netloc:
        video_id = parsed.path.lstrip("/").split("/")[0]
    elif "/shorts/" in parsed.path:
        video_id = parsed.path.split("/shorts/")[1].split("/")[0]
    else:
        video_id = parse_qs(parsed.query).get("v", [""])[0]

    if not video_id:
        raise ValueError("Could not find YouTube video ID in URL.")

    oembed = {}
    try:
        oembed = requests.get(
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
            headers=HEADERS,
            timeout=10,
        ).json()
    except Exception:
        pass

    video_links, yt_thumbs, yt_meta = extract_ytdlp_media(url)

    transcript_text = ""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=["hi", "en", "en-IN"])
        transcript_text = " ".join(
            getattr(item, "text", item["text"] if isinstance(item, dict) else "")
            for item in fetched
        )
    except Exception:
        transcript_text = "[Auto-captions unavailable on this IP — using title, description, and thumbnail.]"

    thumb_candidates = [
        f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/sddefault.jpg",
        *yt_thumbs,
        oembed.get("thumbnail_url", ""),
    ]
    valid_thumbs = []
    for t in dict.fromkeys([x for x in thumb_candidates if x]):
        try:
            if requests.head(t, timeout=4).status_code == 200:
                valid_thumbs.append(t)
        except Exception:
            pass
    if not valid_thumbs:
        valid_thumbs = [f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"]

    desc = yt_meta.get("description", "")
    links_in_desc = re.findall(r"https?://[^\s<>\"']+", desc)

    return {
        "platform": "YouTube",
        "author": yt_meta.get("uploader") or oembed.get("author_name", "Unknown Channel"),
        "created_at": "",
        "text": (
            f"Video Title: {yt_meta.get('title') or oembed.get('title', '')}\n"
            f"Description:\n{desc}\n\n"
            f"Transcript:\n{transcript_text[:18000]}"
        ),
        "metrics": {"video_id": video_id, "views": yt_meta.get("view_count", "N/A")},
        "image_urls": valid_thumbs[:4],
        "video_links": video_links,
        "extracted_links": list(dict.fromkeys([url, *links_in_desc]))[:15],
    }


def extract_webpage_media(url: str, platform_label: str = "Web Link") -> dict:
    video_links, yt_thumbs, yt_meta = extract_ytdlp_media(url)
    images = list(yt_thumbs)
    links = []
    title, desc, body_text = yt_meta.get("title", ""), yt_meta.get("description", ""), ""

    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        def meta(prop):
            tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
            return tag.get("content", "").strip() if tag else ""

        title = title or meta("og:title") or (soup.title.string.strip() if soup.title and soup.title.string else "")
        desc = desc or meta("og:description") or meta("description")

        for prop in ("og:video", "og:video:secure_url", "twitter:player:stream"):
            v = meta(prop)
            if v and v.startswith("http"):
                video_links.append({"quality": "Page Video Stream", "url": v})

        for vtag in soup.find_all(["video", "source"]):
            src = vtag.get("src")
            if src and any(ext in src.lower() for ext in (".mp4", ".webm", ".m3u8")):
                video_links.append({"quality": "Direct HTML5 Video", "url": urljoin(url, src)})

        for prop in ("og:image", "og:image:secure_url", "twitter:image"):
            img = meta(prop)
            if img:
                full = urljoin(url, img)
                if looks_like_clean_photo_url(full):
                    images.append(full)

        for img_tag in soup.find_all("img"):
            src = img_tag.get("data-src") or img_tag.get("src") or ""
            if not src:
                continue
            full = urljoin(url, src)
            w = int(re.sub(r"\D", "", str(img_tag.get("width") or "0")) or 0)
            if (w == 0 or w >= 400) and looks_like_clean_photo_url(full, img_tag.get("alt", "")):
                images.append(full)

        for a in soup.find_all("a", href=True):
            href = urljoin(url, a["href"])
            if href.startswith("http") and not any(x in href.lower() for x in ("javascript:", "mailto:", "#", "login", "signup", "privacy", "terms")):
                links.append(href)

        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 40]
        body_text = "\n".join(paragraphs[:20])[:6000]
    except Exception:
        pass

    return {
        "platform": platform_label,
        "author": title or urlparse(url).netloc,
        "created_at": "",
        "text": f"{title}\n\n{desc}\n\n{body_text}".strip(),
        "metrics": {},
        "image_urls": list(dict.fromkeys(images))[:10],
        "video_links": video_links[:6],
        "extracted_links": list(dict.fromkeys(links))[:20],
    }


def download_image(url: str):
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.ok and r.headers.get("content-type", "").startswith("image/") and len(r.content) > 8000:
            mime = r.headers["content-type"].split(";")[0]
            return r.content, mime, url
    except Exception:
        pass
    return None


# ---------- 2. MULTI-SOURCE HIGH-RES IMAGE & B-ROLL ENGINES ($0) ----------

def fetch_wikipedia_and_wikimedia_photos(queries: list[str], limit_per_query: int = 3) -> list[dict]:
    results, seen = [], set()

    def search_wiki_lead(q: str):
        found = []
        try:
            params = {
                "action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": 3,
                "prop": "pageimages|info", "inprop": "url", "pithumbsize": 1400, "format": "json",
            }
            r = requests.get("https://en.wikipedia.org/w/api.php", params=params, headers=WIKI_HEADERS, timeout=8)
            if r.ok:
                for page in ((r.json().get("query") or {}).get("pages") or {}).values():
                    thumb = page.get("thumbnail") or {}
                    src = thumb.get("source", "")
                    if src and (thumb.get("width") or 0) >= 600 and looks_like_clean_photo_url(src, page.get("title", "")):
                        found.append({
                            "title": page.get("title", q),
                            "thumb_url": src,
                            "full_url": src,
                            "source": "Wikipedia",
                            "source_page": page.get("fullurl", ""),
                            "width": thumb.get("width", 0),
                            "height": thumb.get("height", 0),
                            "query": q,
                        })
        except Exception:
            pass
        return found

    def search_commons(q: str):
        found = []
        try:
            params = {
                "action": "query", "generator": "search", "gsrnamespace": 6,
                "gsrsearch": f"{q} filetype:bitmap", "gsrlimit": limit_per_query,
                "prop": "imageinfo", "iiprop": "url|size|mime", "iiurlwidth": 1200, "format": "json",
            }
            r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=WIKI_HEADERS, timeout=8)
            if r.ok:
                for page in ((r.json().get("query") or {}).get("pages") or {}).values():
                    info = (page.get("imageinfo") or [{}])[0]
                    title = page.get("title", "").replace("File:", "")
                    full = info.get("url", "")
                    if (
                        info.get("mime") in ("image/jpeg", "image/png", "image/webp")
                        and (info.get("width") or 0) >= 700
                        and looks_like_clean_photo_url(full, title)
                    ):
                        found.append({
                            "title": title,
                            "thumb_url": info.get("thumburl") or full,
                            "full_url": full,
                            "source": "Wikimedia Commons",
                            "source_page": f"https://commons.wikimedia.org/wiki/File:{title.replace(' ', '_')}",
                            "width": info.get("width", 0),
                            "height": info.get("height", 0),
                            "query": q,
                        })
        except Exception:
            pass
        return found

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = []
        for q in queries[:4]:
            futs.append(pool.submit(search_wiki_lead, q))
            futs.append(pool.submit(search_commons, q))
        for fut in futs:
            for item in fut.result():
                if item["full_url"] not in seen:
                    seen.add(item["full_url"])
                    results.append(item)
    return results


def fetch_openverse_photos(queries: list[str], limit_per_query: int = 3) -> list[dict]:
    results, seen = [], set()

    def search_one(q: str):
        found = []
        try:
            r = requests.get(
                "https://api.openverse.org/v1/images/",
                params={"q": q, "category": "photograph", "page_size": limit_per_query},
                headers=WIKI_HEADERS,
                timeout=8,
            )
            if r.ok:
                for item in r.json().get("results") or []:
                    full = item.get("url", "")
                    thumb = item.get("thumbnail") or full
                    title = item.get("title") or q
                    w = item.get("width") or 0
                    if full and (w == 0 or w >= 700) and looks_like_clean_photo_url(full, title):
                        found.append({
                            "title": title[:70],
                            "thumb_url": thumb,
                            "full_url": full,
                            "source": f"Openverse ({item.get('license', 'CC').upper()})",
                            "source_page": item.get("foreign_landing_url", full),
                            "width": w,
                            "height": item.get("height") or 0,
                            "query": q,
                        })
        except Exception:
            pass
        return found

    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(search_one, queries[:4]):
            for item in batch:
                if item["full_url"] not in seen:
                    seen.add(item["full_url"])
                    results.append(item)
    return results


def fetch_related_websites_and_images(queries: list[str]) -> tuple[list[dict], list[dict]]:
    related_sites, related_images = [], []
    seen_sites, seen_imgs = set(), set()
    if not DDGS:
        return related_sites, related_images

    for q in queries[:3]:
        try:
            hits = DDGS().text(q, max_results=3) or []
            for h in hits:
                href = h.get("href", "")
                if href and href not in seen_sites and not any(x in href for x in ("youtube.com", "x.com", "twitter.com", "facebook.com")):
                    seen_sites.add(href)
                    related_sites.append({"title": h.get("title", ""), "url": href, "snippet": h.get("body", ""), "query": q})
        except Exception:
            pass

    def scrape_site_images(site: dict):
        found = []
        try:
            r = requests.get(site["url"], headers=HEADERS, timeout=7)
            if not r.ok:
                return []
            soup = BeautifulSoup(r.text, "html.parser")
            candidates = []
            for prop in ("og:image", "twitter:image"):
                tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
                if tag and tag.get("content"):
                    candidates.append(urljoin(site["url"], tag["content"].strip()))
            for img in soup.find_all("img")[:12]:
                src = img.get("data-src") or img.get("src") or ""
                if src:
                    full = urljoin(site["url"], src)
                    w = int(re.sub(r"\D", "", str(img.get("width") or "0")) or 0)
                    if (w == 0 or w >= 600) and looks_like_clean_photo_url(full, img.get("alt", "")):
                        candidates.append(full)
            for c in dict.fromkeys(candidates):
                if looks_like_clean_photo_url(c, site["title"]):
                    found.append({
                        "title": site["title"][:70],
                        "thumb_url": c,
                        "full_url": c,
                        "source": urlparse(site["url"]).netloc.replace("www.", ""),
                        "source_page": site["url"],
                        "width": 0,
                        "height": 0,
                        "query": site["query"],
                    })
                    if len(found) >= 2:
                        break
        except Exception:
            pass
        return found

    with ThreadPoolExecutor(max_workers=5) as pool:
        for batch in pool.map(scrape_site_images, related_sites[:6]):
            for item in batch:
                if item["full_url"] not in seen_imgs:
                    seen_imgs.add(item["full_url"])
                    related_images.append(item)

    for q in queries[:3]:
        try:
            imgs = DDGS().images(q, type_image="photo", size="Large", max_results=4) or []
            for im in imgs:
                full = im.get("image", "")
                if full and full not in seen_imgs and looks_like_clean_photo_url(full, im.get("title", "")):
                    seen_imgs.add(full)
                    related_images.append({
                        "title": (im.get("title") or q)[:70],
                        "thumb_url": im.get("thumbnail") or full,
                        "full_url": full,
                        "source": f"Web ({im.get('source', 'Photo')})",
                        "source_page": im.get("url", full),
                        "width": im.get("width", 0),
                        "height": im.get("height", 0),
                        "query": q,
                    })
        except Exception:
            pass

    return related_sites[:8], related_images[:18]


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_broll_videos(queries: list[str], pixabay_key: str) -> list[dict]:
    clips, seen = [], set()

    if pixabay_key:
        for q in queries[:4]:
            try:
                r = requests.get(
                    "https://pixabay.com/api/videos/",
                    params={"key": pixabay_key, "q": q, "per_page": 3, "safesearch": "true"},
                    timeout=8,
                )
                if r.ok:
                    for hit in r.json().get("hits") or []:
                        vids = hit.get("videos") or {}
                        best = vids.get("large") or vids.get("medium") or vids.get("small") or {}
                        v_url = best.get("url")
                        if v_url and v_url not in seen:
                            seen.add(v_url)
                            clips.append({
                                "title": f"Pixabay B-Roll: {hit.get('tags', q)}",
                                "video_url": v_url,
                                "page_url": hit.get("pageURL", v_url),
                                "duration": f"{hit.get('duration', '?')}s",
                                "resolution": f"{best.get('width', '')}x{best.get('height', '')}",
                                "source": "Pixabay (Royalty-Free)",
                                "playable": True,
                            })
            except Exception:
                pass

    for q in queries[:3]:
        try:
            params = {
                "action": "query", "generator": "search", "gsrnamespace": 6,
                "gsrsearch": f"{q} filetype:video", "gsrlimit": 2,
                "prop": "imageinfo", "iiprop": "url|size|mime", "format": "json",
            }
            r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=WIKI_HEADERS, timeout=8)
            if r.ok:
                for page in ((r.json().get("query") or {}).get("pages") or {}).values():
                    info = (page.get("imageinfo") or [{}])[0]
                    v_url = info.get("url", "")
                    if v_url and v_url not in seen and any(v_url.lower().endswith(ext) for ext in (".webm", ".mp4", ".ogv")):
                        seen.add(v_url)
                        clips.append({
                            "title": page.get("title", "").replace("File:", ""),
                            "video_url": v_url,
                            "page_url": v_url,
                            "duration": "Wikimedia Clip",
                            "resolution": f"{info.get('width', '')}x{info.get('height', '')}",
                            "source": "Wikimedia Commons",
                            "playable": True,
                        })
        except Exception:
            pass

    if DDGS and len(clips) < 4:
        for q in queries[:2]:
            try:
                vids = DDGS().videos(f"{q} footage b-roll no copyright", max_results=3) or []
                for v in vids:
                    link = v.get("content", "")
                    if link and link not in seen:
                        seen.add(link)
                        clips.append({
                            "title": v.get("title", q),
                            "video_url": link,
                            "page_url": link,
                            "duration": v.get("duration", ""),
                            "resolution": v.get("publisher", "Web Video"),
                            "source": "Web B-Roll Reference",
                            "playable": False,
                        })
            except Exception:
                pass

    return clips[:12]


# ---------- 3. SINGLE-CALL AI NO-TEXT IMAGE FILTER (FAIL-SAFE) ----------

def filter_images_no_text_combined(api_key: str, preferred_model: str, wiki_images: list[dict], related_images: list[dict]):
    """Checks both Wikipedia and Web images in ONE single Gemini Vision call (with auto-fallback)."""
    wiki_sub = wiki_images[:6]
    rel_sub = related_images[:8]
    combined = [("wiki", img) for img in wiki_sub] + [("rel", img) for img in rel_sub]
    if not combined:
        return wiki_images, related_images

    downloaded = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [(idx, pool.submit(download_image, item[1]["thumb_url"])) for idx, item in enumerate(combined)]
        for idx, fut in futs:
            blob = fut.result()
            if blob:
                downloaded.append((idx, blob[0], blob[1]))

    if not downloaded:
        return wiki_images, related_images

    try:
        client = genai.Client(api_key=api_key)
        parts = [
            "You are a strict video-editor asset filter. Inspect each numbered image below.\n"
            "Return ONLY JSON: {\"clean_indices\": [list of integer indices]}.\n"
            "KEEP an image ONLY if it is a clean photograph/visual with ZERO prominent overlaid text, ZERO YouTube thumbnail titles, "
            "ZERO news tickers/lower-thirds, ZERO posters/infographics/screenshots, and ZERO giant stock watermarks.\n"
            "Small natural street signs in a real photo are okay; overlaid graphics or readable banners are NOT okay."
        ]
        for idx, img_bytes, mime in downloaded:
            parts.append(f"Image Index {idx}:")
            parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))

        resp, _ = generate_with_fallback(
            client,
            preferred_model,
            parts,
            types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        raw = re.sub(r"^```json\s*|\s*```$", "", resp.text.strip())
        keep = set(json.loads(raw).get("clean_indices", []))

        clean_wiki = [item[1] for idx, item in enumerate(combined) if item[0] == "wiki" and idx in keep]
        clean_rel = [item[1] for idx, item in enumerate(combined) if item[0] == "rel" and idx in keep]
        return (clean_wiki or wiki_sub[:3]), (clean_rel or rel_sub[:4])
    except Exception:
        # Never crash the app just because image filtering hit a server spike
        return wiki_images, related_images


# ---------- 4. GEMINI MULTIMODAL ANALYSIS (LINK MODE + SCRIPT MODE) ----------

def analyze_with_gemini(
    api_key: str,
    model_id: str,
    mode: str,
    post: dict,
    image_blobs: list,
    script_or_notes: str,
    language: str,
) -> tuple[dict, str]:
    client = genai.Client(api_key=api_key)

    viral_schema_block = """
  "viral_no_text_image_ideas": [
    {
      "style_type": "e.g. Pattern-Interrupt Close-Up / Editorial Documentary / Scale Contrast / Symbolic Visual Metaphor / Cinematic Aerial / Emotional Human Moment",
      "scene_or_usage": "Where in the video/reel to use this visual",
      "why_it_goes_viral": "Why this visual hooks Bihar/Indian viewers immediately",
      "clean_search_query": "3-5 English words to search for a real text-free photograph or B-roll",
      "ai_image_prompt_no_text": "Detailed photo-realistic or editorial prompt to generate this image — MUST end with: 'strictly zero text, no words, no letters, no numbers, no logos, no news banners, no watermarks, pure clean visual storytelling'"
    }
  ],
  "wikipedia_image_queries": ["3 to 4 clean English Wikipedia/Wikimedia search terms for exact people, places, landmarks, or institutions"],
  "related_web_search_queries": ["3 to 4 specific search terms to find OTHER websites/news articles covering the same topic, place, or incident to pull editing visuals"],
  "broll_video_queries": ["3 to 4 broad visual English phrases for stock B-roll footage, e.g. 'indian highway construction', 'rural agriculture india', 'government building exterior', 'crowd cheering'"]
"""

    if mode == "script":
        system_prompt = f"""
You are a Senior Political Video Producer & Bihar PR Strategist (specializing in Bihar Government, CM Samrat Choudhary, and viral Hindi/Hinglish documentary reels).
Analyze the user's VIDEO SCRIPT completely. Extract every important fact, entity, location, incident, and emotional beat, and design a complete clean visual & B-roll plan.

CRITICAL RULE: Every suggested viral image concept and search query must target CLEAN VISUALS WITH ZERO TEXT on the image.
Output language preference (for summaries/PR strategy; keep search queries & AI prompts in English): {language}

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Sharp 1-line title for this video project",
  "core_context_summary": "Complete breakdown of what this script is about, the underlying incident/issue, and why it matters to a Bihar audience",
  "important_entities_and_facts": {{
    "people": ["Key leaders/officials/groups mentioned"],
    "places": ["Exact Bihar districts, cities, monuments, or institutions"],
    "incidents_and_schemes": ["Schemes, events, claims, or numbers mentioned"],
    "bihar_pr_and_public_impact": "How this narrative impacts the Bihar Government and the people of Bihar"
  }},
  "scene_by_scene_visuals": [
    {{
      "scene_number": 1,
      "script_segment": "Short quote or beat from the script",
      "key_context": "What the viewer must feel or understand here",
      "visual_direction_no_text": "Exact clean shot/image to place on screen (NO text overlays inside the image)",
      "broll_or_photo_query": "Short English search term to source this exact visual"
    }}
  ],
{viral_schema_block}
}}
"""
        user_payload = f"VIDEO SCRIPT TO ANALYZE:\n\n{script_or_notes}"
    else:
        system_prompt = f"""
You are a Senior Political & Governance PR Strategist and Video Editor based in Patna, Bihar, specializing in Bihar Government communications and CM Samrat Choudhary.
Analyze the provided post/video link, its engagement metrics, and EVERY attached image (perform complete Hindi/Devanagari and English OCR on any infographics, banners, circulars, or thumbnails).

CRITICAL RULE: Every viral visual suggestion and image sourcing query must target CLEAN, HIGH-RESOLUTION VISUALS WITH ZERO TEXT on the image.
Output language preference (for analysis/PR kit; keep search queries & AI prompts in English): {language}

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Sharp 1-line PR headline",
  "ocr_and_visual_findings": ["Exact Hindi/English text read from source images + visual cues"],
  "raw_data": {{
    "what_happened": "Factual breakdown with exact dates, numbers, departments, and announcements",
    "key_entities": ["Leaders, departments, districts, places, scheme names"],
    "activity_and_sentiment": "Analysis of traction, framing, and public reaction"
  }},
  "why_it_happened": "Political, administrative, or economic trigger",
  "the_need": "Specific gap or problem in Bihar addressed here",
  "benefits_bihar_govt": ["Concrete benefits for CM Samrat Choudhary and the Bihar Government"],
  "benefits_people_of_bihar": ["Concrete district-level, demographic, or welfare benefits for Bihar citizens"],
  "pr_war_room_kit": {{
    "core_narrative_angle": "Winning message positioning for Bihar audiences",
    "press_release_hooks_hindi": ["2 punchy Hindi headlines/leads"],
    "press_release_hooks_english": ["2 punchy English headlines/leads"],
    "social_media_posts": ["3 ready-to-post X/Threads drafts in Hinglish/Hindi"],
    "anticipated_critiques_and_counters": [
      {{"critique": "Likely critique", "counter": "Fact-based PR counter"}}
    ],
    "target_media_and_districts": ["Priority Bihar districts and media beats"]
  }},
{viral_schema_block}
}}
Never invent budget numbers not in the source; mark unverified specifics as "Needs official IPRD verification".
"""
        user_payload = (
            f"Platform: {post['platform']}\nAuthor: {post['author']}\nTimestamp: {post['created_at']}\n"
            f"Engagement Metrics: {json.dumps(post['metrics'])}\n\n"
            f"Extracted Content / Transcript:\n{post['text']}\n\n"
            f"Extra Notes:\n{script_or_notes or 'None'}"
        )

    contents = [user_payload]
    for img_bytes, mime_type, _ in image_blobs:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    response, used_model = generate_with_fallback(
        client,
        model_id,
        contents,
        types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    raw_text = re.sub(r"^```json\s*|\s*```$", "", response.text.strip())
    return json.loads(raw_text), used_model


@st.cache_data(ttl=3600, show_spinner=False)
def run_pipeline(
    mode: str,
    url: str,
    script_or_notes: str,
    uploaded_tuple: tuple,
    model_id: str,
    language: str,
    strict_no_text: bool,
    api_key: str,
    pixabay_key: str,
):
    post = {
        "platform": "Video Script", "author": "Script Desk", "created_at": "",
        "text": script_or_notes, "metrics": {}, "image_urls": [], "video_links": [], "extracted_links": [],
    }
    if mode == "link" and url:
        platform = detect_platform(url)
        if platform == "x":
            post = extract_x_post(url)
        elif platform == "youtube":
            post = extract_youtube(url)
        elif platform == "threads":
            post = extract_webpage_media(url, "Meta Threads")
        else:
            post = extract_webpage_media(url, "Web / Video Link")

    image_blobs = []
    if mode == "link" and post["image_urls"]:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for blob in pool.map(download_image, post["image_urls"][:5]):
                if blob:
                    image_blobs.append(blob)
    for file_bytes, mime_type, name in uploaded_tuple:
        image_blobs.append((file_bytes, mime_type, name))

    analysis, used_model = analyze_with_gemini(api_key, model_id, mode, post, image_blobs, script_or_notes, language)

    wiki_queries = analysis.get("wikipedia_image_queries") or ["Samrat Choudhary", "Patna Bihar"]
    related_queries = analysis.get("related_web_search_queries") or wiki_queries
    broll_queries = analysis.get("broll_video_queries") or ["India infrastructure", "Patna city"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_wiki = pool.submit(fetch_wikipedia_and_wikimedia_photos, wiki_queries)
        f_open = pool.submit(fetch_openverse_photos, broll_queries + wiki_queries[:2])
        f_rel = pool.submit(fetch_related_websites_and_images, related_queries)
        f_broll = pool.submit(fetch_broll_videos, broll_queries, pixabay_key)

        wiki_images = f_wiki.result()
        openverse_images = f_open.result()
        related_sites, related_images = f_rel.result()
        broll_clips = f_broll.result()

    if strict_no_text:
        wiki_images, related_images = filter_images_no_text_combined(api_key, used_model, wiki_images, related_images)

    return post, analysis, used_model, wiki_images, openverse_images, related_sites, related_images, broll_clips


def render_image_grid(images: list[dict], empty_msg: str):
    if not images:
        st.info(empty_msg)
        return
    cols = st.columns(3)
    for i, img in enumerate(images):
        with cols[i % 3]:
            st.image(img["thumb_url"], use_container_width=True)
            dims = f" ({img['width']}x{img['height']})" if img.get("width") else ""
            st.caption(f"{img['title']}{dims} — **{img['source']}**")
            st.markdown(f"[Download High-Res]({img['full_url']}) | [Source Page]({img['source_page']})")


# ---------- 5. STREAMLIT UI ----------

st.title("Bihar PR & Video Visual Studio")
st.caption("Analyze X / Threads / YouTube links OR full video scripts -> extract clean HD media, related web photos, B-roll & zero-text viral visual ideas.")

try:
    secret_gemini = st.secrets.get("GEMINI_API_KEY", "")
    secret_pixabay = st.secrets.get("PIXABAY_API_KEY", "")
except Exception:
    secret_gemini, secret_pixabay = "", ""

with st.sidebar:
    st.header("Settings ($0 Free Tier)")
    api_key = st.text_input("Google AI Studio API Key", value=secret_gemini or os.getenv("GEMINI_API_KEY", ""), type="password")
    pixabay_key = st.text_input(
        "Optional: Free Pixabay API Key (for HD MP4 B-Roll)",
        value=secret_pixabay or os.getenv("PIXABAY_API_KEY", ""),
        type="password",
        help="Get a free key at pixabay.com/api/docs/ to unlock playable HD stock B-roll videos.",
    )
    model_id = st.selectbox("Preferred Gemini Model (Auto-Fallback On)", FALLBACK_MODELS)
    language = st.selectbox("Output Language", ["Bilingual (English + Hindi)", "Hindi (Devanagari)", "English"])
    strict_no_text = st.checkbox(
        "Strict AI No-Text Image Filter",
        value=True,
        help="Uses 1 fast Gemini Vision call to hide web/news thumbnails that contain overlaid text, banners, or watermarks.",
    )

mode_label = st.radio(
    "Choose what you want to analyze:",
    ["Paste Post / Video Link (X, Threads, YouTube, Web)", "Paste Video Script (Context + Scene Visuals + B-Roll)"],
    horizontal=True,
)
mode = "link" if mode_label.startswith("Paste Post") else "script"

url, script_or_notes, uploads = "", "", None
if mode == "link":
    url = st.text_input("Paste X, Threads, YouTube, or News/Video Link", placeholder="https://www.youtube.com/watch?v=... or https://x.com/...")
    with st.expander("Optional: Add extra notes or upload screenshots"):
        script_or_notes = st.text_area("Extra context / thread replies", height=80)
        uploads = st.file_uploader("Upload post screenshots or press circulars", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
else:
    script_or_notes = st.text_area(
        "Paste Your Full Video Script (Hindi, Hinglish, or English)",
        height=200,
        placeholder="Paste your reel or YouTube video script here. The tool will analyze every beat, find clean Wikipedia & web photos, B-roll clips, and zero-text viral image ideas...",
    )

if st.button("Analyze & Fetch Clean Visuals", type="primary", use_container_width=True):
    if not api_key:
        st.error("Add your free Google AI Studio API key in the sidebar or Streamlit Secrets.")
    elif mode == "link" and not url and not script_or_notes and not uploads:
        st.warning("Paste a link (or upload a screenshot) first.")
    elif mode == "script" and not script_or_notes.strip():
        st.warning("Paste your video script first.")
    else:
        uploaded_tuple = tuple((f.getvalue(), f.type, f.name) for f in (uploads or []))
        with st.spinner("Analyzing context, extracting clean media, scanning related websites, and filtering text-free visuals..."):
            try:
                post, analysis, used_model, wiki_imgs, openverse_imgs, related_sites, related_imgs, broll_clips = run_pipeline(
                    mode, url.strip(), script_or_notes.strip(), uploaded_tuple, model_id, language, strict_no_text, api_key, pixabay_key.strip()
                )
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.stop()

        st.subheader(analysis.get("headline", "Analysis Ready"))
        st.caption(f"Completed using **{used_model}**")

        if mode == "script":
            t_main, t_viral, t_wiki, t_rel, t_broll = st.tabs([
                "Script Context & Scenes",
                "Viral Images (Zero Text)",
                "Wikipedia & Openverse Photos",
                "Related Web Photos",
                "B-Roll Videos",
            ])

            with t_main:
                st.markdown(f"**Core Context:** {analysis.get('core_context_summary', '')}")
                ent = analysis.get("important_entities_and_facts", {})
                c1, c2, c3 = st.columns(3)
                c1.markdown("**People:**\n" + "\n".join(f"- {x}" for x in ent.get("people", [])))
                c2.markdown("**Places:**\n" + "\n".join(f"- {x}" for x in ent.get("places", [])))
                c3.markdown("**Incidents / Schemes:**\n" + "\n".join(f"- {x}" for x in ent.get("incidents_and_schemes", [])))
                if ent.get("bihar_pr_and_public_impact"):
                    st.info(f"**Bihar PR & Public Impact:** {ent['bihar_pr_and_public_impact']}")

                st.markdown("### Scene-by-Scene Visual & B-Roll Plan (Zero Text)")
                for sc in analysis.get("scene_by_scene_visuals", []):
                    with st.container(border=True):
                        st.markdown(f"**Scene {sc.get('scene_number', '')}:** _{sc.get('script_segment', '')}_")
                        st.markdown(f"- **Context:** {sc.get('key_context', '')}")
                        st.markdown(f"- **Clean Visual Shot:** {sc.get('visual_direction_no_text', '')}")
                        st.code(sc.get("broll_or_photo_query", ""), language=None)
        else:
            t_main, t_media, t_viral, t_wiki, t_rel, t_broll = st.tabs([
                "PR Brief & Impact",
                "Extracted Source Media",
                "Viral Images (Zero Text)",
                "Wikipedia & Openverse Photos",
                "Related Websites & Photos",
                "B-Roll Videos",
            ])

            with t_main:
                raw = analysis.get("raw_data", {})
                st.markdown(f"**What Happened:** {raw.get('what_happened', '')}")
                st.markdown(f"**Why It Happened:** {analysis.get('why_it_happened', '')}")
                st.markdown(f"**The Need:** {analysis.get('the_need', '')}")
                st.markdown(f"**Activity & Sentiment:** {raw.get('activity_and_sentiment', '')}")
                c1, c2 = st.columns(2)
                c1.markdown("#### Benefits for Bihar Govt\n" + "\n".join(f"- {x}" for x in analysis.get("benefits_bihar_govt", [])))
                c2.markdown("#### Benefits for People of Bihar\n" + "\n".join(f"- {x}" for x in analysis.get("benefits_people_of_bihar", [])))

                pr = analysis.get("pr_war_room_kit", {})
                st.success(f"**Core Narrative:** {pr.get('core_narrative_angle', '')}")
                h1, h2 = st.columns(2)
                h1.markdown("#### Hindi Press Hooks\n" + "\n".join(f"- {x}" for x in pr.get("press_release_hooks_hindi", [])))
                h2.markdown("#### English Press Hooks\n" + "\n".join(f"- {x}" for x in pr.get("press_release_hooks_english", [])))
                for d in pr.get("social_media_posts", []):
                    st.code(d, language=None)
                if analysis.get("ocr_and_visual_findings"):
                    with st.expander("OCR & Image Findings from Source Post"):
                        for item in analysis["ocr_and_visual_findings"]:
                            st.markdown(f"- {item}")

            with t_media:
                st.markdown("### Extracted High-Res Video Links")
                if post["video_links"]:
                    for v in post["video_links"]:
                        st.markdown(f"- **{v['quality']}:** [Open / Download Direct Video]({v['url']})")
                else:
                    st.info("No direct downloadable video stream exposed by this URL (cloud IPs are sometimes blocked by YouTube; running locally unlocks full yt-dlp streams).")

                st.markdown("### Extracted High-Res Images from Source URL")
                if post["image_urls"]:
                    cols = st.columns(min(3, len(post["image_urls"])))
                    for i, img_url in enumerate(post["image_urls"]):
                        with cols[i % 3]:
                            st.image(img_url, use_container_width=True)
                            st.markdown(f"[Open Full Resolution]({img_url})")
                else:
                    st.info("No high-resolution images found directly on the pasted page.")

                st.markdown("### Clean Extracted Links")
                if post["extracted_links"]:
                    for lnk in post["extracted_links"]:
                        st.markdown(f"- {lnk}")
                else:
                    st.info("No outbound links found.")

        with t_viral:
            st.markdown("### Viral Clean Visual Concepts (Strictly NO TEXT on Images)")
            for idx, idea in enumerate(analysis.get("viral_no_text_image_ideas", []), 1):
                with st.container(border=True):
                    st.markdown(f"#### {idx}. {idea.get('style_type', 'Viral Visual')}")
                    st.markdown(f"**Best Used For:** {idea.get('scene_or_usage', '')}")
                    st.markdown(f"**Why It Hooks Viewers:** {idea.get('why_it_goes_viral', '')}")
                    st.markdown(f"**Clean Stock / Web Search Term:** `{idea.get('clean_search_query', '')}`")
                    st.markdown("**Ready-to-Copy AI Image Prompt (Zero Text):**")
                    st.code(idea.get("ai_image_prompt_no_text", ""), language=None)

        with t_wiki:
            st.markdown("### Wikipedia & Wikimedia Commons High-Res Photos")
            render_image_grid(wiki_imgs, "No clean Wikipedia/Wikimedia photos matched these queries.")
            st.markdown("### Openverse Clean Photographs (Free CC-Licensed)")
            render_image_grid(openverse_imgs, "No Openverse photographs matched these queries.")

        with t_rel:
            st.markdown("### Related Websites Covering This Topic / Place / Incident")
            if related_sites:
                for s in related_sites:
                    st.markdown(f"- **[{s['title']}]({s['url']})** — {s['snippet'][:140]}...")
            else:
                st.info("No related websites returned on this query.")
            st.markdown("### High-Res Related Images for Editing (Topic / Place / Incident)")
            render_image_grid(related_imgs, "No text-free related web photos passed the filter (uncheck Strict AI No-Text Filter in the sidebar to see all raw results).")

        with t_broll:
            st.markdown("### B-Roll Video Clips (Wikimedia Commons, Pixabay & Web)")
            if not pixabay_key:
                st.info("Want instant playable 1080p/4K stock B-roll MP4s? Add a free Pixabay API key in the sidebar (pixabay.com/api/docs/).")
            if broll_clips:
                bcols = st.columns(2)
                for i, clip in enumerate(broll_clips):
                    with bcols[i % 2]:
                        with st.container(border=True):
                            st.markdown(f"**{clip['title']}**")
                            st.caption(f"{clip['source']} | {clip['resolution']} | {clip['duration']}")
                            if clip.get("playable"):
                                st.video(clip["video_url"])
                            st.markdown(f"[Download / Open Video]({clip['video_url']})")
            else:
                st.info("No B-roll clips found for these queries yet.")
