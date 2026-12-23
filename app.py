import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, quote_plus, urlparse

import requests
import streamlit as st
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

st.set_page_config(page_title="Video Context, Wikipedia & Social Video Finder", layout="wide")

WIKI_HEADERS = {
    "User-Agent": "BiharPRWikiExtractor/3.5 (https://streamlit.app; contact@biharpr.local)"
}
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"
}

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-helium",
]

PLATFORMS_ORDER = [
    "YouTube",
    "Instagram",
    "Facebook",
    "X (Twitter)",
    "Threads",
]

CATEGORIES_ORDER = ["Topic", "Subject", "Place", "People"]


def generate_with_fallback(client: genai.Client, preferred_model: str, contents, config: types.GenerateContentConfig):
    ordered = [preferred_model] + [m for m in FALLBACK_MODELS if m != preferred_model]
    last_error = None
    for model_name in ordered:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=model_name, contents=contents, config=config)
                return resp, model_name
            except Exception as e:
                last_error = e
                err = str(e).upper()
                transient = any(
                    k in err
                    for k in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "HIGH DEMAND", "OVERLOADED", "500", "504", "404", "NOT_FOUND")
                )
                if not transient:
                    raise e
                if attempt == 0 and ("503" in err or "UNAVAILABLE" in err):
                    time.sleep(1.5)
                    continue
                break
    raise RuntimeError(f"All Gemini models are temporarily busy. Try again in 30 seconds. Last error: {last_error}")


# ---------- 1. VIDEO / POST INPUT HELPERS ----------

def normalize_youtube_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    video_id = ""
    if "youtu.be" in host:
        video_id = parsed.path.lstrip("/").split("/")[0]
    elif "/shorts/" in parsed.path:
        video_id = parsed.path.split("/shorts/")[1].split("/")[0]
    elif "/live/" in parsed.path:
        video_id = parsed.path.split("/live/")[1].split("/")[0]
    else:
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    if not video_id:
        raise ValueError("Could not find a valid YouTube video ID in that link.")
    return f"https://www.youtube.com/watch?v={video_id}", video_id


def fetch_youtube_captions_fallback(video_id: str) -> str:
    try:
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id, languages=["hi", "en", "en-IN"])
        return " ".join(
            getattr(item, "text", item["text"] if isinstance(item, dict) else "")
            for item in fetched
        )
    except Exception:
        return ""


def extract_x_post_media(url: str) -> dict:
    match = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", url)
    status_match = re.search(r"status/(\d+)", url)
    if not status_match:
        raise ValueError("Could not find a valid X/Twitter post ID.")
    tweet_id = match.group(2) if match else status_match.group(1)
    user = match.group(1) if match else "i"

    resp = requests.get(f"https://api.fxtwitter.com/{user}/status/{tweet_id}", headers=WIKI_HEADERS, timeout=12)
    if not resp.ok:
        raise RuntimeError(f"Could not read X post (HTTP {resp.status_code}).")
    tweet = resp.json().get("tweet") or resp.json().get("status") or {}
    media = tweet.get("media") or {}

    video_url = ""
    for v in media.get("videos") or []:
        if v.get("url"):
            video_url = v["url"]
            break

    photo_urls = [p["url"] for p in (media.get("photos") or []) if p.get("url")]
    quote_text = ""
    if tweet.get("quote"):
        q = tweet["quote"]
        quote_text = f"\n\n[Quoted Post]: {q.get('text', '')}"
        if not video_url:
            for v in (q.get("media") or {}).get("videos") or []:
                if v.get("url"):
                    video_url = v["url"]
                    break

    return {
        "author": f"{tweet.get('author', {}).get('name', '')} (@{tweet.get('author', {}).get('screen_name', '')})",
        "text": (tweet.get("text") or "") + quote_text,
        "video_url": video_url,
        "photo_urls": photo_urls[:4],
    }


def upload_media_bytes_to_gemini(client: genai.Client, data: bytes, mime_type: str, suffix: str):
    if len(data) < 15 * 1024 * 1024:
        return types.Part.from_bytes(data=data, mime_type=mime_type), None

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        uploaded = client.files.upload(file=tmp_path, config={"mime_type": mime_type})
        waited = 0
        while str(getattr(uploaded, "state", "")).upper().endswith("PROCESSING") and waited < 120:
            time.sleep(3)
            waited += 3
            uploaded = client.files.get(name=uploaded.name)
        if str(getattr(uploaded, "state", "")).upper().endswith("FAILED"):
            raise RuntimeError("Gemini failed to process the uploaded video/audio file.")
        return uploaded, uploaded.name
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------- 2. STAGE 1: CONTEXT ANALYSIS + CATEGORIZED SEARCH BUCKETS ----------

def transcribe_and_analyze_context(
    api_key: str,
    model_id: str,
    input_mode: str,
    url: str,
    script_text: str,
    uploaded_file,
    output_lang: str,
) -> tuple[dict, str]:
    client = genai.Client(api_key=api_key)
    remote_file_name = None
    is_script = input_mode == "Paste Script"

    buckets_schema = """
  "social_search_buckets": {
    "Topic": {
      "label": "Exact event, scheme, or incident name (e.g. 'Hapur Sankalp Rally' or 'Bharat Ka Loksangeet')",
      "queries": ["2 SHORT 2-4 word search queries for this exact event/topic (keep short so Instagram Reels & Facebook Videos match)"]
    },
    "Subject": {
      "label": "Broader subject, theme, or policy area (e.g. 'BJP Political Rally' or 'Bihar Folk Music')",
      "queries": ["2 SHORT 2-4 word search queries for this subject/theme"]
    },
    "Place": {
      "label": "Exact city, district, state, or venue (e.g. 'Hapur Uttar Pradesh' or 'Bapu Sabhagar Patna')",
      "queries": ["1-2 SHORT 2-3 word search queries for this location/venue + event"]
    },
    "People": {
      "label": "Key leaders or people involved (e.g. 'Samrat Choudhary, PM Narendra Modi')",
      "queries": ["2 SHORT 2-3 word search queries naming the main people (e.g. 'Samrat Choudhary', 'PM Modi Hapur')"]
    }
  }
"""

    if is_script:
        system_prompt = f"""
You are a Senior Video Researcher & Bihar Political/Governance PR Analyst.
Read the provided script, understand its complete context quickly and concisely, and:
1. Choose 5 to 6 REAL, specific Wikipedia articles matching the exact people, places, institutions, schemes, or events (plus up to 2 Hindi Wikipedia titles when relevant).
2. Build `social_search_buckets` categorized strictly into Topic, Subject, Place, and People with SHORT 2-4 word search queries (short queries are critical so Instagram Reels and Facebook Videos return hits).

Output language for analysis fields: {output_lang} (keep `english_wikipedia_articles` and `social_search_buckets` queries in concise English/Hinglish keywords).

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Clear 1-line title describing the script",
  "on_screen_text_and_visuals": ["Key people, places, numbers, or scenes mentioned in the script"],
  "context_understanding": {{
    "what_happened": "Concise factual breakdown",
    "why_it_happened": "Underlying trigger or background",
    "the_need": "Specific problem or gap addressed",
    "benefits_bihar_govt": ["Concrete implications/benefits for the Bihar Government"],
    "benefits_people_of_bihar": ["Concrete implications/benefits for the people of Bihar"],
    "pr_takeaways": ["Key PR angles"]
  }},
  "english_wikipedia_articles": [
    {{"title": "Exact English Wikipedia Article Title", "why_relevant": "Short 1-line reason"}}
  ],
  "hindi_wikipedia_articles": [
    {{"title": "Exact Hindi Wikipedia Article Title in Devanagari", "why_relevant": "Short 1-line reason"}}
  ],
{buckets_schema}
}}
"""
    else:
        system_prompt = f"""
You are a Senior Video Researcher & Bihar Political/Governance PR Analyst.

YOUR JOB (STRICT ORDER):
1. TRANSCRIBE FIRST: Produce a clean verbatim transcript of everything spoken in the video/audio (original Hindi/Hinglish/English) plus note key on-screen text/banners.
2. UNDERSTAND CONTEXT: Break down what happened, why it happened, the need, and impacts on the Bihar Government (including CM Samrat Choudhary if relevant) and the people of Bihar.
3. CHOOSE EXACT WIKIPEDIA ARTICLES: Select 5 to 6 REAL, specific English Wikipedia article titles (plus up to 2 Hindi Wikipedia titles if relevant) matching the exact people, places, institutions, schemes, or events.
4. BUILD CATEGORIZED SOCIAL VIDEO QUERIES: Fill `social_search_buckets` for Topic, Subject, Place, and People using SHORT 2-4 word queries so Instagram Reels, Facebook Videos, YouTube, and X return real matches.

Output language for analysis fields: {output_lang} (keep `transcript` in original spoken language and `english_wikipedia_articles` / search queries in concise English/Hinglish).

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Clear 1-line title describing the video/post",
  "transcript": "Full verbatim spoken transcript with rough timestamps like [00:00]",
  "on_screen_text_and_visuals": ["Key names, numbers, banners, or locations seen"],
  "context_understanding": {{
    "what_happened": "Detailed factual breakdown",
    "why_it_happened": "Underlying trigger or background",
    "the_need": "Specific problem or gap addressed",
    "benefits_bihar_govt": ["Concrete benefits/implications for the Bihar Government"],
    "benefits_people_of_bihar": ["Concrete benefits/implications for the people of Bihar"],
    "pr_takeaways": ["Key PR narrative angles"]
  }},
  "english_wikipedia_articles": [
    {{"title": "Exact English Wikipedia Article Title", "why_relevant": "Short 1-line reason"}}
  ],
  "hindi_wikipedia_articles": [
    {{"title": "Exact Hindi Wikipedia Article Title in Devanagari", "why_relevant": "Short 1-line reason"}}
  ],
{buckets_schema}
}}
"""

    contents = []
    try:
        if input_mode == "YouTube Link":
            canonical_yt, video_id = normalize_youtube_url(url)
            contents.append(types.Part.from_uri(file_uri=canonical_yt, mime_type="video/mp4"))
            contents.append(
                f"Watch and listen to this full YouTube video ({canonical_yt}). "
                "Transcribe all spoken words accurately, understand the full context, pick exact Wikipedia articles, "
                "and create short categorized search queries (Topic, Subject, Place, People) for social media videos."
            )
            try:
                resp, used_model = generate_with_fallback(
                    client, model_id, contents,
                    types.GenerateContentConfig(system_instruction=system_prompt, response_mime_type="application/json", temperature=0.2),
                )
                return json.loads(re.sub(r"^```json\s*|\s*```$", "", resp.text.strip())), used_model
            except Exception as yt_err:
                captions = fetch_youtube_captions_fallback(video_id)
                if not captions:
                    raise RuntimeError(
                        f"Could not process this YouTube link directly ({yt_err}) and auto-captions were unavailable. "
                        "Make sure the video is public, or upload the video/audio file directly."
                    )
                contents = [f"YouTube URL: {canonical_yt}\n\nCaptions Transcript:\n{captions[:25000]}"]

        elif input_mode == "X (Twitter) Post / Video Link":
            x_data = extract_x_post_media(url)
            prompt_text = f"X Post by {x_data['author']}:\n{x_data['text']}\n\nTranscribe any attached video/audio, read any attached image text, understand full context, choose exact Wikipedia articles, and build short Topic/Subject/Place/People search queries."
            if x_data["video_url"]:
                v_resp = requests.get(x_data["video_url"], headers=WIKI_HEADERS, timeout=25)
                v_resp.raise_for_status()
                media_part, remote_file_name = upload_media_bytes_to_gemini(client, v_resp.content, "video/mp4", ".mp4")
                contents.append(media_part)
            else:
                for p_url in x_data["photo_urls"]:
                    r = requests.get(p_url, headers=WIKI_HEADERS, timeout=10)
                    if r.ok and r.headers.get("content-type", "").startswith("image/"):
                        contents.append(types.Part.from_bytes(data=r.content, mime_type=r.headers["content-type"].split(";")[0]))
            contents.append(prompt_text)

        elif input_mode == "Upload Video / Audio File":
            file_bytes = uploaded_file.getvalue()
            mime = uploaded_file.type or "video/mp4"
            ext = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            media_part, remote_file_name = upload_media_bytes_to_gemini(client, file_bytes, mime, ext)
            contents.append(media_part)
            contents.append("Transcribe this entire video/audio file accurately first, understand its full context, select exact Wikipedia articles, and build short Topic/Subject/Place/People social video search queries.")

        else:
            contents.append(f"Analyze this script, choose exact matching Wikipedia articles, and build short Topic/Subject/Place/People social video search queries:\n\n{script_text}")

        resp, used_model = generate_with_fallback(
            client, model_id, contents,
            types.GenerateContentConfig(system_instruction=system_prompt, response_mime_type="application/json", temperature=0.2),
        )
        parsed = json.loads(re.sub(r"^```json\s*|\s*```$", "", resp.text.strip()))
        if is_script:
            parsed["transcript"] = script_text
        return parsed, used_model
    finally:
        if remote_file_name:
            try:
                client.files.delete(name=remote_file_name)
            except Exception:
                pass


# ---------- 3. STAGE 2A: WIKIPEDIA-ONLY MEDIA EXTRACTION (ALL IMAGES, NO LIMITS) ----------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_wikipedia_article_with_all_media(title: str, lang: str = "en") -> dict | None:
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    session = requests.Session()
    session.headers.update(WIKI_HEADERS)

    try:
        article = None
        for search_try in range(2):
            r = session.get(
                api_url,
                params={
                    "action": "query",
                    "titles": title,
                    "redirects": 1,
                    "prop": "extracts|info|pageimages",
                    "exintro": 1,
                    "explaintext": 1,
                    "exsentences": 3,
                    "inprop": "url",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 1000,
                    "format": "json",
                },
                timeout=8,
            )
            if r.ok:
                pages = (r.json().get("query") or {}).get("pages") or {}
                for pid, page in pages.items():
                    if pid != "-1" and "missing" not in page:
                        article = {
                            "lang": lang,
                            "title": page.get("title", title),
                            "url": page.get("fullurl", f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"),
                            "summary": page.get("extract", ""),
                            "original_image": page.get("original") or {},
                            "thumb_image": page.get("thumbnail") or {},
                        }
                        break
            if article or search_try == 1:
                break

            sr = session.get(
                api_url,
                params={"action": "query", "list": "search", "srsearch": title, "srlimit": 1, "format": "json"},
                timeout=8,
            )
            hits = ((sr.json().get("query") or {}).get("search") or []) if sr.ok else []
            if not hits or hits[0]["title"].lower() == title.lower():
                break
            title = hits[0]["title"]

        if not article:
            return None

        images, videos, audios = [], [], []
        seen_urls = set()

        orig = article.get("original_image") or {}
        thumb = article.get("thumb_image") or {}
        if orig.get("source"):
            seen_urls.add(orig["source"])
            images.append({
                "title": f"{article['title']} (Main Photo)",
                "thumb_url": thumb.get("source") or orig["source"],
                "full_url": orig["source"],
                "desc_url": article["url"],
                "article_title": article["title"],
                "article_url": article["url"],
                "width": orig.get("width") or 0,
                "height": orig.get("height") or 0,
                "is_lead": True,
            })

        cont_params = {}
        for _ in range(10):
            r = session.get(
                api_url,
                params={
                    "action": "query",
                    "titles": article["title"],
                    "redirects": 1,
                    "generator": "images",
                    "gimlimit": "max",
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime|mediatype",
                    "iiurlwidth": 900,
                    "format": "json",
                    **cont_params,
                },
                timeout=10,
            )
            if not r.ok:
                break
            data = r.json()
            pages = (data.get("query") or {}).get("pages") or {}

            for page in pages.values():
                file_title = page.get("title", "").replace("File:", "")
                info_list = page.get("imageinfo") or []
                if not info_list:
                    continue
                info = info_list[0]
                full_url = info.get("url", "")
                if not full_url or full_url in seen_urls:
                    continue

                mime = (info.get("mime") or "").lower()
                mtype = (info.get("mediatype") or "").upper()
                width = info.get("width") or 0
                height = info.get("height") or 0
                size_bytes = info.get("size") or 0
                desc_url = info.get("descriptionurl") or article["url"]

                if mtype == "VIDEO" or mime.startswith("video/") or full_url.lower().endswith((".webm", ".ogv", ".mp4")):
                    seen_urls.add(full_url)
                    videos.append({
                        "title": file_title,
                        "url": full_url,
                        "desc_url": desc_url,
                        "article_title": article["title"],
                        "article_url": article["url"],
                        "mime": mime,
                        "resolution": f"{width}x{height}" if width else "Original",
                        "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else 0,
                    })
                elif mtype == "AUDIO" or mime.startswith("audio/") or full_url.lower().endswith((".ogg", ".oga", ".mp3", ".wav", ".flac")):
                    seen_urls.add(full_url)
                    audios.append({
                        "title": file_title,
                        "url": full_url,
                        "desc_url": desc_url,
                        "article_title": article["title"],
                        "article_url": article["url"],
                        "mime": mime,
                        "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else 0,
                    })
                elif (
                    mtype in ("BITMAP", "DRAWING")
                    or mime.startswith("image/")
                    or full_url.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg", ".tif", ".tiff"))
                ):
                    seen_urls.add(full_url)
                    images.append({
                        "title": file_title,
                        "thumb_url": info.get("thumburl") or full_url,
                        "full_url": full_url,
                        "desc_url": desc_url,
                        "article_title": article["title"],
                        "article_url": article["url"],
                        "width": width,
                        "height": height,
                        "is_lead": False,
                    })

            if "continue" in data:
                cont_params = data["continue"]
            else:
                break

        images.sort(key=lambda x: (x["is_lead"], x["width"] * x["height"]), reverse=True)
        article["images"] = images
        article["videos"] = videos
        article["audios"] = audios
        return article
    except Exception:
        return None
    finally:
        session.close()


def gather_wikipedia_only_assets(analysis: dict) -> tuple[list[dict], list[dict], list[dict]]:
    en_specs = analysis.get("english_wikipedia_articles") or []
    hi_specs = analysis.get("hindi_wikipedia_articles") or []

    jobs = [(item.get("title", ""), item.get("why_relevant", ""), "en") for item in en_specs if item.get("title")]
    jobs += [(item.get("title", ""), item.get("why_relevant", ""), "hi") for item in hi_specs if item.get("title")]

    articles, all_videos, all_audios = [], [], []
    seen_articles, seen_vid, seen_aud = set(), set(), set()

    def run_job(job):
        title, reason, lang = job
        art = fetch_single_wikipedia_article_with_all_media(title, lang)
        if art:
            art = dict(art)
            art["why_relevant"] = reason
        return art

    with ThreadPoolExecutor(max_workers=8) as pool:
        for art in pool.map(run_job, jobs):
            if not art:
                continue
            key = (art["lang"], art["title"].lower())
            if key in seen_articles:
                continue
            seen_articles.add(key)
            articles.append(art)

            for v in art.get("videos", []):
                if v["url"] not in seen_vid:
                    seen_vid.add(v["url"])
                    all_videos.append(v)
            for a in art.get("audios", []):
                if a["url"] not in seen_aud:
                    seen_aud.add(a["url"])
                    all_audios.append(a)

    return articles, all_videos, all_audios


# ---------- 4. STAGE 2B: MULTI-PLATFORM VIDEO-ONLY FINDER (TOPIC / SUBJECT / PLACE / PEOPLE) ----------

def canonical_youtube_key(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not any(d in host for d in ("youtube.com", "youtu.be")):
        return None
    vid, is_short = "", False
    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
    elif "/shorts/" in parsed.path:
        vid = parsed.path.split("/shorts/")[1].split("/")[0]
        is_short = True
    elif "/watch" in parsed.path:
        vid = parse_qs(parsed.query).get("v", [""])[0]
    elif "/live/" in parsed.path:
        vid = parsed.path.split("/live/")[1].split("/")[0]
    if not vid or len(vid) < 6:
        return None
    clean_url = f"https://www.youtube.com/shorts/{vid}" if is_short else f"https://www.youtube.com/watch?v={vid}"
    return vid, clean_url


def canonical_instagram_video_key(url: str) -> tuple[str, str, str] | None:
    """Strictly matches Instagram video URLs: /reel/, /reels/, /<user>/reel/, /tv/."""
    m = re.search(r"instagram\.com/(?:[A-Za-z0-9._]+/)?(reel|reels|tv)/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if not m:
        return None
    kind_raw = m.group(1).lower()
    kind = "reel" if kind_raw in ("reel", "reels") else "tv"
    code = m.group(2)
    label = "Reel" if kind == "reel" else "IGTV Video"
    return code, f"https://www.instagram.com/{kind}/{code}/", label


def canonical_facebook_video_key(url: str) -> tuple[str, str, str] | None:
    """Strictly matches ALL Facebook video/reel URL formats."""
    low = url.lower()
    if "fb.watch/" in low:
        m = re.search(r"fb\.watch/([A-Za-z0-9_-]+)", url)
        if m:
            return f"fbw_{m.group(1)}", f"https://fb.watch/{m.group(1)}/", "FB Video"
    if "facebook.com" not in low:
        return None

    m_reel = re.search(r"facebook\.com/(?:reel|reels)/(\d+)", url, re.IGNORECASE)
    if m_reel:
        return f"reel_{m_reel.group(1)}", f"https://www.facebook.com/reel/{m_reel.group(1)}/", "FB Reel"

    m_share_r = re.search(r"facebook\.com/share/r/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if m_share_r:
        return f"sh_r_{m_share_r.group(1)}", f"https://www.facebook.com/share/r/{m_share_r.group(1)}/", "FB Reel"

    m_share_v = re.search(r"facebook\.com/share/v/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if m_share_v:
        return f"sh_v_{m_share_v.group(1)}", f"https://www.facebook.com/share/v/{m_share_v.group(1)}/", "FB Video"

    m_vid = re.search(r"facebook\.com/.+?/videos/(?:[^/]+/)?(\d+)", url, re.IGNORECASE)
    if m_vid:
        return f"vid_{m_vid.group(1)}", f"https://www.facebook.com/watch/?v={m_vid.group(1)}", "FB Video"

    if "/watch" in low or "video.php" in low:
        vid = parse_qs(urlparse(url).query).get("v", [""])[0]
        if vid and vid.isdigit():
            return f"watch_{vid}", f"https://www.facebook.com/watch/?v={vid}", "FB Video"

    return None


def verify_x_video_post(url: str, fallback_title: str, category: str, category_label: str) -> dict | None:
    m = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", url)
    if not m:
        return None
    user, tweet_id = m.group(1), m.group(2)
    try:
        r = requests.get(f"https://api.fxtwitter.com/{user}/status/{tweet_id}", headers=WIKI_HEADERS, timeout=5)
        if not r.ok:
            return None
        tweet = r.json().get("tweet") or r.json().get("status") or {}
        videos = (tweet.get("media") or {}).get("videos") or []
        q_videos = ((tweet.get("quote") or {}).get("media") or {}).get("videos") or []
        if not videos and not q_videos:
            return None

        author = tweet.get("author") or {}
        handle = author.get("screen_name") or user
        raw_text = re.sub(r"\s+", " ", (tweet.get("text") or fallback_title or "")).strip()
        title = (raw_text[:115] + "...") if len(raw_text) > 115 else (raw_text or f"Video post by @{handle}")
        dur = (videos[0] if videos else q_videos[0]).get("duration")
        dur_str = f"{int(dur)}s" if isinstance(dur, (int, float)) and dur > 0 else "Video"
        views = tweet.get("views")
        meta = f"@{handle} • {dur_str}" + (f" • {views:,} views" if isinstance(views, int) else "")
        return {
            "id": f"x_{tweet_id}",
            "platform": "X (Twitter)",
            "category": category,
            "category_label": category_label,
            "title": title,
            "url": f"https://x.com/{handle}/status/{tweet_id}",
            "meta": meta,
        }
    except Exception:
        return None


def verify_threads_video_post(url: str, fallback_title: str, category: str, category_label: str) -> dict | None:
    m = re.search(r"threads\.(?:net|com)/@?([^/]+)/post/([A-Za-z0-9_-]+)", url)
    if not m:
        return None
    handle, code = m.group(1), m.group(2)
    try:
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=4)
        if not r.ok:
            return None
        html = r.text
        if 'property="og:video"' not in html and '"video_versions"' not in html and '"is_video":true' not in html:
            return None
        return {
            "id": f"th_{code}",
            "platform": "Threads",
            "category": category,
            "category_label": category_label,
            "title": fallback_title or f"Threads Video by @{handle}",
            "url": f"https://www.threads.net/@{handle}/post/{code}",
            "meta": f"@{handle} • Verified Video",
        }
    except Exception:
        return None


def ddgs_text_multi(query: str, max_results: int = 8) -> list[dict]:
    """Queries India-region metasearch across multiple engines so Instagram & Facebook URLs surface reliably."""
    for backend in ("auto", "bing,google,yahoo", "brave,duckduckgo"):
        try:
            hits = DDGS(timeout=6).text(query, region="in-en", max_results=max_results, backend=backend) or []
            if hits:
                return hits
        except Exception:
            continue
    return []


def ddgs_videos_in(query: str, max_results: int = 10) -> list[dict]:
    try:
        return DDGS(timeout=6).videos(query, region="in-en", max_results=max_results) or []
    except Exception:
        return []


def normalize_buckets(analysis: dict) -> dict[str, dict]:
    raw = analysis.get("social_search_buckets") or {}
    fallback_q = (analysis.get("headline") or "")[:50]
    cleaned = {}
    for cat in CATEGORIES_ORDER:
        entry = raw.get(cat) or raw.get(cat.lower()) or {}
        label = (entry.get("label") or "").strip()
        queries = [q.strip() for q in (entry.get("queries") or []) if q and q.strip()]
        if not queries and label:
            queries = [label]
        if not queries and cat == "Topic" and fallback_q:
            queries = [fallback_q]
        cleaned[cat] = {"label": label or (queries[0] if queries else cat), "queries": queries[:2]}
    return cleaned


@st.cache_data(ttl=3600, show_spinner=False)
def gather_categorized_social_videos(buckets_json: str, exclude_url: str = "") -> list[dict]:
    """
    Searches YouTube, Instagram, Facebook, X, and Threads across Topic, Subject, Place, and People.
    Returns a flat list of verified VIDEO-ONLY items tagged with platform + category + category_label.
    """
    if not DDGS:
        return []

    buckets = json.loads(buckets_json)
    exclude_norm = exclude_url.strip().rstrip("/").lower()

    # Build targeted short-query tasks per category
    search_tasks = []
    for cat in CATEGORIES_ORDER:
        label = buckets[cat]["label"]
        qs = buckets[cat]["queries"]
        if not qs:
            continue
        q1 = qs[0]
        q2 = qs[1] if len(qs) > 1 else q1

        # 1. Instagram Reels (short query + domain-level & path-level variants)
        search_tasks.append(("text", cat, label, f"site:instagram.com reel {q1}", 8))
        if cat in ("Topic", "People"):
            search_tasks.append(("text", cat, label, f"site:instagram.com/reel {q2}", 8))

        # 2. Facebook Reels & Videos (two clean patterns — avoids brittle OR syntax)
        search_tasks.append(("text", cat, label, f"site:facebook.com reel {q1}", 8))
        search_tasks.append(("text", cat, label, f"site:facebook.com videos {q2}", 8))

        # 3. YouTube & general video search
        search_tasks.append(("videos", cat, label, q1, 8))

        # 4. X & Threads candidates (will be strictly verified for video below)
        if cat in ("Topic", "People", "Subject"):
            search_tasks.append(("text", cat, label, f"site:x.com {q1}", 7))
        if cat == "Topic":
            search_tasks.append(("text", cat, label, f"site:threads.net {q1} video", 5))

    def run_task(task):
        kind, cat, label, q, limit = task
        hits = ddgs_videos_in(q, limit) if kind == "videos" else ddgs_text_multi(q, limit)
        return kind, cat, label, hits

    results_by_id = {}
    x_candidates = {}
    th_candidates = {}

    def add_item(item: dict):
        if item["url"].rstrip("/").lower() == exclude_norm:
            return
        if item["id"] not in results_by_id:
            results_by_id[item["id"]] = item

    with ThreadPoolExecutor(max_workers=8) as pool:
        for kind, cat, label, hits in pool.map(run_task, search_tasks):
            for hit in hits:
                link = (hit.get("content") if kind == "videos" else hit.get("href")) or ""
                title = (hit.get("title") or "").strip()
                dur = hit.get("duration") or ""
                pub = hit.get("publisher") or ""
                if not link or link.rstrip("/").lower() == exclude_norm:
                    continue

                yt = canonical_youtube_key(link)
                if yt:
                    yt_kind = "Short" if "/shorts/" in yt[1] else "Video"
                    meta = " • ".join(p for p in (yt_kind, dur, pub) if p)
                    add_item({
                        "id": f"yt_{yt[0]}",
                        "platform": "YouTube",
                        "category": cat,
                        "category_label": label,
                        "title": title or "YouTube Video",
                        "url": yt[1],
                        "meta": meta,
                    })
                    continue

                ig = canonical_instagram_video_key(link)
                if ig:
                    add_item({
                        "id": f"ig_{ig[0]}",
                        "platform": "Instagram",
                        "category": cat,
                        "category_label": label,
                        "title": title or f"Instagram {ig[2]}",
                        "url": ig[1],
                        "meta": ig[2],
                    })
                    continue

                fb = canonical_facebook_video_key(link)
                if fb:
                    add_item({
                        "id": f"fb_{fb[0]}",
                        "platform": "Facebook",
                        "category": cat,
                        "category_label": label,
                        "title": title or f"Facebook {fb[2]}",
                        "url": fb[1],
                        "meta": fb[2],
                    })
                    continue

                m_x = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", link)
                if m_x and m_x.group(2) not in x_candidates:
                    x_candidates[m_x.group(2)] = (link, title, cat, label)
                    continue

                m_th = re.search(r"threads\.(?:net|com)/@?([^/]+)/post/([A-Za-z0-9_-]+)", link)
                if m_th and m_th.group(2) not in th_candidates:
                    th_candidates[m_th.group(2)] = (link, title, cat, label)

    # Verify X and Threads candidates in parallel so ONLY genuine video posts appear
    with ThreadPoolExecutor(max_workers=8) as pool:
        x_futs = [pool.submit(verify_x_video_post, lnk, ttl, cat, lbl) for lnk, ttl, cat, lbl in list(x_candidates.values())[:10]]
        th_futs = [pool.submit(verify_threads_video_post, lnk, ttl, cat, lbl) for lnk, ttl, cat, lbl in list(th_candidates.values())[:4]]
        for fut in x_futs + th_futs:
            item = fut.result()
            if item:
                add_item(item)

    return list(results_by_id.values())


# ---------- 5. CLEAN STREAMLIT INTERFACE ----------

st.title("Video Context, Wikipedia Media & Social Video Finder")
st.caption("1) Transcribe & understand context -> 2) Extract EVERY image/video/audio from matched Wikipedia pages -> 3) Find YouTube, Instagram, Facebook & X videos categorized by Topic, Subject, Place & People.")

try:
    secret_gemini = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_gemini = ""

with st.sidebar:
    st.header("Settings ($0 Free Tier)")
    api_key = st.text_input("Google AI Studio API Key", value=secret_gemini or os.getenv("GEMINI_API_KEY", ""), type="password")
    model_id = st.selectbox("Gemini Model (Auto-Fallback On)", FALLBACK_MODELS)
    output_lang = st.selectbox("Analysis Language", ["Bilingual (English + Hindi)", "Hindi (Devanagari)", "English"])

input_mode = st.radio(
    "Input Source:",
    ["YouTube Link", "X (Twitter) Post / Video Link", "Upload Video / Audio File", "Paste Script"],
    horizontal=True,
)

url, script_text, uploaded_file = "", "", None
if input_mode in ("YouTube Link", "X (Twitter) Post / Video Link"):
    placeholder = "https://www.youtube.com/watch?v=..." if input_mode == "YouTube Link" else "https://x.com/..."
    url = st.text_input(f"Paste {input_mode}", placeholder=placeholder)
elif input_mode == "Upload Video / Audio File":
    uploaded_file = st.file_uploader("Upload Video or Audio to Transcribe", type=["mp4", "mov", "webm", "mp3", "wav", "m4a"])
else:
    script_text = st.text_area("Paste Video Script (Hindi / Hinglish / English)", height=180)

if st.button("Analyze Context, Extract Wikipedia Media & Find Social Videos", type="primary", use_container_width=True):
    if not api_key:
        st.error("Add your free Google AI Studio API key in the sidebar or Streamlit Secrets.")
        st.stop()
    if input_mode in ("YouTube Link", "X (Twitter) Post / Video Link") and not url.strip():
        st.warning("Paste a link first.")
        st.stop()
    if input_mode == "Upload Video / Audio File" and not uploaded_file:
        st.warning("Upload a video or audio file first.")
        st.stop()
    if input_mode == "Paste Script" and not script_text.strip():
        st.warning("Paste a script first.")
        st.stop()

    t0 = time.perf_counter()
    with st.spinner("Step 1/2: Understanding context and building Topic, Subject, Place & People search categories..."):
        try:
            analysis, used_model = transcribe_and_analyze_context(
                api_key, model_id, input_mode, url.strip(), script_text.strip(), uploaded_file, output_lang
            )
        except Exception as e:
            st.error(f"Transcription / Analysis error: {e}")
            st.stop()
    ai_seconds = round(time.perf_counter() - t0, 1)

    buckets = normalize_buckets(analysis)
    buckets_json = json.dumps(buckets, sort_keys=True)

    t1 = time.perf_counter()
    with st.spinner("Step 2/2: Extracting all Wikipedia media & searching YouTube, Instagram, Facebook & X videos in parallel..."):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_wiki = pool.submit(gather_wikipedia_only_assets, analysis)
            f_social = pool.submit(gather_categorized_social_videos, buckets_json, url.strip())
            articles, wiki_videos, wiki_audios = f_wiki.result()
            social_videos = f_social.result()
    fetch_seconds = round(time.perf_counter() - t1, 1)

    st.session_state["last_result"] = {
        "analysis": analysis,
        "used_model": used_model,
        "articles": articles,
        "wiki_videos": wiki_videos,
        "wiki_audios": wiki_audios,
        "social_videos": social_videos,
        "buckets": buckets,
        "ai_seconds": ai_seconds,
        "fetch_seconds": fetch_seconds,
    }

if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    analysis = res["analysis"]
    used_model = res["used_model"]
    articles = res["articles"]
    wiki_videos = res["wiki_videos"]
    wiki_audios = res["wiki_audios"]
    social_videos = res.get("social_videos", [])
    buckets = res.get("buckets", {})

    total_images = sum(len(art.get("images", [])) for art in articles)
    total_social_videos = len(social_videos)

    st.subheader(analysis.get("headline", "Context & Media Ready"))
    st.caption(
        f"Model: **{used_model}** | Speed: **AI {res['ai_seconds']}s • Fetch {res['fetch_seconds']}s** | "
        f"Wiki Articles: **{len(articles)}** | Wiki Images: **{total_images}** | "
        f"Wiki Video/Audio: **{len(wiki_videos) + len(wiki_audios)}** | Social Video Links: **{total_social_videos}**"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Transcript & Context",
        f"2. Wikipedia Articles ({len(articles)})",
        f"3. All Wikipedia Images ({total_images})",
        f"4. Wikipedia Video & Audio ({len(wiki_videos) + len(wiki_audios)})",
        f"5. Social Media Videos ({total_social_videos})",
    ])

    with tab1:
        st.markdown("### Script / Video Transcript")
        st.text_area("Transcript / Script", analysis.get("transcript", ""), height=200)

        if analysis.get("on_screen_text_and_visuals"):
            st.markdown("### Key Entities & Visual Cues")
            for item in analysis["on_screen_text_and_visuals"]:
                st.markdown(f"- {item}")

        ctx = analysis.get("context_understanding", {})
        st.markdown("### Understood Context & PR Breakdown")
        st.markdown(f"**What Happened:** {ctx.get('what_happened', '')}")
        st.markdown(f"**Why It Happened:** {ctx.get('why_it_happened', '')}")
        st.markdown(f"**The Need:** {ctx.get('the_need', '')}")

        c1, c2 = st.columns(2)
        c1.markdown("#### Benefits for Bihar Government\n" + "\n".join(f"- {x}" for x in ctx.get("benefits_bihar_govt", [])))
        c2.markdown("#### Benefits for People of Bihar\n" + "\n".join(f"- {x}" for x in ctx.get("benefits_people_of_bihar", [])))

        if ctx.get("pr_takeaways"):
            st.markdown("#### PR Takeaways")
            for p in ctx["pr_takeaways"]:
                st.markdown(f"- {p}")

    with tab2:
        if not articles:
            st.warning("No matching Wikipedia articles were resolved for this context.")
        for art in articles:
            with st.container(border=True):
                lang_tag = "EN Wikipedia" if art["lang"] == "en" else "HI Wikipedia"
                st.markdown(f"#### [{art['title']}]({art['url']})  `{lang_tag}` — {len(art.get('images', []))} images")
                if art.get("why_relevant"):
                    st.caption(f"Why selected: {art['why_relevant']}")
                if art.get("summary"):
                    st.write(art["summary"])

    with tab3:
        if total_images == 0:
            st.info("None of the matched Wikipedia articles contain any images.")
        else:
            st.caption("Click any Wikipedia article below to expand all images present in that article.")
            for idx, art in enumerate(articles):
                imgs = art.get("images", [])
                if not imgs:
                    continue
                lang_tag = "EN" if art["lang"] == "en" else "HI"
                with st.expander(f"{art['title']} [{lang_tag}] — {len(imgs)} images", expanded=(idx == 0)):
                    st.markdown(f"[Open Wikipedia Article]({art['url']})")
                    cols = st.columns(4)
                    for i, img in enumerate(imgs):
                        with cols[i % 4]:
                            try:
                                st.image(img["thumb_url"], use_container_width=True)
                            except Exception:
                                st.caption("Preview unavailable — use download link below")
                            dims = f"{img['width']}×{img['height']} px" if img.get("width") else ""
                            st.caption(f"{img['title']} ({dims})")
                            st.markdown(f"[Download Original]({img['full_url']}) | [File Page]({img['desc_url']})")

    with tab4:
        st.markdown("### Videos on Matched Wikipedia Pages")
        if wiki_videos:
            for v in wiki_videos:
                with st.container(border=True):
                    st.markdown(f"**{v['title']}** — from [{v['article_title']}]({v['article_url']})")
                    st.caption(f"Resolution: {v['resolution']} | Size: {v['size_mb']} MB | Type: {v['mime']}")
                    st.video(v["url"])
                    st.markdown(f"[Download Original Video]({v['url']}) | [File Info]({v['desc_url']})")
        else:
            st.info("None of the matched Wikipedia articles currently embed a video file.")

        st.markdown("### Audio Files on Matched Wikipedia Pages")
        if wiki_audios:
            for a in wiki_audios:
                with st.container(border=True):
                    st.markdown(f"**{a['title']}** — from [{a['article_title']}]({a['article_url']})")
                    st.caption(f"Size: {a['size_mb']} MB | Type: {a['mime']}")
                    st.audio(a["url"])
                    st.markdown(f"[Download Original Audio]({a['url']}) | [File Info]({a['desc_url']})")
        else:
            st.info("None of the matched Wikipedia articles currently embed an audio file.")

    with tab5:
        st.markdown("### Related Social Media Video Links (Video-Only)")

        # Display extracted Context Categories cleanly
        if buckets:
            bcols = st.columns(4)
            for idx, cat in enumerate(CATEGORIES_ORDER):
                lbl = buckets.get(cat, {}).get("label", "-")
                bcols[idx].info(f"**{cat}:**\n{lbl}")

        # Quick counts per platform
        p_counts = {p: sum(1 for v in social_videos if v["platform"] == p) for p in PLATFORMS_ORDER}
        mcols = st.columns(5)
        for idx, p in enumerate(PLATFORMS_ORDER):
            mcols[idx].metric(p, p_counts[p])

        view_col, filter_col = st.columns([1.2, 1.8])
        with view_col:
            group_mode = st.radio(
                "Group Video Links By:",
                ["Platform -> Topic / Subject / Place / People", "Topic / Subject / Place / People -> Platform"],
                horizontal=False,
            )
        with filter_col:
            selected_cats = st.multiselect(
                "Filter Categories:",
                CATEGORIES_ORDER,
                default=CATEGORIES_ORDER,
            )

        filtered_social = [v for v in social_videos if v["category"] in selected_cats]

        if not filtered_social:
            st.info("No verified video links matched the selected filter.")
        elif group_mode.startswith("Platform"):
            for plat in PLATFORMS_ORDER:
                plat_items = [v for v in filtered_social if v["platform"] == plat]
                if not plat_items:
                    continue
                with st.expander(f"{plat} — {len(plat_items)} video links", expanded=True):
                    for cat in CATEGORIES_ORDER:
                        cat_items = [v for v in plat_items if v["category"] == cat]
                        if not cat_items:
                            continue
                        cat_lbl = buckets.get(cat, {}).get("label", cat)
                        st.markdown(f"#### {cat}: {cat_lbl} ({len(cat_items)})")
                        for item in cat_items:
                            meta_txt = f"  `{item['meta']}`" if item.get("meta") else ""
                            st.markdown(f"- **[{item['title']}]({item['url']})**{meta_txt}\n  {item['url']}")
                    with st.popover(f"Copy all {plat} video links"):
                        st.code("\n".join(v["url"] for v in plat_items), language=None)
        else:
            for cat in CATEGORIES_ORDER:
                cat_items = [v for v in filtered_social if v["category"] == cat]
                if not cat_items:
                    continue
                cat_lbl = buckets.get(cat, {}).get("label", cat)
                with st.expander(f"{cat}: {cat_lbl} — {len(cat_items)} video links", expanded=True):
                    for plat in PLATFORMS_ORDER:
                        plat_items = [v for v in cat_items if v["platform"] == plat]
                        if not plat_items:
                            continue
                        st.markdown(f"#### {plat} ({len(plat_items)})")
                        for item in plat_items:
                            meta_txt = f"  `{item['meta']}`" if item.get("meta") else ""
                            st.markdown(f"- **[{item['title']}]({item['url']})**{meta_txt}\n  {item['url']}")
                    with st.popover(f"Copy all {cat} video links"):
                        st.code("\n".join(v["url"] for v in cat_items), language=None)

        # Instant direct Reel/Video search shortcuts for brand-new events not yet indexed on Google/Bing
        topic_q = (buckets.get("Topic", {}).get("queries") or [analysis.get("headline", "")])[0]
        people_q = (buckets.get("People", {}).get("queries") or [topic_q])[0]
        with st.expander("Live Direct Video Search Shortcuts (Useful for Brand-New / Last-Hour Events)"):
            q_enc_t = quote_plus(topic_q)
            q_enc_p = quote_plus(people_q)
            st.markdown(
                f"- **Instagram Reels (Topic):** [Search Google for Instagram Reels on '{topic_q}'](https://www.google.com/search?q=site:instagram.com/reel+{q_enc_t})\n"
                f"- **Instagram Reels (People):** [Search Google for Instagram Reels on '{people_q}'](https://www.google.com/search?q=site:instagram.com/reel+{q_enc_p})\n"
                f"- **Facebook Reels & Videos (Topic):** [Search Facebook Videos for '{topic_q}'](https://www.facebook.com/watch/search/?q={q_enc_t})\n"
                f"- **Facebook Reels & Videos (People):** [Search Facebook Videos for '{people_q}'](https://www.facebook.com/watch/search/?q={q_enc_p})\n"
                f"- **X Video Tab (Topic):** [Search X Videos for '{topic_q}'](https://x.com/search?q={q_enc_t}&f=video)"
            )
