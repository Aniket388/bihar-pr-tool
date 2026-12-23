import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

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
    "User-Agent": "BiharPRWikiExtractor/3.4 (https://streamlit.app; contact@biharpr.local)"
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


# ---------- 2. STAGE 1: CONTEXT ANALYSIS + WIKIPEDIA & SOCIAL VIDEO QUERIES ----------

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

    social_query_field = """
  "social_video_queries": ["2 to 3 focused search queries (mix of exact person/event/place keywords) to find related video posts on YouTube, Instagram Reels, X, Facebook, and Threads covering the EXACT same topic or incident"]
"""

    if is_script:
        system_prompt = f"""
You are a Senior Video Researcher & Bihar Political/Governance PR Analyst.
Read the provided script, understand its complete context quickly and concisely, and:
1. Choose 5 to 6 REAL, specific Wikipedia articles matching the exact people, places, institutions, schemes, or events (plus up to 2 Hindi Wikipedia titles when relevant).
2. Generate 2 to 3 crisp search queries to find related social media VIDEO posts (YouTube, Instagram Reels, X videos, Facebook Reels/Videos, Threads videos) on the exact same topic/incident.

Output language for analysis fields: {output_lang} (keep `english_wikipedia_articles` in English).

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
{social_query_field}
}}
"""
    else:
        system_prompt = f"""
You are a Senior Video Researcher & Bihar Political/Governance PR Analyst.

YOUR JOB (STRICT ORDER):
1. TRANSCRIBE FIRST: Produce a clean verbatim transcript of everything spoken in the video/audio (original Hindi/Hinglish/English) plus note key on-screen text/banners.
2. UNDERSTAND CONTEXT: Break down what happened, why it happened, the need, and impacts on the Bihar Government (including CM Samrat Choudhary if relevant) and the people of Bihar.
3. CHOOSE EXACT WIKIPEDIA ARTICLES: Select 5 to 6 REAL, specific English Wikipedia article titles (plus up to 2 Hindi Wikipedia titles if relevant) matching the exact people, places, institutions, schemes, or events.
4. GENERATE SOCIAL VIDEO QUERIES: Provide 2 to 3 focused search queries to find related video posts on YouTube, Instagram Reels, X, Facebook, and Threads on the exact same event/context.

Output language for analysis fields: {output_lang} (keep `transcript` in original spoken language and `english_wikipedia_articles` in English).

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
{social_query_field}
}}
"""

    contents = []
    try:
        if input_mode == "YouTube Link":
            canonical_yt, video_id = normalize_youtube_url(url)
            contents.append(types.Part.from_uri(file_uri=canonical_yt, mime_type="video/mp4"))
            contents.append(
                f"Watch and listen to this full YouTube video ({canonical_yt}). "
                "Transcribe all spoken words accurately, understand the full context, pick the exact Wikipedia articles, "
                "and create search queries to find related social media video posts."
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
            prompt_text = f"X Post by {x_data['author']}:\n{x_data['text']}\n\nTranscribe any attached video/audio, read any attached image text, understand full context, choose exact Wikipedia articles, and suggest social video search queries."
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
            contents.append("Transcribe this entire video/audio file accurately first, understand its full context, select exact Wikipedia articles, and generate social media video search queries.")

        else:
            contents.append(f"Analyze this script, choose exact matching Wikipedia articles, and generate social video search queries:\n\n{script_text}")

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


# ---------- 4. STAGE 2B: SOCIAL MEDIA VIDEO-ONLY LINKS (CATEGORIZED BY PLATFORM) ----------

def canonical_youtube_key(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not any(d in host for d in ("youtube.com", "youtu.be")):
        return None
    vid = ""
    is_short = False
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


def canonical_instagram_video_key(url: str) -> tuple[str, str] | None:
    m = re.search(r"instagram\.com/(?:[^/]+/)?(reel|reels|tv)/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if not m:
        return None
    kind = "reel" if m.group(1).lower() in ("reel", "reels") else "tv"
    code = m.group(2)
    return code, f"https://www.instagram.com/{kind}/{code}/"


def canonical_facebook_video_key(url: str) -> tuple[str, str] | None:
    low = url.lower()
    if "fb.watch/" in low:
        m = re.search(r"fb\.watch/([A-Za-z0-9_-]+)", url)
        if m:
            return m.group(1), f"https://fb.watch/{m.group(1)}/"
    if "facebook.com" not in low:
        return None
    m_reel = re.search(r"facebook\.com/reel/(\d+)", url)
    if m_reel:
        return f"reel_{m_reel.group(1)}", f"https://www.facebook.com/reel/{m_reel.group(1)}/"
    m_vid = re.search(r"facebook\.com/[^/]+/videos/(\d+)", url)
    if m_vid:
        return f"vid_{m_vid.group(1)}", f"https://www.facebook.com/watch/?v={m_vid.group(1)}"
    if "/watch" in low:
        vid = parse_qs(urlparse(url).query).get("v", [""])[0]
        if vid:
            return f"watch_{vid}", f"https://www.facebook.com/watch/?v={vid}"
    return None


def verify_x_video_post(url: str, fallback_title: str = "") -> dict | None:
    """Checks candidate X post via FxTwitter — returns item ONLY if the post actually contains a video."""
    m = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", url)
    if not m:
        return None
    user, tweet_id = m.group(1), m.group(2)
    try:
        r = requests.get(f"https://api.fxtwitter.com/{user}/status/{tweet_id}", headers=WIKI_HEADERS, timeout=6)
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
            "id": tweet_id,
            "title": title,
            "url": f"https://x.com/{handle}/status/{tweet_id}",
            "meta": meta,
        }
    except Exception:
        return None


def verify_threads_video_post(url: str, fallback_title: str = "") -> dict | None:
    """Returns Threads link ONLY if the public page actually embeds a video."""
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
            "id": code,
            "title": fallback_title or f"Threads Video by @{handle}",
            "url": f"https://www.threads.net/@{handle}/post/{code}",
            "meta": f"@{handle} • Verified Video",
        }
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def gather_social_media_videos(queries_tuple: tuple[str, ...], exclude_url: str = "") -> dict[str, list[dict]]:
    """Finds related social media VIDEO-ONLY links categorized strictly by platform name."""
    categorized = {
        "YouTube": [],
        "Instagram (Reels & Videos)": [],
        "X (Twitter) Videos": [],
        "Facebook (Reels & Videos)": [],
        "Threads Videos": [],
    }
    if not DDGS or not queries_tuple:
        return categorized

    primary_q = queries_tuple[0]
    secondary_q = queries_tuple[1] if len(queries_tuple) > 1 else primary_q
    exclude_norm = exclude_url.strip().rstrip("/").lower()

    seen_yt, seen_ig, seen_fb = set(), set(), set()
    x_candidates, threads_candidates = {}, {}

    def run_ddgs_videos(q: str, max_res: int = 12):
        try:
            return DDGS(timeout=6).videos(q, max_results=max_res) or []
        except Exception:
            return []

    def run_ddgs_text(q: str, max_res: int = 8):
        try:
            return DDGS(timeout=6).text(q, max_results=max_res) or []
        except Exception:
            return []

    # Execute all platform searches in parallel
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_vid_1 = pool.submit(run_ddgs_videos, primary_q, 14)
        f_vid_2 = pool.submit(run_ddgs_videos, secondary_q, 10) if secondary_q != primary_q else None
        f_yt = pool.submit(run_ddgs_text, f"site:youtube.com/watch OR site:youtube.com/shorts {primary_q}", 8)
        f_ig = pool.submit(run_ddgs_text, f"site:instagram.com/reel {primary_q}", 8)
        f_fb = pool.submit(run_ddgs_text, f"(site:facebook.com/reel OR site:facebook.com/watch) {primary_q}", 8)
        f_x = pool.submit(run_ddgs_text, f"site:x.com/status OR site:x.com {primary_q} video", 10)
        f_th = pool.submit(run_ddgs_text, f"site:threads.net {primary_q} video", 5)

        video_hits = f_vid_1.result() + (f_vid_2.result() if f_vid_2 else [])
        yt_hits = f_yt.result()
        ig_hits = f_ig.result()
        fb_hits = f_fb.result()
        x_hits = f_x.result()
        th_hits = f_th.result()

    # 1. Process general video metasearch results into their exact platforms
    for hit in video_hits:
        link = hit.get("content") or ""
        title = (hit.get("title") or "").strip()
        dur = hit.get("duration") or ""
        pub = hit.get("publisher") or ""
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue

        yt = canonical_youtube_key(link)
        if yt and yt[0] not in seen_yt:
            seen_yt.add(yt[0])
            kind = "Short" if "/shorts/" in yt[1] else "Video"
            meta = " • ".join(p for p in (kind, dur, pub) if p)
            categorized["YouTube"].append({"title": title or "YouTube Video", "url": yt[1], "meta": meta})
            continue

        ig = canonical_instagram_video_key(link)
        if ig and ig[0] not in seen_ig:
            seen_ig.add(ig[0])
            categorized["Instagram (Reels & Videos)"].append({"title": title or "Instagram Reel", "url": ig[1], "meta": dur or "Reel"})
            continue

        fb = canonical_facebook_video_key(link)
        if fb and fb[0] not in seen_fb:
            seen_fb.add(fb[0])
            categorized["Facebook (Reels & Videos)"].append({"title": title or "Facebook Video", "url": fb[1], "meta": dur or "Video"})
            continue

        m_x = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", link)
        if m_x and m_x.group(2) not in x_candidates:
            x_candidates[m_x.group(2)] = (link, title)

    # 2. Process targeted platform searches
    for hit in yt_hits:
        link, title = hit.get("href", ""), (hit.get("title") or "").strip()
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        yt = canonical_youtube_key(link)
        if yt and yt[0] not in seen_yt:
            seen_yt.add(yt[0])
            kind = "Short" if "/shorts/" in yt[1] else "Video"
            categorized["YouTube"].append({"title": title or "YouTube Video", "url": yt[1], "meta": kind})

    for hit in ig_hits:
        link, title = hit.get("href", ""), (hit.get("title") or "").strip()
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        ig = canonical_instagram_video_key(link)
        if ig and ig[0] not in seen_ig:
            seen_ig.add(ig[0])
            categorized["Instagram (Reels & Videos)"].append({"title": title or "Instagram Reel", "url": ig[1], "meta": "Reel"})

    for hit in fb_hits:
        link, title = hit.get("href", ""), (hit.get("title") or "").strip()
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        fb = canonical_facebook_video_key(link)
        if fb and fb[0] not in seen_fb:
            seen_fb.add(fb[0])
            kind = "Reel" if "/reel/" in fb[1] else "Video"
            categorized["Facebook (Reels & Videos)"].append({"title": title or "Facebook Video", "url": fb[1], "meta": kind})

    for hit in x_hits:
        link, title = hit.get("href", ""), (hit.get("title") or "").strip()
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        m_x = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", link)
        if m_x and m_x.group(2) not in x_candidates:
            x_candidates[m_x.group(2)] = (link, title)

    for hit in th_hits:
        link, title = hit.get("href", ""), (hit.get("title") or "").strip()
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        m_th = re.search(r"threads\.(?:net|com)/@?([^/]+)/post/([A-Za-z0-9_-]+)", link)
        if m_th and m_th.group(2) not in threads_candidates:
            threads_candidates[m_th.group(2)] = (link, title)

    # 3. Verify X and Threads candidates in parallel so ONLY true video posts are kept
    with ThreadPoolExecutor(max_workers=8) as pool:
        x_futs = [pool.submit(verify_x_video_post, lnk, ttl) for lnk, ttl in list(x_candidates.values())[:8]]
        th_futs = [pool.submit(verify_threads_video_post, lnk, ttl) for lnk, ttl in list(threads_candidates.values())[:4]]

        seen_x = set()
        for fut in x_futs:
            item = fut.result()
            if item and item["id"] not in seen_x and item["url"].rstrip("/").lower() != exclude_norm:
                seen_x.add(item["id"])
                categorized["X (Twitter) Videos"].append(item)

        seen_th = set()
        for fut in th_futs:
            item = fut.result()
            if item and item["id"] not in seen_th and item["url"].rstrip("/").lower() != exclude_norm:
                seen_th.add(item["id"])
                categorized["Threads Videos"].append(item)

    # Cap neatly per platform
    for k in categorized:
        categorized[k] = categorized[k][:10]

    return categorized


# ---------- 5. CLEAN STREAMLIT INTERFACE ----------

st.title("Video Context, Wikipedia Media & Social Video Finder")
st.caption("1) Transcribe & understand context -> 2) Extract EVERY image/video/audio from matched Wikipedia pages -> 3) List related social media VIDEO links by platform.")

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
    with st.spinner("Step 1/2: Understanding context and selecting Wikipedia articles & social search terms..."):
        try:
            analysis, used_model = transcribe_and_analyze_context(
                api_key, model_id, input_mode, url.strip(), script_text.strip(), uploaded_file, output_lang
            )
        except Exception as e:
            st.error(f"Transcription / Analysis error: {e}")
            st.stop()
    ai_seconds = round(time.perf_counter() - t0, 1)

    social_queries = tuple(
        q.strip() for q in (analysis.get("social_video_queries") or [analysis.get("headline", "")]) if q and q.strip()
    )[:3]

    t1 = time.perf_counter()
    with st.spinner("Step 2/2: Extracting all Wikipedia media & finding related social media videos in parallel..."):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_wiki = pool.submit(gather_wikipedia_only_assets, analysis)
            f_social = pool.submit(gather_social_media_videos, social_queries, url.strip())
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
        "social_queries": social_queries,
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
    social_videos = res.get("social_videos", {})

    total_images = sum(len(art.get("images", [])) for art in articles)
    total_social_videos = sum(len(v) for v in social_videos.values())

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
        st.markdown("### Related Social Media Video Links (Video-Only, Categorized by Platform)")
        if res.get("social_queries"):
            st.caption("Matched using context queries: " + " | ".join(f"`{q}`" for q in res["social_queries"]))

        if total_social_videos == 0:
            st.info("No verified social media video links were returned for this query right now. Try again in a few seconds if search backends briefly rate-limited.")
        else:
            for platform_name, items in social_videos.items():
                if not items:
                    continue
                with st.expander(f"{platform_name} — {len(items)} video links", expanded=True):
                    for item in items:
                        meta_txt = f"  `{item['meta']}`" if item.get("meta") else ""
                        st.markdown(f"- **[{item['title']}]({item['url']})**{meta_txt}\n  {item['url']}")
                    with st.popover("Copy all raw links for this platform"):
                        st.code("\n".join(item["url"] for item in items), language=None)
