import json
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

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

st.set_page_config(page_title="Bihar PR Agency Studio", layout="wide")

WIKI_HEADERS = {
    "User-Agent": "BiharPRAgencyStudio/5.0 (https://streamlit.app; contact@biharpr.local)"
}
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept-Language": "en-IN,en;q=0.9,hi;q=0.8",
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
    "Reddit",
    "X (Twitter)",
    "Threads",
    "Other Platforms",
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
    raise RuntimeError(f"All Gemini models are temporarily busy. Wait 20 seconds and retry. Last error: {last_error}")


# ---------- 1. AUTO-DETECT UNIVERSAL INPUT (ANY LINK OR SCRIPT) ----------

def detect_input(raw_text: str) -> tuple[str, str]:
    text = (raw_text or "").strip()
    if not text:
        return "empty", ""
    # Check if input is primarily a single URL
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first = lines[0]
    if len(lines) == 1 and re.match(r"^https?://\S+$", first, re.IGNORECASE):
        host = urlparse(first).netloc.lower()
        if any(d in host for d in ("youtube.com", "youtu.be")):
            return "youtube", first
        if any(d in host for d in ("x.com", "twitter.com", "fxtwitter.com", "vxtwitter.com")):
            return "x", first
        if "instagram.com" in host:
            return "instagram", first
        if any(d in host for d in ("facebook.com", "fb.watch", "fb.com")):
            return "facebook", first
        if "threads.net" in host or "threads.com" in host:
            return "threads", first
        return "web", first
    return "script", text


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
        return " ".join(getattr(item, "text", item["text"] if isinstance(item, dict) else "") for item in fetched)
    except Exception:
        return ""


def extract_x_post(url: str) -> dict:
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

    video_urls, photo_urls = [], []
    for v in media.get("videos") or []:
        if v.get("url"):
            video_urls.append(v["url"])
        if v.get("thumbnail_url"):
            photo_urls.append(v["thumbnail_url"])
    for p in media.get("photos") or []:
        if p.get("url"):
            photo_urls.append(p["url"])

    quote_text = ""
    if tweet.get("quote"):
        q = tweet["quote"]
        quote_text = f"\n\n[Quoted Post by @{q.get('author', {}).get('screen_name', '')}]: {q.get('text', '')}"
        for v in (q.get("media") or {}).get("videos") or []:
            if v.get("url"):
                video_urls.append(v["url"])
        for p in (q.get("media") or {}).get("photos") or []:
            if p.get("url"):
                photo_urls.append(p["url"])

    full_text = (tweet.get("text") or "") + quote_text
    return {
        "platform": "X (Twitter)",
        "author": f"{tweet.get('author', {}).get('name', '')} (@{tweet.get('author', {}).get('screen_name', '')})",
        "text": full_text,
        "metrics": {
            "likes": tweet.get("likes", 0),
            "reposts": tweet.get("retweets", tweet.get("reposts", 0)),
            "replies": tweet.get("replies", 0),
            "views": tweet.get("views", "N/A"),
        },
        "video_urls": list(dict.fromkeys(video_urls))[:2],
        "photo_urls": list(dict.fromkeys(photo_urls))[:6],
        "source_links": list(dict.fromkeys([url] + re.findall(r"https?://[^\s<>\"']+", full_text)))[:10],
    }


def extract_social_or_web_post(url: str, platform_label: str) -> dict:
    """Extracts text, caption, images, and direct video URL from Instagram, Facebook, Threads, or Web links."""
    title, desc, body, author = "", "", "", urlparse(url).netloc
    video_urls, photo_urls = [], []

    # 1. Try yt-dlp metadata extraction first (works on many public Reels/FB/IG/Web videos)
    if yt_dlp:
        try:
            opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info:
                    title = info.get("title") or ""
                    desc = info.get("description") or ""
                    author = info.get("uploader") or info.get("channel") or author
                    if info.get("thumbnail"):
                        photo_urls.append(info["thumbnail"])
                    # Grab smallest mp4 with audio (<20MB ideally) for fast transcription
                    for f in reversed(info.get("formats") or []):
                        if f.get("url") and f.get("ext") == "mp4" and (f.get("acodec") or "none") != "none":
                            video_urls.append(f["url"])
                            break
        except Exception:
            pass

    # 2. Parse HTML OpenGraph tags & body text
    try:
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=10)
        if r.ok:
            soup = BeautifulSoup(r.text, "html.parser")

            def meta(prop):
                tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
                return tag.get("content", "").strip() if tag else ""

            title = title or meta("og:title") or (soup.title.string.strip() if soup.title and soup.title.string else "")
            desc = desc or meta("og:description") or meta("description")
            for p in ("og:image", "twitter:image"):
                im = meta(p)
                if im:
                    photo_urls.append(urljoin(url, im))
            for p in ("og:video", "og:video:secure_url"):
                v = meta(p)
                if v and v.startswith("http"):
                    video_urls.append(v)
            paras = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 40]
            body = "\n".join(paras[:15])[:5000]
    except Exception:
        pass

    return {
        "platform": platform_label,
        "author": author,
        "text": "\n\n".join(x for x in (title, desc, body) if x).strip(),
        "metrics": {},
        "video_urls": list(dict.fromkeys(video_urls))[:2],
        "photo_urls": list(dict.fromkeys(photo_urls))[:6],
        "source_links": [url],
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


# ---------- 2. STAGE 1: COMPLETE BIHAR PR AGENCY ANALYSIS (SINGLE GEMINI CALL) ----------

def analyze_for_bihar_pr_agency(
    api_key: str,
    model_id: str,
    input_kind: str,
    raw_input: str,
    uploaded_files: list,
    output_lang: str,
) -> tuple[dict, dict, str]:
    client = genai.Client(api_key=api_key)
    remote_files_to_clean = []

    source_data = {
        "platform": "Script / Manual Upload",
        "author": "PR Desk",
        "text": raw_input if input_kind == "script" else "",
        "metrics": {},
        "video_urls": [],
        "photo_urls": [],
        "source_links": [],
    }

    is_script_only = input_kind == "script" and not uploaded_files

    transcript_field = (
        ""
        if is_script_only
        else '  "transcript": "Full verbatim spoken transcript of the video/audio in original language (Hindi/Hinglish/English) with rough timestamps like [00:00]",\n'
    )

    system_prompt = f"""
You are the Chief Strategy Director & Lead Video Producer for a top Political & Governance PR Agency in Patna, Bihar, focused on positioning Bihar development and Bihar Chief Minister Samrat Choudhary (Bihar's 24th CM and first BJP CM, sworn in April 2026) positively for Bihar audiences.

YOUR MISSION:
1. Analyze EVERY detail of the input: spoken words (video/audio), EVERY piece of text inside images/banners/thumbnails (Hindi Devanagari + English OCR), captions, and context.
2. Give the PR agency EVERYTHING they need to produce a high-impact Bihar video/reel immediately:
   - Exact Topic, What Happened, Why It Happened, and The Need
   - 5 scroll-stopping Viral Hooks (Hindi/Hinglish + English)
   - Ready-to-paste Video Title, Description, Instagram/FB Caption, X Post, and Hashtags
   - Concrete Benefits for Bihar & the People of Bihar (districts, youth, farmers, women, economy, infrastructure)
   - Dedicated CM Samrat Choudhary Positive Positioning Playbook (how to portray the CM positively—decisive leadership, Bihar-first vision, NDA coordination, visual/editing tips, talking points, and calm fact-based counters to likely opposition critiques)
   - Tight Scene-by-Scene Editing Blueprint
   - 5 to 6 exact English Wikipedia articles (+ up to 2 Hindi Wikipedia articles) to pull high-res photos/media
   - Categorized short search queries (2-4 words each) for Topic, Subject, Place, and People to find related social media videos.

Output language for PR copy/analysis: {output_lang} (keep Wikipedia English titles and search queries in concise English/Hinglish). Never invent budget figures not present in the source; flag unverified stats as "Verify with IPRD Bihar".

Return ONLY valid JSON with this exact schema:
{{
  "topic": "Clear, sharp topic title",
{transcript_field}  "ocr_and_visual_text": ["Every exact Hindi/English text line read from attached images, banners, circulars, or video screens + key visual details"],
  "research_breakdown": {{
    "what_happened": "Factual breakdown with exact dates, people, places, and announcements",
    "why_it_happened": "Political, policy, or social trigger behind this event",
    "the_need": "The specific gap or problem in Bihar that makes this important right now",
    "key_facts_and_entities": ["Key leaders, departments, schemes, districts, numbers"]
  }},
  "benefits_for_bihar": [
    "Concrete benefit for Bihar's economy, districts, youth, women, farmers, or daily citizen life"
  ],
  "cm_samrat_choudhary_pr_playbook": {{
    "positive_portrayal_angle": "Core leadership narrative to position CM Samrat Choudhary positively on this topic",
    "key_talking_points": ["4 crisp pro-Bihar, pro-governance talking points linking this directly to CM Samrat Choudhary's leadership"],
    "visual_and_editing_cues": ["How the video editor should frame CM Samrat Choudhary (shots, pacing, tone, music mood, graphics)"],
    "critique_counters": [
      {{"critique": "Likely opposition or public criticism", "counter": "Sharp, factual, positive PR response"}}
    ]
  }},
  "video_production_pack": {{
    "viral_hooks": [
      {{"style": "e.g. Curiosity / Pride / Breaking / Question / Data Hook", "hook_text": "Exact first 3-second spoken/on-screen hook"}}
    ],
    "youtube_title": "High-CTR YouTube / Reel title",
    "video_description": "Ready-to-paste YouTube & Facebook video description with context and CTA",
    "insta_fb_caption": "Punchy ready-to-paste Instagram/Facebook Reel caption",
    "x_thread_post": "Ready-to-post X update",
    "hashtags": ["#Bihar", "#SamratChoudhary", "...6-8 targeted Bihar hashtags"],
    "scene_plan": [
      {{"beat": "0:00-0:05 Hook", "voiceover_idea": "What to say", "visual_to_show": "What photo/clip to show"}}
    ]
  }},
  "english_wikipedia_articles": [
    {{"title": "Exact English Wikipedia Article Title", "why_relevant": "Short 1-line reason"}}
  ],
  "hindi_wikipedia_articles": [
    {{"title": "Exact Hindi Wikipedia Article Title in Devanagari", "why_relevant": "Short 1-line reason"}}
  ],
  "social_search_buckets": {{
    "Topic": {{"label": "Exact event/scheme name", "queries": ["2 SHORT 2-4 word search queries"]}},
    "Subject": {{"label": "Broader subject/theme", "queries": ["2 SHORT 2-4 word search queries"]}},
    "Place": {{"label": "Exact city/state/venue", "queries": ["1-2 SHORT 2-3 word search queries"]}},
    "People": {{"label": "Key leaders/people", "queries": ["2 SHORT 2-3 word search queries"]}}
  }}
}}
"""

    contents = []
    use_url_context_tool = False

    try:
        # Handle Link Input
        if input_kind == "youtube":
            canonical_yt, video_id = normalize_youtube_url(raw_input)
            source_data["platform"] = "YouTube"
            source_data["source_links"] = [canonical_yt]
            source_data["photo_urls"] = [f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"]

            contents.append(types.Part.from_uri(file_uri=canonical_yt, mime_type="video/mp4"))
            contents.append(
                f"Watch and listen to this complete YouTube video ({canonical_yt}). Transcribe spoken speech, read on-screen text, "
                "and produce the complete Bihar PR Agency Video Production Kit."
            )

        elif input_kind == "x":
            source_data = extract_x_post(raw_input)
            if source_data["video_urls"]:
                try:
                    vr = requests.get(source_data["video_urls"][0], headers=WIKI_HEADERS, timeout=25)
                    if vr.ok and len(vr.content) > 10000:
                        part, remote_name = upload_media_bytes_to_gemini(client, vr.content, "video/mp4", ".mp4")
                        contents.append(part)
                        if remote_name:
                            remote_files_to_clean.append(remote_name)
                except Exception:
                    pass
            for p_url in source_data["photo_urls"][:4]:
                try:
                    ir = requests.get(p_url, headers=WIKI_HEADERS, timeout=10)
                    if ir.ok and ir.headers.get("content-type", "").startswith("image/"):
                        contents.append(types.Part.from_bytes(data=ir.content, mime_type=ir.headers["content-type"].split(";")[0]))
                except Exception:
                    pass
            contents.append(
                f"X Post by {source_data['author']} (Metrics: {json.dumps(source_data['metrics'])}):\n"
                f"{source_data['text']}\n\nTranscribe attached video, OCR all images, and build the complete Bihar PR Agency Kit."
            )

        elif input_kind in ("instagram", "facebook", "threads", "web"):
            label_map = {"instagram": "Instagram", "facebook": "Facebook", "threads": "Meta Threads", "web": "Web Page"}
            source_data = extract_social_or_web_post(raw_input, label_map[input_kind])

            if source_data["video_urls"]:
                try:
                    vr = requests.get(source_data["video_urls"][0], headers=BROWSER_HEADERS, timeout=20)
                    if vr.ok and len(vr.content) > 10000:
                        part, remote_name = upload_media_bytes_to_gemini(client, vr.content, "video/mp4", ".mp4")
                        contents.append(part)
                        if remote_name:
                            remote_files_to_clean.append(remote_name)
                except Exception:
                    pass

            for p_url in source_data["photo_urls"][:4]:
                try:
                    ir = requests.get(p_url, headers=BROWSER_HEADERS, timeout=10)
                    if ir.ok and ir.headers.get("content-type", "").startswith("image/"):
                        contents.append(types.Part.from_bytes(data=ir.content, mime_type=ir.headers["content-type"].split(";")[0]))
                except Exception:
                    pass

            if len(source_data["text"]) < 60 and not contents:
                use_url_context_tool = True

            contents.append(
                f"Source Platform: {source_data['platform']}\nURL: {raw_input}\nAuthor: {source_data['author']}\n"
                f"Extracted Post Content:\n{source_data['text'] or '[Page partially restricted — inspect URL context and any attached uploads]'}\n\n"
                "Analyze everything, transcribe any video/audio, OCR any images, and deliver the full Bihar PR Agency Kit."
            )

        elif input_kind == "script":
            contents.append(
                f"Analyze this script thoroughly and generate the complete Bihar PR Agency Video Production Kit:\n\n{raw_input}"
            )

        # Attach any user-uploaded video, audio, or screenshots (works alongside links or scripts!)
        for f in uploaded_files or []:
            fbytes = f.getvalue()
            mime = f.type or "application/octet-stream"
            ext = os.path.splitext(f.name)[1] or ".bin"
            if mime.startswith("image/"):
                contents.append(types.Part.from_bytes(data=fbytes, mime_type=mime))
            else:
                part, remote_name = upload_media_bytes_to_gemini(client, fbytes, mime, ext)
                contents.append(part)
                if remote_name:
                    remote_files_to_clean.append(remote_name)

        if not contents:
            raise ValueError("Please paste a link, paste a script, or upload a media file.")

        if use_url_context_tool:
            # Free URL Context tool (note: cannot pair with response_mime_type=application/json)
            cfg = types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[types.Tool(url_context=types.UrlContext())],
            )
        else:
            cfg = types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
            )

        try:
            resp, used_model = generate_with_fallback(client, model_id, contents, cfg)
        except Exception as first_err:
            # YouTube fallback to auto-captions if direct video preview fails on a video
            if input_kind == "youtube":
                canonical_yt, video_id = normalize_youtube_url(raw_input)
                captions = fetch_youtube_captions_fallback(video_id)
                if not captions:
                    raise first_err
                fallback_contents = [
                    f"YouTube URL: {canonical_yt}\n\nTranscript:\n{captions[:25000]}\n\nBuild the complete Bihar PR Agency Kit."
                ]
                resp, used_model = generate_with_fallback(
                    client, model_id, fallback_contents,
                    types.GenerateContentConfig(system_instruction=system_prompt, response_mime_type="application/json"),
                )
            else:
                raise first_err

        raw_out = resp.text.strip()
        # Extract JSON block cleanly even if url_context returned markdown fences
        m_json = re.search(r"\{.*\}", raw_out, re.DOTALL)
        parsed = json.loads(m_json.group(0) if m_json else raw_out)
        if is_script_only:
            parsed["transcript"] = raw_input
        return parsed, source_data, used_model
    finally:
        for rname in remote_files_to_clean:
            try:
                client.files.delete(name=rname)
            except Exception:
                pass


# ---------- 3. STAGE 2A: WIKIPEDIA MEDIA EXTRACTOR (EVERY IMAGE, VIDEO & AUDIO) ----------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_wikipedia_article(title: str, lang: str = "en") -> dict | None:
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    session = requests.Session()
    session.headers.update(WIKI_HEADERS)
    try:
        article = None
        for search_try in range(2):
            r = session.get(
                api_url,
                params={
                    "action": "query", "titles": title, "redirects": 1,
                    "prop": "extracts|info|pageimages", "exintro": 1, "explaintext": 1, "exsentences": 3,
                    "inprop": "url", "piprop": "original|thumbnail", "pithumbsize": 1000, "format": "json",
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
                    "action": "query", "titles": article["title"], "redirects": 1,
                    "generator": "images", "gimlimit": "max", "prop": "imageinfo",
                    "iiprop": "url|size|mime|mediatype", "iiurlwidth": 900, "format": "json",
                    **cont_params,
                },
                timeout=10,
            )
            if not r.ok:
                break
            data = r.json()
            for page in ((data.get("query") or {}).get("pages") or {}).values():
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
                        "title": file_title, "url": full_url, "desc_url": desc_url,
                        "article_title": article["title"], "article_url": article["url"],
                        "mime": mime, "resolution": f"{width}x{height}" if width else "Original",
                        "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else 0,
                    })
                elif mtype == "AUDIO" or mime.startswith("audio/") or full_url.lower().endswith((".ogg", ".oga", ".mp3", ".wav", ".flac")):
                    seen_urls.add(full_url)
                    audios.append({
                        "title": file_title, "url": full_url, "desc_url": desc_url,
                        "article_title": article["title"], "article_url": article["url"],
                        "mime": mime, "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else 0,
                    })
                elif mtype in ("BITMAP", "DRAWING") or mime.startswith("image/") or full_url.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg")):
                    seen_urls.add(full_url)
                    images.append({
                        "title": file_title, "thumb_url": info.get("thumburl") or full_url, "full_url": full_url,
                        "desc_url": desc_url, "article_title": article["title"], "article_url": article["url"],
                        "width": width, "height": height, "is_lead": False,
                    })
            if "continue" in data:
                cont_params = data["continue"]
            else:
                break

        images.sort(key=lambda x: (x["is_lead"], x["width"] * x["height"]), reverse=True)
        article["images"], article["videos"], article["audios"] = images, videos, audios
        return article
    except Exception:
        return None
    finally:
        session.close()


def gather_wikipedia_assets(analysis: dict) -> tuple[list[dict], list[dict], list[dict]]:
    jobs = [(it.get("title", ""), it.get("why_relevant", ""), "en") for it in (analysis.get("english_wikipedia_articles") or []) if it.get("title")]
    jobs += [(it.get("title", ""), it.get("why_relevant", ""), "hi") for it in (analysis.get("hindi_wikipedia_articles") or []) if it.get("title")]

    articles, all_videos, all_audios = [], [], []
    seen_art, seen_v, seen_a = set(), set(), set()

    def run_job(job):
        title, reason, lang = job
        art = fetch_single_wikipedia_article(title, lang)
        if art:
            art = dict(art)
            art["why_relevant"] = reason
        return art

    with ThreadPoolExecutor(max_workers=8) as pool:
        for art in pool.map(run_job, jobs):
            if not art:
                continue
            key = (art["lang"], art["title"].lower())
            if key in seen_art:
                continue
            seen_art.add(key)
            articles.append(art)
            for v in art.get("videos", []):
                if v["url"] not in seen_v:
                    seen_v.add(v["url"])
                    all_videos.append(v)
            for a in art.get("audios", []):
                if a["url"] not in seen_a:
                    seen_a.add(a["url"])
                    all_audios.append(a)
    return articles, all_videos, all_audios


# ---------- 4. STAGE 2B: ZERO-EXTRA-KEY SOCIAL VIDEO FINDER (GEMINI GROUNDING + DIRECT YOUTUBE/REDDIT + GENTLE SOCIAL) ----------

def canonical_youtube_key(url: str) -> tuple[str, str, str] | None:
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
    clean = f"https://www.youtube.com/shorts/{vid}" if is_short else f"https://www.youtube.com/watch?v={vid}"
    return vid, clean, f"https://img.youtube.com/vi/{vid}/hqdefault.jpg"


def canonical_instagram_video_key(url: str) -> tuple[str, str, str] | None:
    m = re.search(r"instagram\.com/(?:[A-Za-z0-9._]+/)?(reel|reels|tv)/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if not m:
        return None
    kind = "reel" if m.group(1).lower() in ("reel", "reels") else "tv"
    code = m.group(2)
    return code, f"https://www.instagram.com/{kind}/{code}/", ("Instagram Reel" if kind == "reel" else "Instagram Video")


def canonical_facebook_video_key(url: str) -> tuple[str, str, str] | None:
    low = url.lower()
    if "fb.watch/" in low:
        m = re.search(r"fb\.watch/([A-Za-z0-9_-]+)", url)
        if m:
            return f"fbw_{m.group(1)}", f"https://fb.watch/{m.group(1)}/", "Facebook Video"
    if "facebook.com" not in low:
        return None
    m_reel = re.search(r"facebook\.com/(?:reel|reels)/(\d+)", url, re.IGNORECASE)
    if m_reel:
        return f"reel_{m_reel.group(1)}", f"https://www.facebook.com/reel/{m_reel.group(1)}/", "Facebook Reel"
    m_sr = re.search(r"facebook\.com/share/r/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if m_sr:
        return f"sr_{m_sr.group(1)}", f"https://www.facebook.com/share/r/{m_sr.group(1)}/", "Facebook Reel"
    m_sv = re.search(r"facebook\.com/share/v/([A-Za-z0-9_-]+)", url, re.IGNORECASE)
    if m_sv:
        return f"sv_{m_sv.group(1)}", f"https://www.facebook.com/share/v/{m_sv.group(1)}/", "Facebook Video"
    m_vid = re.search(r"facebook\.com/.+?/videos/(?:[^/]+/)?(\d+)", url, re.IGNORECASE)
    if m_vid:
        return f"vid_{m_vid.group(1)}", f"https://www.facebook.com/watch/?v={m_vid.group(1)}", "Facebook Video"
    if "/watch" in low or "video.php" in low:
        vid = parse_qs(urlparse(url).query).get("v", [""])[0]
        if vid and vid.isdigit():
            return f"w_{vid}", f"https://www.facebook.com/watch/?v={vid}", "Facebook Video"
    return None


def resolve_redirect_url(uri: str) -> str:
    """Resolves Gemini vertexaisearch grounding redirect URLs to the real destination URL without downloading the page."""
    if "vertexaisearch.cloud.google.com" not in uri:
        return uri
    try:
        r = requests.head(uri, headers=BROWSER_HEADERS, allow_redirects=False, timeout=5)
        loc = r.headers.get("Location")
        if loc:
            return loc
        r2 = requests.get(uri, headers=BROWSER_HEADERS, allow_redirects=False, stream=True, timeout=5)
        return r2.headers.get("Location") or uri
    except Exception:
        return uri


def search_youtube_direct_keyless(query: str, max_results: int = 8) -> list[dict]:
    """Direct keyless YouTube search (parses ytInitialData JSON — fast & reliable on cloud IPs)."""
    found = []
    try:
        r = requests.get(
            "https://www.youtube.com/results",
            params={"search_query": query},
            headers=BROWSER_HEADERS,
            timeout=8,
        )
        if not r.ok:
            return []
        m = re.search(r"var ytInitialData\s*=\s*(\{.*?\});</script>", r.text)
        if not m:
            return []
        data = json.loads(m.group(1))
        sections = (
            data.get("contents", {})
            .get("twoColumnSearchResultsRenderer", {})
            .get("primaryContents", {})
            .get("sectionListRenderer", {})
            .get("contents", [])
        )
        for sec in sections:
            items = sec.get("itemSectionRenderer", {}).get("contents", [])
            for it in items:
                vr = it.get("videoRenderer")
                if not vr or not vr.get("videoId"):
                    continue
                vid = vr["videoId"]
                title_runs = (vr.get("title") or {}).get("runs") or []
                title = title_runs[0].get("text", "") if title_runs else ""
                ch_runs = (vr.get("ownerText") or {}).get("runs") or []
                channel = ch_runs[0].get("text", "") if ch_runs else ""
                dur = (vr.get("lengthText") or {}).get("simpleText", "")
                pub = (vr.get("publishedTimeText") or {}).get("simpleText", "")
                views = (vr.get("shortViewCountText") or {}).get("simpleText", "")
                found.append({
                    "link": f"https://www.youtube.com/watch?v={vid}",
                    "title": title or "YouTube Video",
                    "meta": " • ".join(x for x in (dur, channel, views, pub) if x),
                    "thumb": f"https://img.youtube.com/vi/{vid}/hqdefault.jpg",
                })
                if len(found) >= max_results:
                    return found
    except Exception:
        pass
    return found


def search_reddit_videos_keyless(query: str, max_results: int = 6) -> list[dict]:
    """Direct keyless Reddit public search — keeps ONLY confirmed video posts."""
    found = []
    try:
        r = requests.get(
            "https://www.reddit.com/search.json",
            params={"q": query, "sort": "relevance", "limit": 25},
            headers=WIKI_HEADERS,
            timeout=7,
        )
        if not r.ok:
            return []
        for child in (r.json().get("data") or {}).get("children") or []:
            p = child.get("data") or {}
            domain = (p.get("domain") or "").lower()
            is_vid = bool(
                p.get("is_video")
                or p.get("post_hint") in ("hosted:video", "rich:video")
                or (p.get("media") or {}).get("reddit_video")
                or any(d in domain for d in ("v.redd.it", "youtube.com", "youtu.be", "streamable.com"))
            )
            if not is_vid:
                continue
            permalink = p.get("permalink")
            if not permalink:
                continue
            thumb = p.get("thumbnail") if str(p.get("thumbnail", "")).startswith("http") else ""
            sub = p.get("subreddit_name_prefixed") or "Reddit"
            found.append({
                "id": f"rd_{p.get('id', hash(permalink))}",
                "link": f"https://www.reddit.com{permalink}",
                "title": p.get("title") or "Reddit Video",
                "meta": f"{sub} • Verified Video",
                "thumb": thumb,
            })
            if len(found) >= max_results:
                break
    except Exception:
        pass
    return found


def search_via_gemini_grounding(api_key: str, buckets: dict) -> tuple[list[dict], bool]:
    """
    Uses ONLY the user's Gemini API key with built-in Google Search Grounding (free on eligible gemini-2.5-flash-lite keys).
    Returns real resolved URLs from Google Search across Instagram, Facebook, YouTube, Reddit, X, and Threads.
    """
    q_topic = (buckets["Topic"]["queries"] or [""])[0]
    q_people = (buckets["People"]["queries"] or [q_topic])[0]
    q_place = (buckets["Place"]["queries"] or [q_topic])[0]

    prompt = (
        f"Use Google Search to find real, recent video posts and reels about '{q_topic}' (also covering '{q_people}' and '{q_place}').\n"
        f"Specifically search across:\n"
        f"1) site:instagram.com/reel {q_topic}\n"
        f"2) site:facebook.com/reel {q_topic} OR site:facebook.com/watch {q_topic}\n"
        f"3) site:youtube.com {q_topic}\n"
        f"4) site:x.com {q_topic} video AND site:reddit.com {q_topic} video\n"
        "List the real titles and exact video URLs you found."
    )

    client = genai.Client(api_key=api_key)
    raw_candidates = []
    grounded_ok = False

    # Try gemini-2.5-flash-lite first (free Google Search Grounding on eligible keys), then 3.5-flash-lite (works if Tier 1)
    for g_model in ("gemini-2.5-flash-lite", "gemini-3.5-flash-lite"):
        try:
            resp = client.models.generate_content(
                model=g_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            grounded_ok = True
            # 1. Extract URLs from official grounding_metadata.grounding_chunks
            cands = getattr(resp, "candidates", None) or []
            if cands:
                gm = getattr(cands[0], "grounding_metadata", None)
                chunks = getattr(gm, "grounding_chunks", None) or []
                for ch in chunks:
                    web = getattr(ch, "web", None)
                    if web and getattr(web, "uri", None):
                        raw_candidates.append((web.uri, getattr(web, "title", "") or ""))
            # 2. Also capture any direct URLs written in text
            for u in re.findall(r"https?://[^\s\)\]>\"']+", resp.text or ""):
                raw_candidates.append((u.rstrip(".,;)"), ""))
            break
        except Exception:
            continue

    if not raw_candidates:
        return [], grounded_ok

    # Resolve all vertexaisearch redirects in parallel
    resolved = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [(ttl, pool.submit(resolve_redirect_url, uri)) for uri, ttl in raw_candidates[:25]]
        for ttl, fut in futs:
            real_url = fut.result()
            if real_url and "vertexaisearch.cloud.google.com" not in real_url:
                resolved.append({"link": real_url, "title": ttl})
    return resolved, grounded_ok


def search_google_news_rss_keyless(query: str, max_results: int = 6) -> list[dict]:
    """100% free, zero-key, never-blocked India news feed for PR reference & fact links."""
    items = []
    try:
        r = requests.get(
            f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en",
            headers=BROWSER_HEADERS,
            timeout=7,
        )
        if not r.ok:
            return []
        root = ET.fromstring(r.content)
        for it in root.findall(".//item")[:max_results]:
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            src = (it.findtext("source") or "News").strip()
            if title and link:
                items.append({"title": title, "url": link, "source": src, "date": pub})
    except Exception:
        pass
    return items


def search_gentle_social_fallback(buckets: dict) -> list[dict]:
    """Gentle 4-query fallback (no burst!) so shared cloud IPs avoid immediate rate limits."""
    if not DDGS:
        return []
    q_topic = (buckets["Topic"]["queries"] or [""])[0]
    q_people = (buckets["People"]["queries"] or [q_topic])[0]
    queries = [
        ("Topic", f"site:instagram.com/reel {q_topic}"),
        ("People", f"site:instagram.com/reel {q_people}"),
        ("Topic", f"site:facebook.com/reel {q_topic}"),
        ("Topic", f"site:x.com {q_topic}"),
    ]
    hits = []
    for cat, q in queries:
        if not q.strip():
            continue
        try:
            res = DDGS(timeout=6).text(q, region="in-en", max_results=6) or []
            for h in res:
                if h.get("href"):
                    hits.append({"link": h["href"], "title": h.get("title", ""), "default_cat": cat})
            time.sleep(0.5)
        except Exception:
            continue
    return hits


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
        vid = videos[0] if videos else q_videos[0]
        handle = (tweet.get("author") or {}).get("screen_name") or user
        raw_text = re.sub(r"\s+", " ", (tweet.get("text") or fallback_title or "")).strip()
        title = (raw_text[:115] + "...") if len(raw_text) > 115 else (raw_text or f"X Video by @{handle}")
        dur = vid.get("duration")
        dur_str = f"{int(dur)}s" if isinstance(dur, (int, float)) and dur > 0 else "Video"
        views = tweet.get("views")
        meta = f"@{handle} • {dur_str}" + (f" • {views:,} views" if isinstance(views, int) else "")
        return {
            "id": f"x_{tweet_id}", "platform": "X (Twitter)",
            "category": category, "category_label": category_label,
            "title": title, "url": f"https://x.com/{handle}/status/{tweet_id}",
            "meta": meta, "thumb": vid.get("thumbnail_url") or "",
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
            "id": f"th_{code}", "platform": "Threads",
            "category": category, "category_label": category_label,
            "title": fallback_title or f"Threads Video by @{handle}",
            "url": f"https://www.threads.net/@{handle}/post/{code}",
            "meta": f"@{handle} • Verified Video", "thumb": "",
        }
    except Exception:
        return None


def normalize_buckets(analysis: dict) -> dict[str, dict]:
    raw = analysis.get("social_search_buckets") or {}
    fallback_q = (analysis.get("topic") or "")[:50]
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


def assign_best_category(title: str, default_cat: str, buckets: dict) -> tuple[str, str]:
    t_low = title.lower()
    scores = {}
    for cat in CATEGORIES_ORDER:
        words = [w for w in re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", buckets[cat]["label"].lower()) if len(w) > 2]
        scores[cat] = sum(1 for w in words if w in t_low)
    best_cat = max(CATEGORIES_ORDER, key=lambda c: (scores[c], c == default_cat))
    if scores[best_cat] == 0:
        best_cat = default_cat
    return best_cat, buckets[best_cat]["label"]


@st.cache_data(ttl=3600, show_spinner=False)
def gather_all_social_videos_zero_extra_keys(buckets_json: str, exclude_url: str, api_key: str) -> tuple[list[dict], list[dict], str]:
    """Runs 100% with ONLY the user's Gemini API key + keyless native endpoints."""
    buckets = json.loads(buckets_json)
    exclude_norm = exclude_url.strip().rstrip("/").lower()

    q_topic = (buckets["Topic"]["queries"] or [""])[0]
    q_subject = (buckets["Subject"]["queries"] or [q_topic])[0]
    q_place = (buckets["Place"]["queries"] or [q_topic])[0]
    q_people = (buckets["People"]["queries"] or [q_topic])[0]

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_ground = pool.submit(search_via_gemini_grounding, api_key, buckets)
        f_yt_t = pool.submit(search_youtube_direct_keyless, q_topic, 8)
        f_yt_p = pool.submit(search_youtube_direct_keyless, f"{q_people} {q_place}".strip(), 6)
        f_rd = pool.submit(search_reddit_videos_keyless, q_topic, 6)
        f_news = pool.submit(search_google_news_rss_keyless, q_topic, 6)
        f_ddgs = pool.submit(search_gentle_social_fallback, buckets)

        grounded_hits, grounded_ok = f_ground.result()
        yt_topic_hits = f_yt_t.result()
        yt_people_hits = f_yt_p.result()
        reddit_hits = f_rd.result()
        news_items = f_news.result()
        ddgs_hits = f_ddgs.result()

    results_by_id = {}
    x_candidates, th_candidates = {}, {}

    def add_item(item: dict):
        if item["url"].rstrip("/").lower() == exclude_norm:
            return
        if item["id"] not in results_by_id:
            results_by_id[item["id"]] = item

    # 1. Add Direct Keyless YouTube Results
    for default_cat, batch in (("Topic", yt_topic_hits), ("People", yt_people_hits)):
        for hit in batch:
            yt = canonical_youtube_key(hit["link"])
            if not yt:
                continue
            cat, lbl = assign_best_category(hit["title"], default_cat, buckets)
            add_item({
                "id": f"yt_{yt[0]}", "platform": "YouTube",
                "category": cat, "category_label": lbl,
                "title": hit["title"], "url": yt[1],
                "meta": hit.get("meta", "Video"), "thumb": hit.get("thumb", yt[2]),
            })

    # 2. Add Direct Keyless Verified Reddit Videos
    for hit in reddit_hits:
        cat, lbl = assign_best_category(hit["title"], "Subject", buckets)
        add_item({
            "id": hit["id"], "platform": "Reddit",
            "category": cat, "category_label": lbl,
            "title": hit["title"], "url": hit["link"],
            "meta": hit["meta"], "thumb": hit.get("thumb", ""),
        })

    # 3. Classify Gemini Grounded Google URLs + Gentle Social Hits across ALL platforms
    for hit in grounded_hits + ddgs_hits:
        link = hit.get("link") or ""
        title = (hit.get("title") or "").strip()
        default_cat = hit.get("default_cat", "Topic")
        if not link or link.rstrip("/").lower() == exclude_norm:
            continue
        cat, lbl = assign_best_category(title or link, default_cat, buckets)

        yt = canonical_youtube_key(link)
        if yt:
            add_item({
                "id": f"yt_{yt[0]}", "platform": "YouTube",
                "category": cat, "category_label": lbl,
                "title": title or "YouTube Video", "url": yt[1],
                "meta": "Short" if "/shorts/" in yt[1] else "Video", "thumb": yt[2],
            })
            continue

        ig = canonical_instagram_video_key(link)
        if ig:
            add_item({
                "id": f"ig_{ig[0]}", "platform": "Instagram",
                "category": cat, "category_label": lbl,
                "title": title or ig[2], "url": ig[1],
                "meta": ig[2], "thumb": "",
            })
            continue

        fb = canonical_facebook_video_key(link)
        if fb:
            add_item({
                "id": f"fb_{fb[0]}", "platform": "Facebook",
                "category": cat, "category_label": lbl,
                "title": title or fb[2], "url": fb[1],
                "meta": fb[2], "thumb": "",
            })
            continue

        m_x = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", link)
        if m_x and m_x.group(2) not in x_candidates:
            x_candidates[m_x.group(2)] = (link, title, cat, lbl)
            continue

        m_th = re.search(r"threads\.(?:net|com)/@?([^/]+)/post/([A-Za-z0-9_-]+)", link)
        if m_th and m_th.group(2) not in th_candidates:
            th_candidates[m_th.group(2)] = (link, title, cat, lbl)
            continue

        if any(d in link.lower() for d in ("dailymotion.com/video", "vimeo.com/", "mojapp.in", "joshapp", "sharechat")):
            dom = urlparse(link).netloc.replace("www.", "")
            add_item({
                "id": f"oth_{hash(link)}", "platform": "Other Platforms",
                "category": cat, "category_label": lbl,
                "title": title or f"Video on {dom}", "url": link,
                "meta": dom, "thumb": "",
            })

    # Verify X & Threads candidates so ONLY real videos appear
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(verify_x_video_post, lnk, ttl, cat, lbl) for lnk, ttl, cat, lbl in list(x_candidates.values())[:8]]
        futs += [pool.submit(verify_threads_video_post, lnk, ttl, cat, lbl) for lnk, ttl, cat, lbl in list(th_candidates.values())[:4]]
        for fut in futs:
            item = fut.result()
            if item:
                add_item(item)

    mode_note = (
        "Gemini Built-In Google Search Grounding + Direct YouTube/Reddit (0 extra keys)"
        if grounded_ok
        else "Direct YouTube/Reddit + Gentle Social Search (0 extra keys)"
    )
    return list(results_by_id.values()), news_items, mode_note


def build_agency_markdown(analysis: dict, social_videos: list, articles: list, news_items: list) -> str:
    vp = analysis.get("video_production_pack") or {}
    cm = analysis.get("cm_samrat_choudhary_pr_playbook") or {}
    rb = analysis.get("research_breakdown") or {}
    lines = [
        f"# {analysis.get('topic', 'Bihar PR Video Brief')}",
        "",
        "## 1. Viral Hooks (First 3 Seconds)",
        *[f"- **{h.get('style', 'Hook')}:** {h.get('hook_text', '')}" for h in vp.get("viral_hooks", [])],
        "",
        "## 2. Ready-to-Paste Titles, Descriptions & Captions",
        f"**YouTube Title:** {vp.get('youtube_title', '')}",
        f"\n**Video Description:**\n{vp.get('video_description', '')}",
        f"\n**Instagram / Facebook Caption:**\n{vp.get('insta_fb_caption', '')}",
        f"\n**X Post:**\n{vp.get('x_thread_post', '')}",
        f"\n**Hashtags:** {' '.join(vp.get('hashtags', []))}",
        "",
        "## 3. How It Benefits Bihar",
        *[f"- {b}" for b in analysis.get("benefits_for_bihar", [])],
        "",
        "## 4. CM Samrat Choudhary Positive Positioning Playbook",
        f"**Core Angle:** {cm.get('positive_portrayal_angle', '')}",
        "\n### Key Talking Points",
        *[f"- {t}" for t in cm.get("key_talking_points", [])],
        "\n### Editing & Visual Framing Cues",
        *[f"- {v}" for v in cm.get("visual_and_editing_cues", [])],
        "\n### Critique Counters",
        *[f"- **If Critics Say:** {c.get('critique', '')}\n  - **Fact Counter:** {c.get('counter', '')}" for c in cm.get("critique_counters", [])],
        "",
        "## 5. Research & Context",
        f"- **What Happened:** {rb.get('what_happened', '')}",
        f"- **Why It Happened:** {rb.get('why_it_happened', '')}",
        f"- **The Need:** {rb.get('the_need', '')}",
        "",
        "## 6. Related Social Video Links",
        *[f"- [{v['platform']} | {v['category']}] {v['title']}: {v['url']}" for v in social_videos],
        "",
        "## 7. Wikipedia & News Sources",
        *[f"- [Wikipedia] {a['title']}: {a['url']}" for a in articles],
        *[f"- [News - {n['source']}] {n['title']}: {n['url']}" for n in news_items],
    ]
    return "\n".join(lines)


def render_video_card(item: dict):
    with st.container(border=True):
        if item.get("thumb"):
            c1, c2 = st.columns([1, 4])
            with c1:
                try:
                    st.image(item["thumb"], use_container_width=True)
                except Exception:
                    pass
            with c2:
                st.markdown(f"**[{item['title']}]({item['url']})**")
                if item.get("meta"):
                    st.caption(item["meta"])
                st.markdown(f"`{item['platform']}` • `{item['category']}: {item['category_label']}` — [Open Video]({item['url']})")
        else:
            st.markdown(f"**[{item['title']}]({item['url']})**")
            if item.get("meta"):
                st.caption(item["meta"])
            st.markdown(f"`{item['platform']}` • `{item['category']}: {item['category_label']}` — [Open Video]({item['url']})")


# ---------- 5. ULTRA-SIMPLE AGENCY UI (ONLY 1 GEMINI KEY REQUIRED) ----------

st.title("Bihar PR Agency Studio")
st.caption("Paste ANY link (YouTube, X, Instagram, Facebook, Threads) OR paste a full script — get hooks, description, CM Samrat Choudhary PR playbook, Bihar benefits, all Wikipedia images & categorized social video links. Uses ONLY your free Gemini API key.")

try:
    secret_gemini = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_gemini = ""

with st.sidebar:
    st.header("1-Key Free Setup ($0)")
    api_key = st.text_input(
        "Your Gemini API Key (Only Key Needed)",
        value=secret_gemini or os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Anyone on the team can paste their own free key from aistudio.google.com.",
    )
    model_id = st.selectbox("Gemini Model (Auto-Fallback On)", FALLBACK_MODELS)
    output_lang = st.selectbox("Output Language", ["Bilingual (English + Hindi)", "Hindi (Devanagari)", "English"])
    st.success("Zero extra API keys needed. No Serper, no paid scrapers, no credit card.")

raw_input = st.text_area(
    "Paste ANY Link (YouTube, X, Instagram, Facebook, Threads) OR Paste Your Script",
    height=130,
    placeholder="https://x.com/samrat4bjp/status/...   OR   https://www.youtube.com/watch?v=...   OR   paste your full Hindi/English video script here...",
)

with st.expander("Optional: Upload Video, Audio, or Screenshots (Useful if an IG/FB post requires login)"):
    uploaded_files = st.file_uploader(
        "Upload media to transcribe or OCR",
        type=["mp4", "mov", "webm", "mp3", "wav", "m4a", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

if st.button("Generate Complete Bihar PR Agency Kit", type="primary", use_container_width=True):
    if not api_key:
        st.error("Paste your free Google AI Studio (Gemini) API key in the left sidebar.")
        st.stop()

    input_kind, cleaned_input = detect_input(raw_input)
    if input_kind == "empty" and not uploaded_files:
        st.warning("Paste a link, paste a script, or upload a video/image first.")
        st.stop()
    if input_kind == "empty" and uploaded_files:
        input_kind = "upload"

    t0 = time.perf_counter()
    with st.spinner("Step 1/2: Transcribing media, reading image text (OCR) & building complete Bihar PR Agency Kit..."):
        try:
            analysis, source_data, used_model = analyze_for_bihar_pr_agency(
                api_key.strip(), model_id, input_kind, cleaned_input, uploaded_files or [], output_lang
            )
        except Exception as e:
            st.error(f"Analysis error: {e}")
            st.stop()
    ai_sec = round(time.perf_counter() - t0, 1)

    buckets = normalize_buckets(analysis)
    buckets_json = json.dumps(buckets, sort_keys=True)
    exclude_url = cleaned_input if input_kind not in ("script", "upload", "empty") else ""

    t1 = time.perf_counter()
    with st.spinner("Step 2/2: Extracting all Wikipedia images/media & finding related YouTube, Instagram, Facebook, Reddit & X videos..."):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_wiki = pool.submit(gather_wikipedia_assets, analysis)
            f_soc = pool.submit(gather_all_social_videos_zero_extra_keys, buckets_json, exclude_url, api_key.strip())
            articles, wiki_videos, wiki_audios = f_wiki.result()
            social_videos, news_items, search_note = f_soc.result()
    fetch_sec = round(time.perf_counter() - t1, 1)

    st.session_state["agency_result"] = {
        "analysis": analysis,
        "source_data": source_data,
        "used_model": used_model,
        "articles": articles,
        "wiki_videos": wiki_videos,
        "wiki_audios": wiki_audios,
        "social_videos": social_videos,
        "news_items": news_items,
        "buckets": buckets,
        "search_note": search_note,
        "ai_sec": ai_sec,
        "fetch_sec": fetch_sec,
    }

if "agency_result" in st.session_state:
    res = st.session_state["agency_result"]
    analysis = res["analysis"]
    source_data = res["source_data"]
    articles = res["articles"]
    wiki_videos = res["wiki_videos"]
    wiki_audios = res["wiki_audios"]
    social_videos = res["social_videos"]
    news_items = res["news_items"]
    buckets = res["buckets"]

    total_wiki_imgs = sum(len(a.get("images", [])) for a in articles)
    total_imgs = total_wiki_imgs + len(source_data.get("photo_urls", []))
    total_vids = len(social_videos) + len(wiki_videos)

    st.subheader(analysis.get("topic", "Bihar PR Agency Kit Ready"))
    st.caption(
        f"Model: **{res['used_model']}** | Speed: **AI {res['ai_sec']}s • Media {res['fetch_sec']}s** | "
        f"Images: **{total_imgs}** | Videos: **{total_vids}** | Wiki Articles: **{len(articles)}** | News Refs: **{len(news_items)}**"
    )

    md_brief = build_agency_markdown(analysis, social_videos, articles, news_items)
    st.download_button(
        "Download Complete Agency Production Brief (.md)",
        md_brief,
        file_name="bihar_pr_video_kit.md",
        mime="text/markdown",
    )

    t_kit, t_raw, t_imgs, t_vids, t_links = st.tabs([
        "1. PR Video Kit & CM Playbook",
        "2. Transcript, OCR & Research",
        f"3. All Images ({total_imgs})",
        f"4. Related Videos ({total_vids})",
        f"5. Wikipedia & News Links ({len(articles) + len(news_items)})",
    ])

    with t_kit:
        vp = analysis.get("video_production_pack") or {}
        cm = analysis.get("cm_samrat_choudhary_pr_playbook") or {}

        st.markdown("### 5 Viral Video Hooks (First 3 Seconds)")
        for h in vp.get("viral_hooks", []):
            with st.container(border=True):
                st.markdown(f"**{h.get('style', 'Hook')}:** {h.get('hook_text', '')}")

        c_b, c_cm = st.columns(2)
        with c_b:
            st.markdown("### How It Benefits Bihar & People of Bihar")
            for b in analysis.get("benefits_for_bihar", []):
                st.markdown(f"- {b}")
        with c_cm:
            st.markdown("### How to Portray CM Samrat Choudhary Positively")
            st.success(cm.get("positive_portrayal_angle", ""))
            for tp in cm.get("key_talking_points", []):
                st.markdown(f"- {tp}")

        with st.expander("CM Visual Framing Tips & Opposition Critique Counters", expanded=True):
            st.markdown("**Editor Visual & Framing Cues:**")
            for cue in cm.get("visual_and_editing_cues", []):
                st.markdown(f"- {cue}")
            st.markdown("**Anticipated Critiques & Fact-Based Counters:**")
            for cc in cm.get("critique_counters", []):
                st.markdown(f"- **Critique:** {cc.get('critique', '')}\n  - **Counter:** {cc.get('counter', '')}")

        st.markdown("### Ready-to-Paste Title, Description, Captions & Hashtags")
        st.text_input("YouTube / Video Title", value=vp.get("youtube_title", ""))
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.text_area("YouTube / Facebook Description", value=vp.get("video_description", ""), height=170)
        with col_d2:
            st.text_area("Instagram / FB Reel Caption", value=vp.get("insta_fb_caption", ""), height=170)
        st.code(vp.get("x_thread_post", ""), language=None)
        if vp.get("hashtags"):
            st.code(" ".join(vp["hashtags"]), language=None)

        if vp.get("scene_plan"):
            st.markdown("### Quick Scene-by-Scene Editing Plan")
            for sc in vp["scene_plan"]:
                with st.container(border=True):
                    st.markdown(f"**{sc.get('beat', '')}** — **Say:** {sc.get('voiceover_idea', '')}\n\n**Show:** {sc.get('visual_to_show', '')}")

    with t_raw:
        rb = analysis.get("research_breakdown") or {}
        st.markdown("### Research & Event Breakdown")
        st.markdown(f"**What Happened:** {rb.get('what_happened', '')}")
        st.markdown(f"**Why It Happened:** {rb.get('why_it_happened', '')}")
        st.markdown(f"**The Need:** {rb.get('the_need', '')}")
        if rb.get("key_facts_and_entities"):
            st.markdown("**Key Facts & Entities:** " + " • ".join(rb["key_facts_and_entities"]))

        st.markdown("### OCR — Every Text Extracted From Images / Video Screens")
        if analysis.get("ocr_and_visual_text"):
            for item in analysis["ocr_and_visual_text"]:
                st.markdown(f"- {item}")
        else:
            st.info("No separate image text detected.")

        st.markdown("### Full Transcript / Script")
        st.text_area("Transcript / Input Script", analysis.get("transcript", ""), height=220)

    with t_imgs:
        if source_data.get("photo_urls"):
            with st.expander(f"Original Post / Source Images ({len(source_data['photo_urls'])})", expanded=True):
                cols = st.columns(min(4, len(source_data["photo_urls"])))
                for i, pu in enumerate(source_data["photo_urls"]):
                    with cols[i % 4]:
                        try:
                            st.image(pu, use_container_width=True)
                        except Exception:
                            pass
                        st.markdown(f"[Download Original]({pu})")

        if total_wiki_imgs == 0:
            st.info("No Wikipedia images matched this topic.")
        else:
            st.caption("All images present in every matched Wikipedia article (zero width limits; click any article to expand):")
            for idx, art in enumerate(articles):
                imgs = art.get("images", [])
                if not imgs:
                    continue
                lang_tag = "EN" if art["lang"] == "en" else "HI"
                with st.expander(f"{art['title']} [{lang_tag}] — {len(imgs)} images", expanded=(idx == 0)):
                    st.markdown(f"[Open Wikipedia Page]({art['url']})")
                    cols = st.columns(4)
                    for i, img in enumerate(imgs):
                        with cols[i % 4]:
                            try:
                                st.image(img["thumb_url"], use_container_width=True)
                            except Exception:
                                st.caption("Preview unavailable — use download link")
                            dims = f"{img['width']}×{img['height']} px" if img.get("width") else ""
                            st.caption(f"{img['title']} ({dims})")
                            st.markdown(f"[Download Original]({img['full_url']}) | [File Info]({img['desc_url']})")

    with t_vids:
        st.caption(f"Engine: **{res.get('search_note', '')}**")

        # Direct video from source post if available
        if source_data.get("video_urls"):
            with st.expander("Direct Video Extracted From Pasted Post", expanded=True):
                for vu in source_data["video_urls"]:
                    st.markdown(f"- [Open / Download Source Video]({vu})")

        if buckets:
            bcols = st.columns(4)
            for idx, cat in enumerate(CATEGORIES_ORDER):
                bcols[idx].info(f"**{cat}:**\n{buckets.get(cat, {}).get('label', '-')}")

        p_counts = {p: sum(1 for v in social_videos if v["platform"] == p) for p in PLATFORMS_ORDER}
        mcols = st.columns(len(PLATFORMS_ORDER))
        for idx, p in enumerate(PLATFORMS_ORDER):
            mcols[idx].metric(p, p_counts[p])

        vc1, vc2 = st.columns([1.2, 1.8])
        with vc1:
            group_mode = st.radio(
                "Group Videos By:",
                ["Platform -> Topic / Subject / Place / People", "Topic / Subject / Place / People -> Platform"],
            )
        with vc2:
            sel_cats = st.multiselect("Filter Categories:", CATEGORIES_ORDER, default=CATEGORIES_ORDER, key="cat_filter_v5")

        active_cats = sel_cats if sel_cats else CATEGORIES_ORDER
        filtered_social = [v for v in social_videos if v["category"] in active_cats]

        if not filtered_social:
            st.info("No direct social video links returned on this pass — use the 1-click live platform links below.")
        elif group_mode.startswith("Platform"):
            for plat in PLATFORMS_ORDER:
                p_items = [v for v in filtered_social if v["platform"] == plat]
                if not p_items:
                    continue
                with st.expander(f"{plat} — {len(p_items)} videos", expanded=True):
                    for cat in CATEGORIES_ORDER:
                        c_items = [v for v in p_items if v["category"] == cat]
                        if not c_items:
                            continue
                        st.markdown(f"#### {cat}: {buckets.get(cat, {}).get('label', cat)} ({len(c_items)})")
                        for it in c_items:
                            render_video_card(it)
                    with st.popover(f"Copy all {plat} links"):
                        st.code("\n".join(v["url"] for v in p_items), language=None)
        else:
            for cat in CATEGORIES_ORDER:
                c_items = [v for v in filtered_social if v["category"] == cat]
                if not c_items:
                    continue
                with st.expander(f"{cat}: {buckets.get(cat, {}).get('label', cat)} — {len(c_items)} videos", expanded=True):
                    for plat in PLATFORMS_ORDER:
                        p_items = [v for v in c_items if v["platform"] == plat]
                        if not p_items:
                            continue
                        st.markdown(f"#### {plat} ({len(p_items)})")
                        for it in p_items:
                            render_video_card(it)

        if wiki_videos or wiki_audios:
            with st.expander(f"Wikipedia Embedded Video ({len(wiki_videos)}) & Audio ({len(wiki_audios)})"):
                for v in wiki_videos:
                    st.markdown(f"**{v['title']}** — from [{v['article_title']}]({v['article_url']})")
                    st.video(v["url"])
                    st.markdown(f"[Download Video]({v['url']})")
                for a in wiki_audios:
                    st.markdown(f"**{a['title']}** — from [{a['article_title']}]({a['article_url']})")
                    st.audio(a["url"])
                    st.markdown(f"[Download Audio]({a['url']})")

        # Zero-key instant live Reel/Video openers for brand-new last-hour posts
        tq = (buckets.get("Topic", {}).get("queries") or [analysis.get("topic", "")])[0]
        pq = (buckets.get("People", {}).get("queries") or [tq])[0]
        with st.expander("Instant Live Platform Video Feeds (Backup for Brand-New Last-Hour Reels)"):
            st.markdown(
                f"- **Instagram Reels:** [Topic Reels (`{tq}`)](https://www.google.com/search?q=site:instagram.com/reel+{quote_plus(tq)}) | "
                f"[People Reels (`{pq}`)](https://www.google.com/search?q=site:instagram.com/reel+{quote_plus(pq)})\n"
                f"- **Facebook Videos/Reels:** [Topic FB Watch (`{tq}`)](https://www.facebook.com/watch/search/?q={quote_plus(tq)}) | "
                f"[People FB Watch (`{pq}`)](https://www.facebook.com/watch/search/?q={quote_plus(pq)})\n"
                f"- **Reddit Videos:** [Reddit Video Search (`{tq}`)](https://www.reddit.com/search/?q={quote_plus(tq)}&type=media)\n"
                f"- **X Videos:** [X Live Videos (`{tq}`)](https://x.com/search?q={quote_plus(tq)}&f=video)"
            )

    with t_links:
        st.markdown("### Matched Wikipedia Articles")
        for art in articles:
            with st.container(border=True):
                lang_tag = "EN" if art["lang"] == "en" else "HI"
                st.markdown(f"#### [{art['title']}]({art['url']}) `{lang_tag}` — {len(art.get('images', []))} images")
                if art.get("why_relevant"):
                    st.caption(f"Why relevant: {art['why_relevant']}")
                if art.get("summary"):
                    st.write(art["summary"])

        st.markdown("### Latest News & Reference Links (India / Bihar)")
        if news_items:
            for n in news_items:
                st.markdown(f"- **[{n['title']}]({n['url']})** — `{n['source']}` ({n['date']})")
        else:
            st.info("No news links returned for this query.")

        if source_data.get("source_links"):
            st.markdown("### Source Post Links")
            for lnk in source_data["source_links"]:
                st.markdown(f"- {lnk}")
