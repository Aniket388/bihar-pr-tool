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

st.set_page_config(page_title="Video Context & Wikipedia Media Extractor", layout="wide")

WIKI_HEADERS = {
    "User-Agent": "BiharPRWikiExtractor/3.0 (https://streamlit.app; contact@biharpr.local)"
}

# Verified active Gemini models with automatic fallback on 503/429 spikes
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-helium",
]

# Skip Wikipedia UI/template icons for photos only (never applied to video/audio)
WIKI_ICON_WORDS = (
    "commons-logo", "wikimedia", "wikisource", "wikiquote", "wikibooks", "wikinews",
    "wiktionary", "wikidata", "wikivoyage", "padlock", "ambox", "question_book",
    "edit-clear", "crystal_clear", "nuvola_", "gnome-", "oojs_ui", "symbol_",
    "icon", "logo", "emblem", "coat_of_arms", "flag_of", "seal_of", "stub",
    "red_pog", "increase2", "decrease2", "steady2", "loudspeaker", "sound-icon",
    "folder_hexagonal", "portal-puzzle", "text_document", "disambig", "merge-arrow",
    "lock-green", "semi-protection", "featured_article", "good_article",
)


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
    tweet = (resp.json().get("tweet") or resp.json().get("status") or {})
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
    """Uses inline bytes for small clips (<15MB) or Gemini File API for larger video/audio files."""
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


# ---------- 2. STAGE 1: TRANSCRIBE VIDEO & UNDERSTAND CONTEXT ----------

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

    system_prompt = f"""
You are a Senior Video Researcher & Bihar Political/Governance PR Analyst.

YOUR JOB (STRICT ORDER):
1. TRANSCRIBE FIRST: If a video or audio input is provided, produce an accurate, clean verbatim transcript of everything spoken (in the original spoken Hindi/Hinglish/English) plus note any key on-screen text/names/banners shown in the video.
2. UNDERSTAND CONTEXT: Deeply understand what happened, why it happened, the need, key people, exact Bihar/Indian locations, government departments, schemes, historical background, and how it impacts the Bihar Government (including CM Samrat Choudhary if relevant) and the people of Bihar.
3. CHOOSE EXACT WIKIPEDIA ARTICLES: Based strictly on the understood context, select 5 to 8 REAL Wikipedia article titles that directly cover the exact people, places, institutions, schemes, or events from this video/script.
   - Give exact English Wikipedia titles (e.g., "Samrat Choudhary", "Patna", "Bihar Legislative Assembly", "Ganges", "Patna Metro").
   - Also include up to 3 Hindi Wikipedia titles if relevant for local Bihar leaders/places.
   - Never guess generic or unrelated topics. Every chosen Wikipedia article must directly match the context of the video/script.

Output language for analysis fields: {output_lang} (keep `transcript` in the video's original spoken language and `english_wikipedia_articles` in English).

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Clear 1-line title describing the video/script",
  "transcript": "Full verbatim spoken transcript with rough timestamps like [00:00] if video/audio was provided, or the cleaned input script",
  "on_screen_text_and_visuals": ["Key names, numbers, banners, or locations seen in the video/images"],
  "context_understanding": {{
    "what_happened": "Detailed factual breakdown of what happened",
    "why_it_happened": "Underlying trigger, political/policy reason, or background",
    "the_need": "What specific problem or gap this addresses",
    "benefits_bihar_govt": ["Concrete benefits/implications for the Bihar Government"],
    "benefits_people_of_bihar": ["Concrete benefits/implications for the people of Bihar"],
    "pr_takeaways": ["Key PR narrative angles and facts the team needs"]
  }},
  "english_wikipedia_articles": [
    {{"title": "Exact English Wikipedia Article Title", "why_relevant": "1-line reason this page matches the video context"}}
  ],
  "hindi_wikipedia_articles": [
    {{"title": "Exact Hindi Wikipedia Article Title in Devanagari", "why_relevant": "1-line reason"}}
  ]
}}
"""

    contents = []
    source_note = ""

    try:
        if input_mode == "YouTube Link":
            canonical_yt, video_id = normalize_youtube_url(url)
            contents.append(types.Part.from_uri(file_uri=canonical_yt, mime_type="video/mp4"))
            contents.append(
                f"Watch and listen to this full YouTube video ({canonical_yt}). "
                "First transcribe all spoken words accurately, read any on-screen text, understand the full context, "
                "and then pick the exact Wikipedia articles on the same topic."
            )
            source_note = canonical_yt

            try:
                resp, used_model = generate_with_fallback(
                    client,
                    model_id,
                    contents,
                    types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                raw = re.sub(r"^```json\s*|\s*```$", "", resp.text.strip())
                return json.loads(raw), used_model
            except Exception as yt_err:
                # Fallback if YouTube URL preview fails on a specific video: try captions
                captions = fetch_youtube_captions_fallback(video_id)
                if not captions:
                    raise RuntimeError(
                        f"Could not process this YouTube link directly ({yt_err}) and auto-captions were unavailable. "
                        "Make sure the video is public, or upload the video/audio file directly."
                    )
                contents = [f"YouTube URL: {canonical_yt}\n\nCaptions Transcript:\n{captions[:25000]}"]

        elif input_mode == "X (Twitter) Post / Video Link":
            x_data = extract_x_post_media(url)
            prompt_text = f"X Post by {x_data['author']}:\n{x_data['text']}\n\nTranscribe any attached video/audio, read any attached image text, understand full context, and choose exact Wikipedia articles."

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
            contents.append(
                "Transcribe this entire video/audio file accurately first, understand its full context, "
                "and select exact Wikipedia articles matching the context."
            )

        else:  # Script Mode
            contents.append(
                f"Analyze this script completely, understand its full context, and choose exact Wikipedia articles on the same topic:\n\n{script_text}"
            )

        resp, used_model = generate_with_fallback(
            client,
            model_id,
            contents,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw = re.sub(r"^```json\s*|\s*```$", "", resp.text.strip())
        return json.loads(raw), used_model
    finally:
        if remote_file_name:
            try:
                client.files.delete(name=remote_file_name)
            except Exception:
                pass


# ---------- 3. STAGE 2 & 3: RESOLVE WIKIPEDIA ARTICLES & EXTRACT ONLY THEIR MEDIA ----------

def resolve_wikipedia_article(title: str, lang: str = "en") -> dict | None:
    """Verifies a real Wikipedia article exists (resolving redirects or closest exact search hit)."""
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    try:
        # 1. Try direct page lookup with redirects enabled
        r = requests.get(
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
                "pithumbsize": 1600,
                "format": "json",
            },
            headers=WIKI_HEADERS,
            timeout=10,
        )
        if r.ok:
            pages = (r.json().get("query") or {}).get("pages") or {}
            for pid, page in pages.items():
                if pid != "-1" and "missing" not in page:
                    return {
                        "lang": lang,
                        "title": page.get("title", title),
                        "url": page.get("fullurl", f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"),
                        "summary": page.get("extract", ""),
                        "lead_image": (page.get("thumbnail") or {}).get("source", ""),
                    }

        # 2. Fallback: Wikipedia's own article search to find the exact canonical title
        sr = requests.get(
            api_url,
            params={"action": "query", "list": "search", "srsearch": title, "srlimit": 1, "format": "json"},
            headers=WIKI_HEADERS,
            timeout=10,
        )
        if sr.ok:
            hits = (sr.json().get("query") or {}).get("search") or []
            if hits:
                found_title = hits[0]["title"]
                if found_title.lower() != title.lower():
                    return resolve_wikipedia_article(found_title, lang)
    except Exception:
        pass
    return None


def extract_media_from_wikipedia_page(article: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Strictly extracts ONLY images, videos, and audio files embedded directly on this Wikipedia article
    using MediaWiki Action API (generator=images + prop=imageinfo).
    """
    api_url = f"https://{article['lang']}.wikipedia.org/w/api.php"
    images, videos, audios = [], [], []
    seen_urls = set()

    try:
        r = requests.get(
            api_url,
            params={
                "action": "query",
                "titles": article["title"],
                "redirects": 1,
                "generator": "images",
                "gimlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|mediatype",
                "iiurlwidth": 1600,
                "format": "json",
            },
            headers=WIKI_HEADERS,
            timeout=12,
        )
        if not r.ok:
            return images, videos, audios

        pages = (r.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            file_title = page.get("title", "").replace("File:", "")
            info = (page.get("imageinfo") or [{}])[0]
            full_url = info.get("url", "")
            if not full_url or full_url in seen_urls:
                continue

            mime = (info.get("mime") or "").lower()
            mtype = (info.get("mediatype") or "").upper()
            width = info.get("width") or 0
            height = info.get("height") or 0
            size_bytes = info.get("size") or 0
            desc_url = info.get("descriptionurl") or article["url"]

            # 1. VIDEO files embedded on the Wikipedia page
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
                continue

            # 2. AUDIO files embedded on the Wikipedia page
            if mtype == "AUDIO" or mime.startswith("audio/") or full_url.lower().endswith((".ogg", ".oga", ".mp3", ".wav", ".flac")):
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
                continue

            # 3. HIGH-RES BITMAP PHOTOGRAPHS embedded on the Wikipedia page
            if mtype == "BITMAP" and mime in ("image/jpeg", "image/png", "image/webp") and width >= 600:
                lower_check = f"{file_title} {full_url}".lower()
                if any(bad in lower_check for bad in WIKI_ICON_WORDS):
                    continue
                seen_urls.add(full_url)
                is_lead = bool(article.get("lead_image") and file_title.replace(" ", "_") in article["lead_image"])
                images.append({
                    "title": file_title,
                    "thumb_url": info.get("thumburl") or full_url,
                    "full_url": full_url,
                    "desc_url": desc_url,
                    "article_title": article["title"],
                    "article_url": article["url"],
                    "width": width,
                    "height": height,
                    "is_lead": is_lead,
                })
    except Exception:
        pass

    # Put main infobox portrait/lead photo first, then highest resolution
    images.sort(key=lambda x: (x["is_lead"], x["width"] * x["height"]), reverse=True)
    return images, videos, audios


def gather_wikipedia_only_assets(analysis: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    en_specs = analysis.get("english_wikipedia_articles") or []
    hi_specs = analysis.get("hindi_wikipedia_articles") or []

    jobs = [(item.get("title", ""), item.get("why_relevant", ""), "en") for item in en_specs if item.get("title")]
    jobs += [(item.get("title", ""), item.get("why_relevant", ""), "hi") for item in hi_specs if item.get("title")]

    articles = []
    seen_articles = set()

    def resolve_job(job):
        title, reason, lang = job
        art = resolve_wikipedia_article(title, lang)
        if art:
            art["why_relevant"] = reason
        return art

    with ThreadPoolExecutor(max_workers=6) as pool:
        for art in pool.map(resolve_job, jobs):
            if art:
                key = (art["lang"], art["title"].lower())
                if key not in seen_articles:
                    seen_articles.add(key)
                    articles.append(art)

    all_images, all_videos, all_audios = [], [], []
    seen_img, seen_vid, seen_aud = set(), set(), set()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for imgs, vids, auds in pool.map(extract_media_from_wikipedia_page, articles):
            for im in imgs:
                if im["full_url"] not in seen_img:
                    seen_img.add(im["full_url"])
                    all_images.append(im)
            for v in vids:
                if v["url"] not in seen_vid:
                    seen_vid.add(v["url"])
                    all_videos.append(v)
            for a in auds:
                if a["url"] not in seen_aud:
                    seen_aud.add(a["url"])
                    all_audios.append(a)

    return articles, all_images, all_videos, all_audios


# ---------- 4. CLEAN STREAMLIT INTERFACE ----------

st.title("Video Context & Wikipedia High-Res Media Extractor")
st.caption("1) Transcribe video & understand context -> 2) Match exact Wikipedia articles -> 3) Extract high-res images, video & audio ONLY from those Wikipedia pages.")

try:
    secret_gemini = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_gemini = ""

with st.sidebar:
    st.header("Settings ($0 Free Tier)")
    api_key = st.text_input("Google AI Studio API Key", value=secret_gemini or os.getenv("GEMINI_API_KEY", ""), type="password")
    model_id = st.selectbox("Gemini Model (Auto-Fallback On)", FALLBACK_MODELS)
    output_lang = st.selectbox("Analysis Language", ["Bilingual (English + Hindi)", "Hindi (Devanagari)", "English"])
    min_width = st.slider("Minimum Image Width (px)", min_value=500, max_value=2000, value=800, step=100)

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

if st.button("Transcribe, Understand Context & Extract Wikipedia Media", type="primary", use_container_width=True):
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

    with st.spinner("Step 1/2: Transcribing video and analyzing full context..."):
        try:
            analysis, used_model = transcribe_and_analyze_context(
                api_key, model_id, input_mode, url.strip(), script_text.strip(), uploaded_file, output_lang
            )
        except Exception as e:
            st.error(f"Transcription / Analysis error: {e}")
            st.stop()

    with st.spinner("Step 2/2: Fetching matched Wikipedia pages and extracting high-res images, video & audio..."):
        articles, wiki_images, wiki_videos, wiki_audios = gather_wikipedia_only_assets(analysis)

    # Apply user's resolution filter (keep lead images if above 600px, otherwise honor slider)
    filtered_images = [im for im in wiki_images if im["width"] >= min_width or (im["is_lead"] and im["width"] >= 600)]

    st.subheader(analysis.get("headline", "Context & Wikipedia Assets Ready"))
    st.caption(
        f"Model: **{used_model}** | Matched Wikipedia Articles: **{len(articles)}** | "
        f"High-Res Images: **{len(filtered_images)}** | Videos: **{len(wiki_videos)}** | Audio: **{len(wiki_audios)}**"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Transcript & Context",
        f"2. Wikipedia Articles ({len(articles)})",
        f"3. High-Res Wikipedia Images ({len(filtered_images)})",
        f"4. Wikipedia Video & Audio ({len(wiki_videos) + len(wiki_audios)})",
    ])

    with tab1:
        st.markdown("### Full Video Transcript")
        st.text_area("Verbatim Transcript", analysis.get("transcript", ""), height=220)

        if analysis.get("on_screen_text_and_visuals"):
            st.markdown("### On-Screen Text & Visual Cues")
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
                st.markdown(f"#### [{art['title']}]({art['url']})  `{lang_tag}`")
                if art.get("why_relevant"):
                    st.caption(f"Why selected: {art['why_relevant']}")
                if art.get("summary"):
                    st.write(art["summary"])

    with tab3:
        if not filtered_images:
            st.info("No high-resolution images matched your minimum width slider on these Wikipedia pages. Try lowering the slider in the sidebar.")
        else:
            cols = st.columns(3)
            for i, img in enumerate(filtered_images):
                with cols[i % 3]:
                    st.image(img["thumb_url"], use_container_width=True)
                    st.caption(
                        f"**{img['article_title']}** — {img['width']}×{img['height']} px\n\n{img['title']}"
                    )
                    st.markdown(f"[Download Original High-Res]({img['full_url']}) | [Wikipedia Page]({img['article_url']})")

    with tab4:
        st.markdown("### High-Resolution Videos on Matched Wikipedia Pages")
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
