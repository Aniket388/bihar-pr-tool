import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi

st.set_page_config(page_title="Bihar PR Intelligence Engine", layout="wide")

HEADERS = {
    "User-Agent": "BiharPRIntelligenceBot/1.0 (https://streamlit.app; contact@biharpr.local)"
}


# ---------- 1. PLATFORM EXTRACTORS ($0, NO PAID SCRAPERS) ----------

def detect_platform(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if any(d in host for d in ("x.com", "twitter.com", "fxtwitter.com", "vxtwitter.com")):
        return "x"
    if "threads.net" in host or "threads.com" in host:
        return "threads"
    if any(d in host for d in ("youtube.com", "youtu.be")):
        return "youtube"
    return "web"


def extract_x_post(url: str) -> dict:
    match = re.search(r"(?:x|twitter)\.com/([^/]+)/status/(\d+)", url)
    status_match = re.search(r"status/(\d+)", url)
    if not status_match:
        raise ValueError("Could not find a valid X/Twitter post ID in that link.")
    tweet_id = match.group(2) if match else status_match.group(1)
    user = match.group(1) if match else "i"

    # Primary: FxTwitter free API
    resp = requests.get(f"https://api.fxtwitter.com/{user}/status/{tweet_id}", headers=HEADERS, timeout=12)
    if resp.ok:
        payload = resp.json()
        tweet = payload.get("tweet") or payload.get("status") or {}
        if tweet:
            images = []
            media = tweet.get("media") or {}
            for p in media.get("photos") or []:
                if p.get("url"):
                    images.append(p["url"])
            for v in media.get("videos") or []:
                if v.get("thumbnail_url"):
                    images.append(v["thumbnail_url"])

            quote_text = ""
            if tweet.get("quote"):
                q = tweet["quote"]
                quote_text = f"\n\n[Quoted Post by @{q.get('author', {}).get('screen_name', '')}]: {q.get('text', '')}"
                for p in (q.get("media") or {}).get("photos") or []:
                    if p.get("url"):
                        images.append(p["url"])

            return {
                "platform": "X (Twitter)",
                "author": f"{tweet.get('author', {}).get('name', '')} (@{tweet.get('author', {}).get('screen_name', '')})",
                "created_at": tweet.get("created_at", ""),
                "text": (tweet.get("text") or "") + quote_text,
                "metrics": {
                    "likes": tweet.get("likes", 0),
                    "reposts": tweet.get("retweets", tweet.get("reposts", 0)),
                    "replies": tweet.get("replies", 0),
                    "views": tweet.get("views", "N/A"),
                },
                "image_urls": list(dict.fromkeys(images))[:6],
            }

    # Backup: vxTwitter free API
    vx = requests.get(f"https://api.vxtwitter.com/{user}/status/{tweet_id}", headers=HEADERS, timeout=12)
    vx.raise_for_status()
    data = vx.json()
    images = [
        m.get("url") if m.get("type") == "image" else m.get("thumbnail_url")
        for m in data.get("media_extended", [])
        if m.get("url") or m.get("thumbnail_url")
    ]
    return {
        "platform": "X (Twitter)",
        "author": f"{data.get('user_name', '')} (@{data.get('user_screen_name', '')})",
        "created_at": data.get("date", ""),
        "text": data.get("text", ""),
        "metrics": {
            "likes": data.get("likes", 0),
            "reposts": data.get("retweets", 0),
            "replies": data.get("replies", 0),
            "views": "N/A",
        },
        "image_urls": list(dict.fromkeys(images))[:6],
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

    oembed = requests.get(
        f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
        headers=HEADERS,
        timeout=10,
    ).json()

    transcript_text = ""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=["hi", "en", "en-IN"])
        transcript_text = " ".join(
            getattr(item, "text", item["text"] if isinstance(item, dict) else "")
            for item in fetched
        )
    except Exception:
        transcript_text = "[Auto-captions unavailable or blocked on this IP — analyzing title, thumbnail, and any extra notes provided.]"

    thumb_hd = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
    thumb_fallback = oembed.get("thumbnail_url", f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg")
    thumb = thumb_hd if requests.head(thumb_hd, timeout=5).status_code == 200 else thumb_fallback

    return {
        "platform": "YouTube",
        "author": oembed.get("author_name", "Unknown Channel"),
        "created_at": "",
        "text": f"Video Title: {oembed.get('title', '')}\n\nTranscript:\n{transcript_text[:18000]}",
        "metrics": {"video_id": video_id},
        "image_urls": [thumb],
    }


def extract_threads_or_web(url: str, platform_label: str) -> dict:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    def meta(prop):
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        return tag.get("content", "").strip() if tag else ""

    title = meta("og:title") or (soup.title.string.strip() if soup.title and soup.title.string else "")
    desc = meta("og:description") or meta("description")
    og_img = meta("og:image")
    images = [og_img] if og_img else []

    return {
        "platform": platform_label,
        "author": title,
        "created_at": "",
        "text": f"{title}\n\n{desc}".strip(),
        "metrics": {},
        "image_urls": images,
    }


def download_image(url: str):
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.ok and r.headers.get("content-type", "").startswith("image/"):
            mime = r.headers["content-type"].split(";")[0]
            return r.content, mime, url
    except Exception:
        pass
    return None


# ---------- 2. FREE HIGH-RES IMAGE SOURCING (WIKIMEDIA COMMONS) ----------

def fetch_wikimedia_images(queries: list[str], limit_per_query: int = 3) -> list[dict]:
    results = []
    seen = set()

    def search_one(q: str):
        params = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": q,
            "gsrlimit": limit_per_query,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": 1200,
            "format": "json",
        }
        r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=HEADERS, timeout=10)
        if not r.ok:
            return []
        pages = (r.json().get("query") or {}).get("pages") or {}
        found = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            width = info.get("width", 0)
            if mime in ("image/jpeg", "image/png", "image/webp") and width >= 600:
                found.append({
                    "title": page.get("title", "").replace("File:", ""),
                    "thumb_url": info.get("thumburl") or info.get("url"),
                    "full_url": info.get("url"),
                    "width": width,
                    "height": info.get("height", 0),
                    "query": q,
                })
        return found

    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(search_one, queries[:4]):
            for item in batch:
                if item["full_url"] not in seen:
                    seen.add(item["full_url"])
                    results.append(item)
    return results


# ---------- 3. SINGLE-CALL MULTIMODAL OCR + BIHAR PR ANALYSIS ----------

def analyze_with_gemini(api_key: str, model_id: str, post: dict, image_blobs: list, extra_context: str, language: str) -> dict:
    client = genai.Client(api_key=api_key)

    system_prompt = f"""
You are a Senior Political & Governance PR Strategist based in Patna, Bihar, specializing in Bihar Government communications and CM Samrat Choudhary.
Analyze the provided social media post, its engagement metrics, and EVERY attached image (perform complete Hindi/Devanagari and English OCR on banners, infographics, circulars, and news lower-thirds).

Output language preference: {language}

Return ONLY valid JSON with this exact schema:
{{
  "headline": "Sharp 1-line PR headline",
  "ocr_and_visual_findings": ["Exact Hindi/English text read from images + visual cues (stage, crowd, logos, officials)"],
  "raw_data": {{
    "what_happened": "Factual breakdown with exact dates, numbers, departments, and announcements",
    "key_entities": ["Leaders, departments, districts, scheme names"],
    "activity_and_sentiment": "Analysis of post traction, framing, and public reaction signals"
  }},
  "why_it_happened": "Political, administrative, or economic trigger behind this move",
  "the_need": "The specific gap or problem in Bihar that makes this necessary right now",
  "benefits_bihar_govt": ["Concrete governance, policy, and political benefits for CM Samrat Choudhary and the Bihar Government"],
  "benefits_people_of_bihar": ["Concrete district-level, demographic, economic, or welfare benefits for citizens of Bihar"],
  "pr_war_room_kit": {{
    "core_narrative_angle": "Winning message positioning for Bihar audiences",
    "press_release_hooks_hindi": ["2 punchy Hindi headlines/leads for Bihar print & digital media"],
    "press_release_hooks_english": ["2 punchy English headlines/leads"],
    "social_media_posts": ["3 ready-to-post X/Threads drafts in Hinglish/Hindi for Bihar PR amplification"],
    "anticipated_critiques_and_counters": [
      {{"critique": "Likely opposition or public critique", "counter": "Fact-based PR response"}}
    ],
    "target_media_and_districts": ["Priority Bihar districts, demographics, and media beats to pitch"]
  }},
  "wikimedia_image_queries": ["2 to 4 short English search terms for high-res Wikimedia Commons photos, e.g. 'Samrat Choudhary', 'Patna Bihar', 'Bihar Vidhan Sabha', or the relevant infrastructure/sector"]
}}

Never invent budget numbers or eligibility rules not present in the post or images; mark unverified specifics as "Needs official IPRD verification".
"""

    user_payload = (
        f"Platform: {post['platform']}\n"
        f"Author: {post['author']}\n"
        f"Timestamp: {post['created_at']}\n"
        f"Engagement Metrics: {json.dumps(post['metrics'])}\n\n"
        f"Post Content / Transcript:\n{post['text']}\n\n"
        f"Additional PR Context / Pasted Thread Replies:\n{extra_context or 'None'}"
    )

    contents = [user_payload]
    for img_bytes, mime_type, _ in image_blobs:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    response = client.models.generate_content(
        model=model_id,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```json\s*|\s*```$", "", raw_text)
    return json.loads(raw_text)


@st.cache_data(ttl=3600, show_spinner=False)
def run_full_pipeline(url: str, extra_context: str, uploaded_files_bytes: tuple, model_id: str, language: str, api_key: str):
    platform = detect_platform(url) if url else "manual"
    if platform == "x":
        post = extract_x_post(url)
    elif platform == "youtube":
        post = extract_youtube(url)
    elif platform == "threads":
        post = extract_threads_or_web(url, "Meta Threads")
    elif platform == "web":
        post = extract_threads_or_web(url, "Web Link")
    else:
        post = {"platform": "Manual Input", "author": "PR Desk", "created_at": "", "text": "", "metrics": {}, "image_urls": []}

    image_blobs = []
    if post["image_urls"]:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for blob in pool.map(download_image, post["image_urls"]):
                if blob:
                    image_blobs.append(blob)

    for file_bytes, mime_type, name in uploaded_files_bytes:
        image_blobs.append((file_bytes, mime_type, name))

    analysis = analyze_with_gemini(api_key, model_id, post, image_blobs, extra_context, language)

    queries = analysis.get("wikimedia_image_queries") or ["Samrat Choudhary", "Patna Bihar"]
    wiki_images = fetch_wikimedia_images(queries)

    return post, analysis, wiki_images


def build_markdown_report(url: str, post: dict, a: dict) -> str:
    pr = a.get("pr_war_room_kit", {})
    raw = a.get("raw_data", {})
    lines = [
        f"# {a.get('headline', 'Bihar PR Brief')}",
        f"**Source:** {url or 'Manual Upload'} | **Platform:** {post.get('platform')} | **Author:** {post.get('author')}",
        "",
        "## 1. Raw Data & What Happened",
        raw.get("what_happened", ""),
        f"\n**Activity & Sentiment:** {raw.get('activity_and_sentiment', '')}",
        "",
        "## 2. OCR & Image Analysis",
        *[f"- {x}" for x in a.get("ocr_and_visual_findings", [])],
        "",
        "## 3. Why It Happened & The Need",
        f"**Why:** {a.get('why_it_happened', '')}",
        f"\n**The Need:** {a.get('the_need', '')}",
        "",
        "## 4. Benefits for Bihar Government",
        *[f"- {x}" for x in a.get("benefits_bihar_govt", [])],
        "",
        "## 5. Benefits for the People of Bihar",
        *[f"- {x}" for x in a.get("benefits_people_of_bihar", [])],
        "",
        "## 6. PR War Room Kit",
        f"**Core Narrative:** {pr.get('core_narrative_angle', '')}",
        "\n### Hindi Press Hooks",
        *[f"- {x}" for x in pr.get("press_release_hooks_hindi", [])],
        "\n### English Press Hooks",
        *[f"- {x}" for x in pr.get("press_release_hooks_english", [])],
        "\n### Ready-to-Post X / Threads Drafts",
        *[f"- {x}" for x in pr.get("social_media_posts", [])],
    ]
    return "\n".join(lines)


# ---------- 4. STREAMLIT UI ----------

st.title("Bihar PR Intelligence Desk")
st.caption("Paste an X, Threads, or YouTube link — extracts text, Hindi/English image OCR, Bihar governance impact, PR kit & high-res visuals.")

try:
    secret_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    secret_key = ""

with st.sidebar:
    st.header("Settings ($0 Free Tier)")
    api_key = st.text_input("Google AI Studio API Key", value=secret_key or os.getenv("GEMINI_API_KEY", ""), type="password")
    model_id = st.selectbox(
        "Gemini Free Model",
        ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"],
        help="3.5 Flash-Lite is fastest for daily volume; 4 Hydrogen and 3.8 Flash give deeper strategy.",
    )
    language = st.selectbox("Output Language", ["Bilingual (English + Hindi)", "Hindi (Devanagari)", "English"])
    st.info("Tip: Same URL is cached for 1 hour so repeat checks use 0 API quota.")

url = st.text_input("Paste X, Threads, or YouTube URL", placeholder="https://x.com/samrat4bjp/status/...")

with st.expander("Optional: Add thread replies, notes, or upload screenshots (if a post is behind login)"):
    extra_context = st.text_area("Extra text / pasted thread replies", height=90)
    uploads = st.file_uploader("Upload post screenshots or Bihar press circulars", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)

if st.button("Analyze Post", type="primary", use_container_width=True):
    if not api_key:
        st.error("Add your free Google AI Studio API key in the sidebar (or in Streamlit Secrets).")
    elif not url and not extra_context and not uploads:
        st.warning("Paste a URL, text, or upload at least one image.")
    else:
        uploaded_tuple = tuple((f.getvalue(), f.type, f.name) for f in (uploads or []))
        with st.spinner("Extracting post, running Hindi/English OCR, generating Bihar PR brief & sourcing high-res photos..."):
            try:
                post, analysis, wiki_images = run_full_pipeline(
                    url.strip(), extra_context.strip(), uploaded_tuple, model_id, language, api_key
                )
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.stop()

        st.subheader(analysis.get("headline", "PR Dossier"))
        md_report = build_markdown_report(url, post, analysis)
        st.download_button("Download Full Brief (.md)", md_report, file_name="bihar_pr_brief.md", mime="text/markdown")

        tab1, tab2, tab3, tab4 = st.tabs(["Raw Data & Impact", "PR War Room Kit", "OCR & Source Post", "High-Res Images"])

        with tab1:
            raw = analysis.get("raw_data", {})
            st.markdown(f"**What Happened:** {raw.get('what_happened', '')}")
            st.markdown(f"**Why It Happened:** {analysis.get('why_it_happened', '')}")
            st.markdown(f"**The Need:** {analysis.get('the_need', '')}")
            st.markdown(f"**Activity & Sentiment:** {raw.get('activity_and_sentiment', '')}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Benefits for Bihar Government")
                for b in analysis.get("benefits_bihar_govt", []):
                    st.markdown(f"- {b}")
            with c2:
                st.markdown("#### Benefits for People of Bihar")
                for b in analysis.get("benefits_people_of_bihar", []):
                    st.markdown(f"- {b}")

        with tab2:
            pr = analysis.get("pr_war_room_kit", {})
            st.success(f"**Core Narrative Angle:** {pr.get('core_narrative_angle', '')}")
            col_hi, col_en = st.columns(2)
            with col_hi:
                st.markdown("#### Hindi Press Hooks")
                for h in pr.get("press_release_hooks_hindi", []):
                    st.markdown(f"- {h}")
            with col_en:
                st.markdown("#### English Press Hooks")
                for h in pr.get("press_release_hooks_english", []):
                    st.markdown(f"- {h}")

            st.markdown("#### Ready-to-Post X / Threads Drafts")
            for idx, draft in enumerate(pr.get("social_media_posts", []), 1):
                st.code(draft, language=None)

            st.markdown("#### Anticipated Critiques & Fact-Based Counters")
            for item in pr.get("anticipated_critiques_and_counters", []):
                st.markdown(f"- **Critique:** {item.get('critique', '')}\n  - **Counter:** {item.get('counter', '')}")

            st.markdown("**Priority Districts & Media Beats:** " + ", ".join(pr.get("target_media_and_districts", [])))

        with tab3:
            st.markdown("#### Extracted Image Text (OCR) & Visual Cues")
            for item in analysis.get("ocr_and_visual_findings", []):
                st.markdown(f"- {item}")
            st.markdown("#### Raw Post Metadata & Copy")
            st.json({"platform": post["platform"], "author": post["author"], "metrics": post["metrics"]})
            st.text_area("Extracted Post / Transcript", post["text"], height=220)

        with tab4:
            if post["image_urls"]:
                st.markdown("#### Original Post Visuals")
                cols = st.columns(min(3, len(post["image_urls"])))
                for i, img_url in enumerate(post["image_urls"]):
                    with cols[i % 3]:
                        st.image(img_url, use_container_width=True)
                        st.markdown(f"[Open Original]({img_url})")

            st.markdown("#### Wikimedia Commons High-Res Visuals (Free & Usage-Safe)")
            if wiki_images:
                wcols = st.columns(3)
                for i, img in enumerate(wiki_images):
                    with wcols[i % 3]:
                        st.image(img["thumb_url"], caption=f"{img['title']} ({img['width']}x{img['height']})", use_container_width=True)
                        st.markdown(f"[Download High-Res]({img['full_url']})")
            else:
                st.info("No matching Wikimedia photos found for this query — try adding a broader location/topic term.")
