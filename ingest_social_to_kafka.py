import argparse
import json
import re
import time
from typing import Iterable, Dict

import requests
from kafka import KafkaProducer


AD_PATTERNS = [
    r"\bsponsored\b",
    r"\bad\b",
    r"\bpromo\b",
    r"\bpromotion\b",
    r"\baffiliate\b",
    r"\bdiscount code\b",
    r"\buse code\b",
    r"\bpartnered\b",
]

VIDEO_HINT_PATTERNS = [
    r"\bwatch\b",
    r"\btrailer\b",
    r"\blive stream\b",
    r"\bvideo\b",
    r"\byoutube\.com\b",
    r"\byoutu\.be\b",
    r"\btiktok\.com\b",
    r"\bvimeo\.com\b",
]


def _looks_like_ad(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in AD_PATTERNS)


def _looks_like_video_post(post: Dict, text: str) -> bool:
    lowered = text.lower()
    if any(re.search(pat, lowered) for pat in VIDEO_HINT_PATTERNS):
        return True

    embed = post.get("embed") or {}
    embed_type = (embed.get("$type") or "").lower()
    if "video" in embed_type:
        return True

    record_embed = (post.get("record") or {}).get("embed") or {}
    record_embed_type = (record_embed.get("$type") or "").lower()
    if "video" in record_embed_type:
        return True

    return False


def fetch_bluesky(
    query: str,
    limit: int,
    english_only: bool = True,
    exclude_video_ads: bool = True,
) -> Iterable[Dict[str, str]]:
    """Fetch public posts from Bluesky search endpoint."""
    urls = [
        "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts",
        "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts",
    ]
    params = {
        "q": query,
        "limit": min(max(limit, 1), 100),
        "sort": "latest",
    }
    if english_only:
        params["lang"] = "en"

    headers = {
        "User-Agent": "spark-sentiment-ingest/1.0",
        "Accept": "application/json",
    }

    last_error = None
    payload = None
    for url in urls:
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.HTTPError as exc:
            last_error = exc
            continue
        except requests.RequestException as exc:
            last_error = exc
            continue

    if payload is None:
        if isinstance(last_error, requests.HTTPError) and last_error.response is not None and last_error.response.status_code == 403:
            raise RuntimeError(
                "Bluesky API returned 403 Forbidden. Try a more specific text query (e.g. 'bitcoin' or 'nvidia ai'), "
                "reduce --limit, or retry later."
            ) from last_error
        raise RuntimeError(f"Could not fetch from Bluesky API: {last_error}") from last_error

    posts = payload.get("posts", [])
    kept = 0
    for post in posts:
        if kept >= limit:
            break

        record = post.get("record", {})
        text = (record.get("text") or "").strip()
        if not text:
            continue

        if english_only:
            langs = record.get("langs") or []
            if langs and "en" not in langs:
                continue

        if exclude_video_ads and (_looks_like_ad(text) or _looks_like_video_post(post, text)):
            continue

        kept += 1
        yield {"text": text, "source": "bluesky"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch social posts and push them to Kafka topic.")
    parser.add_argument("--source", required=True, choices=["bluesky"])
    parser.add_argument("--query", required=True, help="Search query text.")
    parser.add_argument("--limit", type=int, default=20, help="Number of posts to send.")
    parser.add_argument("--bootstrap", default="localhost:9092", help="Kafka bootstrap servers.")
    parser.add_argument("--topic", default="tweets", help="Kafka input topic.")
    parser.add_argument("--sleep-ms", type=int, default=50, help="Delay between sends in milliseconds.")
    parser.add_argument(
        "--english-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only English posts (default: true).",
    )
    parser.add_argument(
        "--exclude-video-ads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter likely video or promotional posts (default: true).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.source != "bluesky":
        raise ValueError("Only 'bluesky' source is supported in this version.")

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
    )

    sent = 0
    print(f"Fetching {args.source} posts for query='{args.query}' ...")

    for item in fetch_bluesky(
        query=args.query,
        limit=args.limit,
        english_only=args.english_only,
        exclude_video_ads=args.exclude_video_ads,
    ):
        producer.send(args.topic, item)
        sent += 1
        preview = item["text"][:100].replace("\n", " ")
        print(f"[{sent}] -> {args.topic}: {preview}")
        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000)

    producer.flush()
    producer.close()

    print(f"Done. Sent {sent} messages to topic '{args.topic}'.")


if __name__ == "__main__":
    main()
