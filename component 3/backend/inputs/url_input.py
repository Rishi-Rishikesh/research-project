# backend/inputs/url_input.py

import trafilatura
from urllib.parse import urlparse
from backend.schemas import C3Input


def convert_url(url):

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please provide a valid HTTP or HTTPS URL.")

    downloaded = trafilatura.fetch_url(url)

    if not downloaded:
        raise ValueError("Could not retrieve webpage content.")

    content = trafilatura.extract(downloaded)

    if not content:
        raise ValueError("Could not extract readable article text.")

    return C3Input(
        content_id="URL_001",
        input_source="url",
        content=content,
        source_url=url,
        metadata={
            "domain": parsed.netloc
        }
    )