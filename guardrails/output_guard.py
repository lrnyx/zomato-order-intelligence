"""Filter model text before returning it to a customer."""
import re
from urllib.parse import urlsplit

ALLOWED = {"zomato.com", "www.zomato.com", "help.zomato.com"}


def clean_link(match):
    url = match.group()
    try:
        parts = urlsplit(url)
        if (parts.scheme in ("https", "http") and parts.hostname in ALLOWED
                and not parts.username and not parts.password and "\\" not in url):
            return url
    except ValueError:
        pass
    return "[link removed]"


def sanitize(text):
    text = re.sub(r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.|//)[^\s<>\])]+", clean_link, text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[email]", text)
    for size, marker in [(16, "[card]"), (10, "[mobile]")]:
        text = re.sub(r"(?<!\d)\d(?:[ -]?\d){" + str(size-1) + r"}(?!\d)", marker, text)
    return text
