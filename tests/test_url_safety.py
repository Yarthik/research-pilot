"""Downloading a URL to ingest (H3): public http(s) hosts only, checked at every redirect, with a size cap.

No network: requests go to an httpx.MockTransport, and host names to a fake resolver.
"""

import ipaddress

import httpx
import pytest

from researchpilot.ingestion import loaders
from researchpilot.ingestion.loaders import LoaderError, is_public_address, load_url

from .test_config_and_loaders import make_pdf

DNS = {
    "papers.example": ["93.184.216.34"],
    "docs.example": ["2606:4700::6810:84e5"],
    "intranet.example": ["10.0.0.5"],
    "metadata.example": ["169.254.169.254"],
    "split.example": ["93.184.216.34", "127.0.0.1"],  # one public and one private record
    "v6-local.example": ["::1"],
}
PAGE = b"<html><head><title>Zebras</title></head><body><article><p>" + b"Zebras migrate. " * 40 + b"</p></article>"


def resolve(host: str, port: int) -> list[str]:
    if host in DNS:
        return DNS[host]
    try:
        return [str(ipaddress.ip_address(host))]  # an IP literal resolves to itself
    except ValueError:
        raise LoaderError(f"could not resolve {host}") from None


def transport(routes: dict, seen: list | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        route = routes.get(str(request.url))
        if route is None:
            return httpx.Response(404)
        return route(request) if callable(route) else route

    return httpx.MockTransport(handler)


def fetch(url: str, routes: dict, seen: list | None = None, **kwargs):
    return load_url(url, resolve=resolve, transport=transport(routes, seen), **kwargs)


def test_a_normal_public_url_downloads():
    doc = fetch("https://papers.example/zebras", {"https://papers.example/zebras": httpx.Response(200, content=PAGE)})
    assert doc.title == "Zebras" and "Zebras migrate" in doc.text


def test_a_public_pdf_follows_a_redirect_and_is_read_up_to_the_page_cap():
    pdf = make_pdf([f"Zebra page {i}" for i in range(1, 61)])
    routes = {
        "https://papers.example/abs/1": httpx.Response(302, headers={"location": "/pdf/1"}),
        "https://papers.example/pdf/1": httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"}),
    }
    doc = fetch("https://papers.example/abs/1", routes)
    assert doc.total_pages == 60 and len(doc.pages) == loaders.MAX_PDF_PAGES == 50  # as uploads are
    assert doc.source == "https://papers.example/abs/1"


def test_an_ipv6_public_host_is_allowed():
    doc = fetch("https://docs.example/", {"https://docs.example/": httpx.Response(200, content=PAGE)})
    assert "Zebras migrate" in doc.text


@pytest.mark.parametrize(
    "url",
    [
        "http://intranet.example/admin",
        "http://metadata.example/latest/meta-data/",  # cloud metadata, link-local
        "http://127.0.0.1:8000/sources",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",  # IPv4-mapped IPv6
        "http://v6-local.example/",
        "http://split.example/",  # any private record is enough to refuse
        "http://0.0.0.0/",
        "http://224.0.0.1/",  # multicast
        "http://240.0.0.1/",  # reserved
        "http://[fe80::1]/",  # IPv6 link-local
        "http://[fc00::1]/",  # IPv6 unique local
    ],
)
def test_private_local_and_reserved_addresses_are_refused_before_any_request(url):
    seen = []
    with pytest.raises(LoaderError, match="private or local address"):
        fetch(url, {url: httpx.Response(200, content=PAGE)}, seen)
    assert seen == []  # nothing was sent


def test_a_redirect_to_a_private_address_is_refused():
    seen = []
    routes = {
        "https://papers.example/go": httpx.Response(301, headers={"location": "http://169.254.169.254/latest/"}),
        "http://169.254.169.254/latest/": httpx.Response(200, content=b"secret credentials"),
    }
    with pytest.raises(LoaderError, match="169.254.169.254 is a private or local address"):
        fetch("https://papers.example/go", routes, seen)
    assert seen == ["https://papers.example/go"]  # the private hop was never requested


def test_a_redirect_to_another_scheme_is_refused():
    routes = {"https://papers.example/go": httpx.Response(302, headers={"location": "file:///etc/passwd"})}
    with pytest.raises(LoaderError, match="only http and https"):
        fetch("https://papers.example/go", routes)


def test_too_many_redirects_are_refused():
    routes = {f"https://papers.example/{i}": httpx.Response(302, headers={"location": f"/{i + 1}"}) for i in range(10)}
    seen = []
    with pytest.raises(LoaderError, match="too many redirects"):
        fetch("https://papers.example/0", routes, seen)
    assert len(seen) == loaders.MAX_REDIRECTS + 1 == 6  # the first request and 5 redirects followed


def test_five_redirects_are_still_followed():
    routes = {f"https://papers.example/{i}": httpx.Response(302, headers={"location": f"/{i + 1}"}) for i in range(5)}
    routes["https://papers.example/5"] = httpx.Response(200, content=PAGE)
    assert "Zebras migrate" in fetch("https://papers.example/0", routes).text


def test_an_oversized_body_is_refused_with_or_without_a_content_length():
    big = b"x" * 2048
    declared = {"https://papers.example/big": httpx.Response(200, content=big)}  # httpx sets Content-Length
    with pytest.raises(LoaderError, match="larger than"):
        fetch("https://papers.example/big", declared, max_bytes=1024)

    def chunks():
        for _ in range(64):
            yield b"x" * 64  # 4 KB in all, with no Content-Length

    streamed = {"https://papers.example/big": lambda request: httpx.Response(200, content=chunks())}
    with pytest.raises(LoaderError, match="larger than"):
        fetch("https://papers.example/big", streamed, max_bytes=1024)


def test_the_default_size_cap_is_max_upload_mb(monkeypatch):
    from researchpilot.config import reset_settings

    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    reset_settings()
    body = b"<p>" + b"z" * (1024 * 1024 + 10) + b"</p>"
    with pytest.raises(LoaderError, match="larger than 1 MB"):
        fetch("https://papers.example/big", {"https://papers.example/big": httpx.Response(200, content=body)})


@pytest.mark.parametrize("url", ["ftp://papers.example/a.pdf", "file:///etc/passwd", "gopher://papers.example/"])
def test_non_http_schemes_are_refused(url):
    with pytest.raises(LoaderError, match="only http and https"):
        fetch(url, {})


def test_is_public_address():
    assert is_public_address("93.184.216.34") and is_public_address("2606:4700::6810:84e5")
    for address in ("10.1.2.3", "172.16.0.1", "192.168.1.1", "100.64.0.1", "127.0.0.1", "::1", "fe80::1%eth0"):
        assert not is_public_address(address)
    assert not is_public_address("not an address")


def test_the_real_resolver_refuses_localhost():
    # getaddrinfo answers "localhost" from the hosts file: no network needed.
    with pytest.raises(LoaderError, match="private or local address"):
        loaders.check_public_url("http://localhost:8000/")
