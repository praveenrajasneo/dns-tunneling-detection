"""
CDN-Aware Whitelist Preprocessor
Loads and manages a dynamic whitelist of known-good domains.
"""

import os
import re
import urllib.request
import logging
from typing import Set

logger = logging.getLogger(__name__)

try:
    import tldextract
    # Bundled public-suffix snapshot keeps installation and runtime offline.
    _domain_extractor = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())
except ImportError:
    _domain_extractor = None

# Built-in whitelist of major CDN registrable domains
BUILTIN_WHITELIST: Set[str] = {
    # Akamai
    "akamai.net", "akamaiedge.net", "akamaihd.net", "edgesuite.net",
    "edgekey.net", "akamaized.net", "akamaistream.net",
    # Cloudflare
    "cloudflare.com", "cloudflare.net", "cloudflare-dns.com",
    # Fastly
    "fastly.net", "fastlylb.net",
    # AWS CloudFront / Route53
    "cloudfront.net", "amazonaws.com", "awsdns-01.com", "awsdns-02.net",
    "awsdns-03.org", "awsdns-04.co.uk",
    # Google
    "google.com", "googleapis.com", "googleusercontent.com", "gstatic.com",
    "1e100.net", "googlevideo.com", "gvt1.com", "gvt2.com",
    # Microsoft / Azure
    "microsoft.com", "windows.net", "azureedge.net", "msedge.net",
    "office.com", "office365.com", "microsoftonline.com", "azure.com",
    # Apple
    "apple.com", "icloud.com", "mzstatic.com",
    # Meta
    "facebook.com", "fbcdn.net", "instagram.com", "whatsapp.com",
    # Akamai-related
    "limelight.com", "llnwd.net",
    # Other common CDN / infrastructure
    "akamaitech.net", "edgecastcdn.net", "edgecastdns.net",
    "level3.net", "swiftserve.com", "incapdns.net", "imperva.com",
    # Major sites that generate complex subdomains
    "youtube.com", "ytimg.com", "ggpht.com",
    "twitter.com", "twimg.com",
    "linkedin.com", "licdn.com",
    "netflix.com", "nflxvideo.net", "nflximg.net",
    "amazon.com", "ssl-images-amazon.com", "media-amazon.com",
    # DNS infrastructure
    "root-servers.net", "iana.org", "icann.org",
    # Alexa top domains
    "baidu.com", "qq.com", "taobao.com", "tmall.com", "sohu.com",
    "jd.com", "sina.com.cn", "weibo.com",
    "reddit.com", "redd.it",
    "wikipedia.org", "wikimedia.org",
    "github.com", "githubusercontent.com",
    "stackoverflow.com",
    "wordpress.com", "wp.com",
    "shopify.com", "myshopify.com",
    "dropbox.com",
    "slack.com",
    "zoom.us",
    "twitch.tv",
    "spotify.com", "scdn.co",
    "adobe.com", "adobedtm.com",
    "doubleclick.net", "googlesyndication.com",
}


def _extract_registrable(domain: str) -> str:
    """
    Extract the registrable domain (eTLD+1) from an FQDN.
    Simple heuristic: last two labels, or last three for known multi-part TLDs.
    """
    domain = domain.lower().strip('.')
    if _domain_extractor is not None:
        parsed = _domain_extractor(domain)
        if parsed.domain and parsed.suffix:
            return parsed.domain + '.' + parsed.suffix
    parts = domain.split('.')
    if len(parts) <= 2:
        return domain

    # Known multi-part TLDs
    multi_tld_suffixes = {
        'co.uk', 'com.au', 'com.br', 'co.in', 'co.jp', 'co.nz',
        'com.cn', 'com.hk', 'com.sg', 'net.au', 'org.uk', 'me.uk',
        'org.au', 'edu.au', 'gov.au', 'gov.uk', 'ac.uk', 'nic.in',
    }
    candidate_2 = '.'.join(parts[-2:])
    candidate_3 = '.'.join(parts[-3:]) if len(parts) >= 3 else candidate_2

    if candidate_2 in multi_tld_suffixes and len(parts) >= 3:
        return candidate_3
    return candidate_2


class Whitelist:
    """Manages the CDN-aware domain whitelist."""

    def __init__(self, custom_file: str | None = None):
        self._domains: Set[str] = set(BUILTIN_WHITELIST)
        self._registrable_cache: dict = {}

        if custom_file and os.path.isfile(custom_file):
            self.load_from_file(custom_file)
            logger.info("Loaded custom whitelist from %s", custom_file)

    def load_from_file(self, path: str) -> int:
        """Load additional whitelist entries from a text file (one domain per line)."""
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip().lower()
                if line and not line.startswith('#'):
                    self._domains.add(line)
                    count += 1
        logger.info("Added %d domains from %s", count, path)
        return count

    def add(self, domain: str):
        """Add a single domain to the whitelist."""
        self._domains.add(domain.lower().strip('.'))

    def is_whitelisted(self, fqdn: str) -> bool:
        """
        Return True if the FQDN's registrable domain is in the whitelist.
        Also checks exact match and direct parent domains.
        """
        fqdn = fqdn.lower().strip('.')
        if fqdn in self._registrable_cache:
            return self._registrable_cache[fqdn]

        # Exact match
        if fqdn in self._domains:
            self._registrable_cache[fqdn] = True
            return True

        # Registrable domain match
        reg = _extract_registrable(fqdn)
        if reg in self._domains:
            self._registrable_cache[fqdn] = True
            return True

        # Walk up the domain hierarchy
        parts = fqdn.split('.')
        for i in range(1, len(parts) - 1):
            parent = '.'.join(parts[i:])
            if parent in self._domains:
                self._registrable_cache[fqdn] = True
                return True

        self._registrable_cache[fqdn] = False
        return False

    def size(self) -> int:
        return len(self._domains)


# Module-level singleton
_default_whitelist: Whitelist | None = None


def get_whitelist(custom_file: str | None = None) -> Whitelist:
    """Return the module-level whitelist singleton."""
    global _default_whitelist
    if _default_whitelist is None:
        _default_whitelist = Whitelist(custom_file)
    return _default_whitelist
