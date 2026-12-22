import pytest

from brao.web.robots import Rules


@pytest.mark.parametrize(
    ("rule", "path", "allowed"),
    [
        ("/foo", "/foobar", False),
        ("/foo$", "/foobar", True),
        ("/foo$", "/foo", False),
        ("/f*o$", "/f/a/o", False),
        ("/*/x/*/y$", "/a/x/b/y/z", True),
        ("/*/x/*/y$", "/a/x/b/y", False),
        ("/café", "/caf%C3%A9", False),
        ("/a%62c", "/abc", False),
        ("/a%2Fb", "/a/b", True),
        ("/a%2Fb", "/a%2fb", False),
        ("/x?secret=", "/x?secret=1", False),
        ("/Foo", "/foo", True),
        ("/", "/robots.txt", True),
    ],
)
def test_rfc_paths(rule, path, allowed):
    rules = Rules(f"User-agent: *\nDisallow: {rule}")
    assert rules.evaluate("brao", "https://example.com" + path).allowed is allowed


def test_merge_specific_groups_and_allow_tie():
    rules = Rules("""User-agent: *
Disallow: /
User-agent: Claude-User
Disallow: /private
User-agent: claude-user
Allow: /private/open
Disallow: /same
Allow: /same
""")
    assert rules.evaluate("Claude-User", "https://example.com/public").allowed is True
    assert rules.evaluate("Claude-User", "https://example.com/private").allowed is False
    assert rules.evaluate("Claude-User", "https://example.com/private/open").allowed is True
    decision = rules.evaluate("Claude-User", "https://example.com/same")
    assert decision.allowed is True
    assert decision.line == 8
    assert rules.evaluate("brao", "https://example.com/").allowed is False


def test_empty_rules_comments_and_crawl_delay():
    rules = Rules(
        "\ufeffUser-agent: brao\nSitemap: /map\nUser-agent: Claude-User\nDisallow: # empty\nCrawl-delay: 2\nCrawl-delay: NaN\nUser-agent: *\nDisallow: /"
    )
    decision = rules.evaluate("brao", "https://example.com/")
    assert decision.allowed is True
    assert decision.crawl_delay == 2
    assert decision.groups == ("brao", "Claude-User")
