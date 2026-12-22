from brao.answer.markdown import render_reply


def test_saved_reply_displays_as_markdown():
    result = render_reply(
        "### Providers\n\n- **Resend**\n\n| Plan | Price |\n|---|---|\n| A | $10 |\n\n"
        "[Read the docs](https://example.org/docs)"
    )
    assert "<h3>Providers</h3>" in result
    assert "<li><strong>Resend</strong></li>" in result
    assert "<td>$10</td>" in result
    assert 'href="https://example.org/docs"' in result


def test_saved_reply_cannot_embed_active_html_or_load_media():
    result = render_reply(
        "<script>alert(1)</script>\n\n![Logo](https://example.org/pixel.png)\n\n"
        "[File](file:///tmp/local) [Link](javascript:alert(1))"
    )
    assert "&lt;script&gt;" in result
    assert "<script>" not in result
    assert "<img" not in result
    assert 'href="file:' not in result
    assert 'href="javascript:' not in result
