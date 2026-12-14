"""Template filters that turn plain text into deep links (hasta names, licenses, detectors, models)."""
from django import template
from django.urls import reverse
from django.utils.html import conditional_escape, format_html
from django.utils.safestring import mark_safe

from ..services.glossary import name_index, wikipedia_link
from ..services.reports import DETECTOR_LINKS_BY_NAME, LICENSE_URLS

register = template.Library()


@register.filter(needs_autoescape=True)
def link_hastas(text, skip="", autoescape=True):
    """Link every hasta name in text to its glossary page (except `skip`, the page you're on)."""
    if not text:
        return ""
    regex, lookup = name_index()
    esc = conditional_escape if autoescape else (lambda x: x)
    out, last = [], 0
    for m in regex.finditer(str(text)):
        slug = lookup[m.group(0)]
        out.append(esc(text[last:m.start()]))
        if slug == skip:
            out.append(esc(m.group(0)))
        else:
            out.append(format_html('<a class="hasta-link" href="{}">{}</a>', reverse("mudras:mudra", args=[slug]),
                                   m.group(0)))
        last = m.end()
    out.append(esc(text[last:]))
    return mark_safe("".join(str(x) for x in out))


@register.filter
def license_url(name):
    return LICENSE_URLS.get((name or "").strip(), "")


@register.filter
def detector_links(name):
    return DETECTOR_LINKS_BY_NAME.get(name, [])


@register.filter
def wiki_link(slug):
    return wikipedia_link(slug)
