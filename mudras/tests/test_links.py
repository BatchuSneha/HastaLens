from django.template import Context, Template
from django.urls import reverse

from mudras.services.glossary import wikipedia_link

from .base import DataDirTestCase


class LinkTests(DataDirTestCase):
    def render(self, tpl, **ctx):
        return Template("{% load mudra_links %}" + tpl).render(Context(ctx))

    def test_book_spellings_link_to_glossary(self):
        html = self.render("{{ t|link_hastas }}", t="Two Pathaka Hasthas held across, like Ardhapathaka <b>")
        self.assertIn(f'href="{reverse("mudras:mudra", args=["pataka"])}"', html)
        self.assertIn(f'href="{reverse("mudras:mudra", args=["ardhapataka"])}"', html)
        self.assertIn("&lt;b&gt;", html)  # the rest of the text is still escaped

    def test_skip_current_page(self):
        html = self.render("{{ t|link_hastas:'pataka' }}", t="Pataka with the ring finger bent")
        self.assertNotIn("<a", html)

    def test_longest_spelling_wins(self):
        html = self.render("{{ t|link_hastas }}", t="Kartaree-swasthika")
        self.assertIn(reverse("mudras:mudra", args=["kartariswastika"]), html)
        self.assertNotIn(reverse("mudras:mudra", args=["swastika"]), html)

    def test_wikipedia_fragment(self):
        self.assertTrue(wikipedia_link("kapittha").endswith("#:~:text=Kapitta"))
        self.assertIsNone(wikipedia_link("utsanga"))

    def test_mudra_page_deep_links(self):
        r = self.client.get(reverse("mudras:mudra", args=["tripataka"]))
        self.assertContains(r, "List_of_mudras_(dance)#:~:text=Tripataka")
        self.assertContains(r, reverse("mudras:mudra", args=["pataka"]))       # "Pataka with the ring finger bent"
        self.assertContains(r, reverse("mudras:glossary") + "?q=")            # uses link to the filtered glossary
        self.assertContains(r, reverse("mudras:glossary") + "#asamyuta")

    def test_glossary_filter_in_url(self):
        r = self.client.get(reverse("mudras:glossary") + "?q=moon")
        self.assertContains(r, 'value="moon"')
        self.assertContains(r, 'id="samyuta"')
        self.assertContains(r, "Abhinaya_Darpana")

    def test_history_filters(self):
        for qs in ("?status=rejected", "?mudra=pataka", "?classifier=landmark_mlp", "?status=bogus"):
            self.assertEqual(self.client.get(reverse("mudras:history") + qs).status_code, 200, qs)

    def test_models_rows_are_anchors(self):
        self.assertContains(self.client.get(reverse("mudras:models")), 'id="landmark_mlp"')
