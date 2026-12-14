from django.core.management.base import BaseCommand

from mudras.services.glossary import sync_glossary


class Command(BaseCommand):
    help = "Load data/glossary/mudras.json into the Mudra table (run scripts/compile_glossary.py to rebuild the JSON)."

    def handle(self, *args, **opts):
        created, updated = sync_glossary()
        self.stdout.write(self.style.SUCCESS(f"Glossary: {created} created, {updated} updated"))
