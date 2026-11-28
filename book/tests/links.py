#!/usr/bin/env python3
"""Checks the links of the built user guide.

Every relative link in the HTML that mdBook wrote must point to a page
that exists and, if it has a #fragment, to an element with that id.
External links are not fetched. Also fails if an mdBook include
directive was left unexpanded, or a code block is empty (an include
whose anchor does not exist expands to nothing).

usage: links.py BUILD_DIR    (book/build after `mdbook build book`)
"""

import html.parser
import pathlib
import re
import sys
import urllib.parse

SKIP = {"print.html", "toc.html", "404.html"}


class Page(html.parser.HTMLParser):
  def __init__(self):
    super().__init__()
    self.ids, self.links = set(), []

  def handle_starttag(self, tag, attrs):
    a = dict(attrs)
    if "id" in a:
      self.ids.add(a["id"])
    if tag == "a" and a.get("href"):
      self.links.append(a["href"])


def main():
  root = pathlib.Path(sys.argv[1]).resolve()
  pages, errors = {}, []
  for f in root.rglob("*.html"):
    p = Page()
    text = f.read_text(encoding="utf-8")
    p.feed(text)
    pages[f] = p
    if "{{#" in text and f.name not in SKIP:
      errors.append(f"{f.relative_to(root)}: unexpanded mdBook directive")
    if re.search(r"<pre><code[^>]*>\s*</code></pre>", text):
      errors.append(f"{f.relative_to(root)}: empty code block")
  checked = 0
  for f, p in pages.items():
    if f.name in SKIP or "api" in f.relative_to(root).parts[:1]:
      continue
    for href in p.links:
      url = urllib.parse.urlparse(href)
      if url.scheme or href.startswith("//") or href.startswith("mailto:"):
        continue
      target = f if not url.path else (f.parent / url.path).resolve()
      if target.is_dir():
        target = target / "index.html"
      checked += 1
      where = f"{f.relative_to(root)}: link {href}"
      if target not in pages:
        if not target.exists():
          errors.append(f"{where}: no such file")
        continue
      frag = urllib.parse.unquote(url.fragment)
      if frag and frag not in pages[target].ids:
        errors.append(f"{where}: no #{frag} in {target.relative_to(root)}")
  for e in errors:
    print(e)
  if errors:
    sys.exit(f"{len(errors)} broken link(s)")
  print(f"{checked} links in {len(pages)} pages ok")


if __name__ == "__main__":
  main()
