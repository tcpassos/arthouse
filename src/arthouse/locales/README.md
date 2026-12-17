# Page languages

The arthouse pages (timeline and elements editor) take every text from the tables in
this folder. The page picks the table from the language the chat sends (`locale`):
exact tag first (`pt-BR`), then the same language (`pt` matches `pt-BR`), then `en`.

## Adding a language

1. Copy `en.json` to `<tag>.json`, using a BCP 47 tag such as `es`, `fr` or `pt-PT`.
2. Translate the values. Leave the keys as they are.
3. Run the tests: `uv run --frozen python -m pytest -q tests/test_i18n.py`.

No code changes are needed: the server puts every table it finds here into the page.

## Rules for a table

- A key you leave out shows the English text, so a table can be partial while you work.
  The tests list what is missing for `pt-BR` only.
- Keep each `{placeholder}` exactly as in English (`{n}`, `{name}`, `{block}`...).
  You may move it inside the sentence.
- Plurals: a key ending in `.one`/`.other` is chosen with `Intl.PluralRules` for the
  number `{n}`. Add the forms your language uses (`.zero`, `.two`, `.few`, `.many`);
  a form you leave out falls back to `.other`. A form may leave `{n}` out ("one scene").
  Note that some languages put 0 in `.one` (Portuguese does), so pages never call
  `tn` with 0.
- The only markup allowed is `<b>` and `</b>`. No `&`, `"`, or the `·` separator.
- Numbers (seconds, quality) are formatted by the page for the language, with
  `Intl.NumberFormat`.

## Adding a text to a page

Call `T('timeline.my_key', {name})` (or `tn('timeline.my_key', n)` for a plural) in the
page and add the key to `en.json`, and to `pt-BR.json`. Keys are flat, start with the
page's namespace (`timeline.` or `elements.`) and are in English.

## Texts the server sends to another page

Keys under `media.` are not for an arthouse page: the server sends them, in every
language at once, to the media page (mcp-media), which shows the one of the user's
language. They are asked for in `server.py` with `i18n.words("media.my_key")`.
