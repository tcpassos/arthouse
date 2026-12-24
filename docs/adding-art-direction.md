# Adding art direction

A model's guide says **how to write** a prompt for that model. Art direction says **what
the picture shows**: which light suits a threat, which framing suits loneliness. Each
subject is one file, and the chat reads it only when a request leaves that open.

The two meet in the scene sheet (`skills/generate-image/SKILL.md`, step 3), which the chat
fills before every prompt. A direction fills lines of the sheet; the model's guide turns the
sheet into tags or prose. So a direction is written once for every image model, and a new
model gets every direction.

## The file

`src/arthouse/guides/image/references/<name>.md`:

```markdown
---
when: A mood the picture should carry, quiet or strong (tender, sad, tense), more drama, a flat or dull picture
sheet: [Light]
status: experimental
---
# Light

| What the picture is after | Light | Take care |
|---|---|---|
| Loneliness | One small light in a large dark place, the figure at its edge | Something is seen in the dark, or it reads as empty |
```

- `when`: the requests it is for, in the words a person would use. The guide of every image
  model closes with this line, and it is all the chat has to decide by.
- `sheet`: the lines of the scene sheet it fills. Two directions may fill the same one.
- `status`: `experimental` is off; `tested` is on for everyone.

Nothing else changes: arthouse finds the file, lists it, and returns it with
`get_guide(package, topic="<name>")`, after the rules every direction shares (`RULES` in
`src/arthouse/direction.py`).

## Writing it

- Name no model, tag, setting or file. If one model needs other words for something, that
  goes in the model's own guide. A package with a part of the same name adds to the
  direction: the chat gets the direction first, then the package's part, which holds where
  they differ.
- Go from what the picture is after to a choice, and say what goes wrong with it. Use the
  same wording for the same intention in every direction (`Loneliness`), so that two can be
  read side by side.
- Say what can be seen. A mood word or a finish ("cinematic", "glossy") adds nothing the
  model can draw, and can make the picture flatter.
- Keep it under 3 KB, in your own words. Name a source whose ideas you used in the pull
  request, and copy no text without its licence.
- What needs code (a pose editor, a search for tags) is a tool, not a direction.

## Trying it, then turning it on

1. Start arthouse with `ARTHOUSE_DIRECTION=<name>` (several with commas).
2. With the lightest LLM of the chat, check that it reads the part in open requests and
   leaves it alone when the request already says everything.
3. Compare pictures with and without it: same requests, same concept, same seeds, judged
   without knowing which is which.
4. If it helps, set `status: tested`. Its line then goes into every image model's guide,
   which has a size limit (`tests/test_guide_parts.py`): make room for it there.
5. Try it together with the ones already on: two good ones can pull apart.
