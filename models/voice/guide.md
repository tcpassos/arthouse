# Character voices

A voice is a short audio, the sample. Every line said with the same sample comes out in
the same voice, so a character sounds the same in every video.

1. **Look for the voice first.** A character of the elements may have one: `elements`
   list with their name shows `voice`. Then `sample` is `"@Mira"`, and you go to step 3.
2. **Make the voice once**, with `voice.design`: `voice` describes it, always in English
   (another language is hardly followed), `text` is a passage of two or three sentences in
   the language the character speaks. Play it for the person. If it is not right, run it
   again without `seed`, or change the description. When they choose one and the character
   is in the elements, offer to keep it there: `elements` update with `name` and that
   generation_id. On the page `elements_studio` opens, the person can do all this by hand.
3. **Say a line** with `voice.speak`: `text` is the line, `sample` is `"@Mira"`, or the
   generation_id of the voice for someone who is not in the elements. The same sample for
   every line of that character, never the audio of another line. One audio for each clip,
   about 4 to 12 seconds.
4. **Make the video** with `h3`: pass the line's generation_id as `speech`. Read
   `get_guide(package="h3")` first. Other video models here do not take a ready line.
   In a scene with `h3`, skip steps 3 and 4: the block's `speech` {who, text} does both.

You cannot hear the audio: play it, and do not say how it sounds.

## Writing the line
- Only the words to be said. No stage directions, no name before the line, no emojis.
- Write numbers and abbreviations as they are spoken: `twenty-five`, not `25`.
- A few words a second: 10 seconds are about 25 words.
- Commas and full stops make the pauses. `?` and `!` change the tone.

## Describing the voice
Age, man or woman, pitch, texture, pace, mood: `A young man, light, energetic and playful
voice`. A thin, shaky, very old voice came out robotic: ask for `rough` or `tired` instead.

## A recording of the person's
`import_audio` brings in 3 to 30 seconds (10 to 20 is best) of one person speaking, with no
music or noise, and the exact words in `says`: ask for them, you cannot hear it. Its
generation_id is a voice like the ones of `voice.design`.

## Whose voice
Invented voices, the person's own, or one of somebody who allowed it: ask before bringing
a recording in. Do not make or copy a voice to pass for a real person: refuse, and offer
an invented one.
