# Character voices

A voice is a short audio, the sample. Every line said with the same sample comes out in
the same voice, so a character sounds the same in every video.

1. **Make the voice once**, with `voice.design`: `voice` describes it in English, `text` is a
   passage of two or three sentences in the language the character speaks. Play it for the
   person. If it is not right, run it again without `seed`, or change the description.
2. **Say a line** with `voice.speak`: `sample` is the generation_id of the voice the person
   chose, `text` is the line. Use that same sample for every line of that character, not
   the audio of another line. One audio for each clip, about 4 to 12 seconds.
3. **Make the video** with `h3`: pass the line's generation_id as `speech`. Read
   `get_guide(package="h3")` first. Other video models here do not take a ready line.

You cannot hear the audio: play it, and do not say how it sounds.

## Writing the line
- Only the words to be said. No stage directions, no name before the line, no emojis.
- Write numbers and abbreviations as they are spoken: `twenty-five`, not `25`.
- A few words a second: 10 seconds are about 25 words.
- Commas and full stops make the pauses. `?` and `!` change the tone.

## Describing the voice
Age, man or woman, pitch, texture, pace, mood: `A young man, light, energetic and playful
voice`. A thin, shaky, very old voice came out robotic: ask for `rough` or `tired` instead.

## Whose voice
Only invented voices, made with `voice.design`: a recording cannot be brought in. Do not
make a voice to pass for a real person: refuse, and offer an invented one.
