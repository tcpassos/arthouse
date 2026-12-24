# MiniMax H3: a clip made around a line already recorded

For a character who must sound the same in every clip. The model's own speech has a new
voice each time.

1. Get the line from the `voice` package: `get_guide(package="voice")`. The same sample for
   every line of the character: `"@Mira"` when they have a voice in the elements.
2. Run `h3.image_to_video`, `text_to_video`, `first_last` or `extend` with the line's
   generation_id in `speech`, and the length (`seconds`, or `add_seconds`) at least half a
   second longer than the line.
3. In the prompt, the person says the very words of the line, once, inside `<d>`. One
   person speaks: `The girl looks up and speaks. The girl (S1) says in Brazilian Portuguese:
   <d>[Portuguese] Você chegou bem na hora.</d> Then she closes her lips and stays silent.`
   Keep "speaks": without it, after a clip with no speech, the mouth seldom moves. No voice
   description is needed.

The line starts as the clip does. It is the only sound of the clip: no rain, no steps, no
music. Tell the person, and write `overall_soundscape: A very quiet scene with almost
inaudible room tone.` and `non_diegetic_music: N/A`.

To go on with another line, `extend` the video with a new audio of the same sample. A clip
without speech is made as usual, and has sounds of its own.

## In a scene
For someone with a voice in the elements, a scene does all this by itself: give the block
`speech: {who: "Mira", text: "Você chegou bem na hora."}`. The line is made first, in their
voice, and the clip lasts as long as it needs.

- `text` has only the words, with no language tag. The block's `prompt` says what happens and
  never repeats them.
- One speaker a block. A conversation is blocks that take turns, with a cut between them.
- A line longer than a clip holds is split in two blocks.
- A block without `speech` has the sounds of its own. A loop takes no line.
