# MiniMax H3: a clip made around a line already recorded

For a character who must sound the same in every clip. The model's own speech has a new
voice each time.

1. Get the line from the `voice` package: `get_guide(package="voice")`. The same sample for
   every line of the character: `"@Mira"` when they have a voice in the elements.
2. Run `h3.image_to_video`, `text_to_video`, `first_last` or `extend` with the line's
   generation_id in `speech`, and the length (`seconds`, or `add_seconds`) at least half a
   second longer than the line.
3. In the prompt, the person says the very words of the line, once, inside `<d>`. One
   person speaks: `The girl looks up and says in Brazilian Portuguese (S1): <d>[Portuguese]
   Você chegou bem na hora.</d> Then she stays silent.` No voice description is needed.

The line starts as the clip does. It is the only sound of the clip: no rain, no steps, no
music. Tell the person, and write `overall_soundscape: A very quiet scene with almost
inaudible room tone.` and `non_diegetic_music: N/A`.

To go on with another line, `extend` the video with a new audio of the same sample. A clip
without speech is made as usual, and has sounds of its own.

Scenes (`plan_scene`) do not take a ready line: make the clips with `run_workflow`, and join
them with `video.join`.
