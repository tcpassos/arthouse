# MiniMax H3 from references: a clip made around a line already recorded

For a character who must sound the same in every clip. The model's own speech has a new
voice each time.

1. Get the line from the `voice` package: `get_guide(package="voice")`. The same sample for
   every line of the character: `"@Mira"` when they have a voice in the elements.
2. Pass its generation_id in `speech`, with `seconds` at least half a second longer than
   the line (10 at most).
3. In `detailed_description`, the person says the very words of the line, once, inside
   `<d>`. One person speaks: `@Mira looks up and speaks. @Mira (S1) says in Brazilian
   Portuguese: <d>[Portuguese] Você chegou bem na hora.</d> Then @Mira closes the lips and
   stays silent.` No voice description is needed.

The line starts as the clip does. It is the only sound of the clip: no rain, no steps, no
music. Tell the person, and write `overall_soundscape: A very quiet scene with almost
inaudible room tone.` and `non_diegetic_music: N/A`.
