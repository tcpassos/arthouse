# MiniMax H3: voices off screen, singing, lines across a cut

The rest of the prompt stays as the guide says. All of this goes in
`integrated_multimodal_description`.

- **A voice off screen.** Use these words, and say right after that the lips stay closed:
  `The man (S1) says in an off-screen voiceover: <d>[English] I still remember that
  road.</d> while his lips remain completely closed.`
- **Singing** is written as speech, the lyrics inside `<d>`: `The woman with a clear, high
  voice (S1) sings slowly: <d>[English] Come home before the rain.</d>` Instruments and
  music the people in the scene hear go here too, not in `non_diegetic_music`.
- **Several people at once** share one mark: `The two children (S1,S2) shout together:
  <d>[English] Wait for us!</d>` Each keeps their own number in the other lines.
- **A line that crosses a cut:** put `<scenetrans>` where it breaks, in both parts, and say
  that the sound goes on: `The woman (S1) says: <d>[English] I kept the letter
  <scenetrans></d> [Shot 2] At 00:04.000, the camera cuts to the letter in the drawer. Her
  voice continues seamlessly across the cut: <d>[English] <scenetrans> all these
  years.</d>`
- **A line the end of the clip cuts off:** `<cutoff>` where it stops, inside `<d>`.
- Someone who never speaks has no (S) number.
