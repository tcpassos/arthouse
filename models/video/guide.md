# Working on a finished video

These workflows take a video that is already made and return a new one. None of
them takes a prompt: they change nothing in the scene.

- `video.trim`: keeps a piece. Use it to drop a bad ending before continuing a clip
  with `wan22.extend`, or to keep the best seconds.
- `video.join`: puts two videos one after the other. `wan22.extend` already returns
  the whole video; join is for clips made apart.
- `video.interpolate`: for a video that looks choppy. Wan makes 16 frames a second;
  this makes 32. It adds no detail. `model` picks the interpolator: RIFE (the
  default) is quick; FILM takes about 1.7 times as long and can smear less where
  things move fast between two frames. Try FILM when the person sees ghosts or smears on fast motion.
- `video.upscale`: a larger, sharper picture. It is the slowest of these: about
  half a minute for each second of video. It invents the detail it adds, so the
  smaller the source, the more it makes up: a clip made at 720 with `wan22`'s
  `resolution` needs only `scale` 1.5 for 1080p, and looks better than a 480 clip
  upscaled 2x. Keep `scale` 3 for small sources.
- `video.upscale_anime`: the same for anime, by a 31 MB upscaler that sharpens the
  lines and keeps the faces as drawn, where `video.upscale` redraws them (bigger
  eyes, lost freckles). `scale` up to 2. `improve_video` picks it on its own for a
  video made from an anime picture.

Order matters: trim and join first, then upscale, then interpolate, last of all.
Upscaling an interpolated video does twice the work and gives the frames that
interpolation made up a different detail from the real ones, which flickers.
Run them once the person is happy with the video: a video with more frames a
second cannot be continued with `wan22.extend`. Offer them; do not run them on
every clip.
