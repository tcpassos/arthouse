# Working on a finished video

These workflows take a video that is already made and return a new one. None of
them takes a prompt: they change nothing in the scene.

- `video.trim`: keeps a piece. Use it to drop a bad ending before continuing a clip
  with `wan22.extend`, or to keep the best seconds.
- `video.join`: puts two videos one after the other. `wan22.extend` already returns
  the whole video; join is for clips made apart.
- `video.interpolate`: for a video that looks choppy. Wan makes 16 frames a second;
  this makes 32. It adds no detail.
- `video.upscale`: a larger, sharper picture. It is the slowest of the four: about
  half a minute for each second of video.

Order matters. Trim and join first. Interpolate and upscale come last, once the
person is happy with the video: a video with more frames a second cannot be
continued with `wan22.extend`. Offer them; do not run them on every clip.
