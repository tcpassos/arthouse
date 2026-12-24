---
name: generate-video
description: Turn an image into a video clip through the user's own ComfyUI, and make a clip longer. Use when the user asks to animate an image, make a video or a clip, or continue or change a video made earlier in the conversation.
---

# Make a video from an image

The `arthouse` MCP server lists the video workflows this machine can run and runs
them. A video starts from an image and grows clip by clip. You cannot watch a
video: every result comes with a contact sheet, four frames along the clip and then
its last frame, large. Judge the clip by it, and say so when something cannot be
told from still frames.

## Which way
- **One clip** (up to the length its guide gives), also from a start image to an end
  image, through an image at a moment inside it, or a loop: one `run_workflow` ("The loop" in the package's guide), also with
  someone from the elements. Cuts, or someone who comes back later: a scene.
- **Longer than one clip** ("10 s of her reading"): a scene, when `get_guide` says
  the package makes scenes ("A scene of several clips" in its guide). Otherwise one
  clip, then continue it.
- **"Go on" on a clip already made**: the workflow that continues a video ("The loop", point 5).
- **Cut or join finished videos**: `video.trim` / `video.join`.
- **More resolution**: two ways, so say which is which. Making it again at the model's
  larger size (a result's `draft` gives it and its time) has the most detail but is a
  new video, with other motion. `improve_video` keeps the video as it is.
- **Sharper or smoother**: `improve_video` with the video's id (a clip, a continued
  video, a scene's joined video) and `sharper` (a larger picture) and/or `smoother`
  (twice the frames a second), either or both. With neither it gives the options to
  offer as a numbered list: stop there, and run the one the user picks.
  A video made from an anime picture is made larger by the anime upscaler, which
  keeps the faces as drawn; any other by SeedVR2. Pass `look` only for an uploaded
  video, or when the user says the result looks wrong.

Who is in the video and where comes from its first image (or the elements' pictures,
or the prompt, as the workflow says). A LoRA of a
character goes on the image model, never on the video one. A LoRA the user brings for
the video model goes on it as the guide's "Other files for the model" says.

## Before the first clip
1. The user named a video model: go to 2 with it, whatever made the start image.
   Otherwise call `get_guide`: its "Video" part lists the video packages here
   and the order to choose by. Its "Extras" part lists
   tools that work on a clip already made (`video`: smoother, larger, cut, joined):
   they never make a clip, so never pick one as the video model. When there is none, say
   that this machine has no video model and stop. When it
   says a package or a workflow is not ready and names `install_package`, follow
   "Missing files" below.
2. Call `get_guide` with that `package`. It gives the workflows, what each one
   takes, how to write its prompt, and how to make, show and continue a clip or a
   scene. Follow it, and read the parts it names for what is asked.

## Another checkpoint in a model's place
Only when the user asks for it.
1. By link: `install_file` with `kind="model"`, the `package` and `use=true`; if it lists
   several files, show the ones that suit as numbered options with their size. Already
   installed: `use_file`.
2. Say its values. If the answer has `ask`, ask it once and keep the reply with `use_file`
   (`params`).
3. Offer one short clip. Only after it came out well, ask whether to delete the model used
   before (`remove_file`, first without `confirm`).

## Missing files
A file or a node a workflow needs comes only from `install_package`, with the package
the refusal or the guide names. Call it without `confirm`, tell the user what it
lists and how large it is, and confirm only after they agree. Never use `install_file`
for it, and never download a model or a node any other way or into another folder.
When it says arthouse cannot install here, or the disk has no room, tell the user
what it said and stop, even when ComfyUI runs on this same computer: never fetch it
with a shell, a script or the browser, nor look for ComfyUI's folders. The install runs in the background: tell the user it started
and stop. Run the workflow again when they ask; if it is refused again because the
install is still going, say so and stop.

