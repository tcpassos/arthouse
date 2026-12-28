"""Model packages — one folder per model under `models/`.

A package is data: `model.yaml`, the workflow file(s) it names, and `guide.md`, with
its parts in `references/` when it has any (see arthouse.guide_parts).
The YAML declares how the model's ComfyUI workflow takes its inputs (slots), which
values the caller may tune (params) and which sizes are allowed. The guide tells the
agent how to write a prompt for this model; it is the only place that knowledge lives. Nothing here is Anima-specific;
everything Anima-specific lives in `models/anima/`.

Only fields that something actually reads are part of the schema: arthouse itself, or
(for `title`, `description`, `status` and `requirements`) the tools that list the
packages for a person choosing one, such as comfyforge. Loading validates
the whole package against its workflow, so a broken package fails at startup
with a precise message instead of at render time.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator, model_validator

from arthouse.render import control as control_mod
from arthouse import guide_parts, install
from arthouse.render import library as library_mod
from arthouse.render import slots


#: Slots every `generate` operation must declare.
REQUIRED_SLOTS = ("positive", "seed", "width", "height")

#: The operations on an earlier image a package may declare, with the strength each
#: uses when neither the package nor the caller says.
#:   inpaint  repaint the area the user marked, leave the rest untouched
#:   redraw   make the whole image again, starting from it
#:   upscale  enlarge it: by the package's upscale model, or a resize with the detail redone
EDIT_KINDS = {"inpaint": 1.0, "redraw": 0.6, "upscale": 0.35}
#: The key of the operation that changes an earlier image by a written instruction.
#: Unlike the kinds above it is not built from ComfyUI's own nodes: the package says
#: which file and which nodes do it (`Instruct`).
INSTRUCT = "instruct"
#: How `block_maps` names the `pose` of an `Instruct`.
INSTRUCT_POSE = "instruct.pose"
#: The key of the operation that makes the picture wider or taller and paints the new
#: area. Built from ComfyUI's own nodes like the kinds above, but with no strength:
#: the new area is always made from nothing.
EXPAND = "expand"
#: The operation that cuts the subject of an image out of its background. It runs no
#: sampler and is not built on the `generate` workflow (`Cutout`).
CUTOUT = "cutout"
UPSCALE_SCALE = 1.5
UPSCALE_MAX_SIDE = 2048

#: The key a workflow's single-file form is kept under in `ModelPackage.graphs`.
SINGLE = "@single"

#: A variant is named after its file, so the name allows what a file name stem does.
VARIANT_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


#: Files that hold weights, which ComfyUI lists in its model folders.
WEIGHTS = (".safetensors", ".pt", ".pth")


class PackageError(ValueError):
    """A model package that is missing, malformed, or inconsistent with its workflow."""


#: The names `run_workflow` takes beside a workflow's own inputs; no param may use one.
RESERVED_INPUTS = ("prompt", "negative_prompt", "seed", "size")

#: What a param's `type` may be, and the Python types its default may have.
PARAM_TYPES: dict[str, tuple[type, ...]] = {
    "text": (str,), "int": (int,), "float": (int, float), "bool": (bool,),
    "image": (), "video": (), "audio": (),
}

#: The types whose value is the generation_id of a file, which the call uploads.
MEDIA = ("image", "video", "audio")


class Cap(BaseModel):
    """`max` for a value while `param` is not `value`."""
    model_config = ConfigDict(extra="forbid")
    max: int | float
    param: str
    value: bool | int | float | str
    #: Why, in one sentence, for the caller who went above it.
    help: str | None = None


class Bypass(BaseModel):
    """At `value`, the nodes a param's slot names leave the graph: what read their
    first output reads what they got on `input`. A node from a custom node pack then
    costs nothing, not even the pack, while it is off."""
    model_config = ConfigDict(extra="forbid")
    value: bool | int | float | str
    input: str


class Within(BaseModel):
    """An audio that plays inside a clip: it lasts at most what `param` (a length in
    seconds) says, less `spare` seconds."""
    model_config = ConfigDict(extra="forbid")
    param: str
    spare: float = Field(ge=0, default=0)

    def needs(self, seconds: float) -> int:
        """The shortest clip, in whole seconds, that holds an audio of `seconds`."""
        return math.ceil(seconds + self.spare)


class Unless(BaseModel):
    """A choice that does not go with `param` at `value`."""
    model_config = ConfigDict(extra="forbid")
    param: str
    value: bool | int | float | str
    #: Why, in one sentence, for the caller who chose it anyway.
    help: str | None = None


class Preset(BaseModel):
    """What one value of a choice puts in the workflow: other values in other slots,
    over what the call or the package gave them (a recipe chosen by name)."""
    model_config = ConfigDict(extra="forbid")
    slots: dict[str, bool | int | float | str]
    unless: Unless | None = None


class ParamSpec(BaseModel):
    """A tunable value: where it enters the workflow, what it defaults to and what a
    caller may send for it. `generate` params need only `slot` and `default`; the rest
    describes an input of a workflow that `run_workflow` runs."""
    model_config = ConfigDict(extra="forbid")
    #: Where the value goes. None for a value the server places itself.
    slot: Any = None
    default: bool | int | float | str | None = None
    #: Read from `default` when there is one; needed when there is none.
    type: Literal["text", "int", "float", "bool", "image", "video", "audio"] | None = None
    #: The caller must send it. Only for a param with no default.
    required: bool = False
    min: int | float | None = None
    max: int | float | None = None
    #: The only values a caller may send: text, or whole numbers for an int param.
    allowed: list[StrictStr] | list[StrictInt] | None = None
    #: One sentence for the agent, shown with the workflow's inputs.
    help: str | None = None
    #: Limits on a `video` input. The first two are for an `audio` one too.
    min_seconds: float | None = Field(gt=0, default=None)
    max_seconds: float | None = Field(gt=0, default=None)
    fps: float | None = Field(gt=0, default=None)
    max_side: int | None = Field(ge=64, default=None)
    #: Another video input of the same workflow that this one must match in picture
    #: size and frames a second.
    like: str | None = None
    #: A lower `max` that holds unless another value is set to one value: steps above
    #: 12 only for a checkpoint without the speed-up, say.
    cap: Cap | None = None
    #: Take the slot's nodes out of the graph at one value (`nag` at 0, say).
    bypass: Bypass | None = None
    #: For an image, video or audio input the caller may leave out: the links it brings,
    #: "node.input" to the "node.output" it then reads. The nodes that serve only this
    #: input wait in the workflow, and leave it in a call that does not reach them.
    wires: dict[str, str] | None = None
    #: Limits on an `audio` input against another value of the call.
    within: Within | None = None
    #: The marks the prompt puts around the words an `audio` input says.
    quoted_in: tuple[str, str] | None = None
    #: Where the words an `audio` input says go (see `Output.transcript`). An audio
    #: whose words arthouse does not know is refused.
    transcript_slot: Any = None
    #: For an `audio` input that is the voice to speak in: it also takes the mention of a
    #: character of the elements ("@Mira"), whose voice it then is.
    voice_sample: bool = False
    #: For a param of `allowed` values: what some of them put in other slots. A
    #: workflow of a package continues a video with the value that made it.
    sets: dict[str, Preset] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ParamSpec:
        value = self.default
        if self.type is None:
            if value is None:
                raise ValueError("a param with no 'default' needs a 'type'")
            self.type = ("bool" if isinstance(value, bool) else "int" if isinstance(value, int)
                         else "float" if isinstance(value, float) else "text")
        elif value is not None:
            kinds = PARAM_TYPES[self.type]
            if not kinds:
                raise ValueError(f"a param of type '{self.type}' takes no 'default'")
            if not isinstance(value, kinds) or (isinstance(value, bool) and self.type != "bool"):
                raise ValueError(f"default {value!r} is not of type '{self.type}'")
        if self.required and value is not None:
            raise ValueError("a param with a 'default' cannot be 'required'")
        numeric = self.type in ("int", "float")
        if (self.min is not None or self.max is not None) and not numeric:
            raise ValueError("'min' and 'max' are for a param of type int or float")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("'min' is above 'max'")
        if self.allowed is not None:
            kind = str if self.type == "text" else int if self.type == "int" else None
            if kind is None or not self.allowed or not all(
                    isinstance(one, kind) and not isinstance(one, bool) for one in self.allowed):
                raise ValueError("'allowed' is a list of at least one value, text for a "
                                 "param of type text or whole numbers for one of type int")
            if value is not None and value not in self.allowed:
                raise ValueError(f"default {value!r} is not among 'allowed'")
        if numeric and value is not None and (
                (self.min is not None and value < self.min)
                or (self.max is not None and value > self.max)):
            raise ValueError(f"default {value!r} is outside 'min' and 'max'")
        if self.sets is not None and (not self.allowed
                                      or not set(self.sets) <= {str(one) for one in self.allowed}):
            raise ValueError("'sets' is for a param with 'allowed', keyed by its values")
        if self.type != "video" and (self.fps, self.max_side) != (None, None):
            raise ValueError("'fps' and 'max_side' are for a param of type video")
        if self.type not in ("video", "audio") and (self.min_seconds, self.max_seconds) != (None, None):
            raise ValueError("'min_seconds' and 'max_seconds' are for a param of type video or audio")
        if self.type != "audio" and (self.within, self.quoted_in, self.transcript_slot) != (None,) * 3:
            raise ValueError("'within', 'quoted_in' and 'transcript_slot' are for a param of type audio")
        if self.voice_sample and self.transcript_slot is None:
            raise ValueError("'voice_sample' is for an audio param with a 'transcript_slot'")
        if self.wires is not None and (self.type not in MEDIA or self.required):
            raise ValueError("'wires' is for an image, video or audio param that is not required")
        return self

    def coerce(self, value: Any) -> int | float | str:
        """Cast a caller-supplied value to the default's type (bool is never numeric)."""
        kind = type(self.default)
        if isinstance(value, bool) or (kind is not str and isinstance(value, str)):
            raise ValueError(f"expected {kind.__name__}, got {value!r}")
        return kind(value)


class WireTarget(BaseModel):
    """A linked input of the workflow: the one node of `class_type` (and `title`, when
    several share the type) and the name of its input."""
    model_config = ConfigDict(extra="forbid")
    class_type: str
    input: str
    title: str | None = None


class Anchors(BaseModel):
    """Where the operations that work on an earlier image (`EDIT_KINDS`) enter the
    `generate` workflow. The defaults fit a workflow with one KSampler, one VAEDecode
    and one SaveImage; a workflow built differently names its own nodes here."""
    model_config = ConfigDict(extra="forbid")
    #: The sampler input that takes the empty latent: the earlier image goes in here.
    latent: WireTarget = WireTarget(class_type="KSampler", input="latent_image")
    #: The sampler input that takes the model.
    model: WireTarget = WireTarget(class_type="KSampler", input="model")
    #: An input wired from the VAE, to encode the earlier image with the same one.
    vae: WireTarget = WireTarget(class_type="VAEDecode", input="vae")
    #: The input of the output node that takes the finished image.
    image: WireTarget = WireTarget(class_type="SaveImage", input="images")
    #: The slot holding how much of the image the sampler redoes (0 to 1).
    denoise: Any = Field(default_factory=lambda: {"class_type": "KSampler", "input": "denoise"})


class Output(BaseModel):
    """What a workflow run by `run_workflow` produces, and the node that saves it."""
    model_config = ConfigDict(extra="forbid")
    node: str
    type: Literal["video", "image", "audio"]
    #: For an audio of someone speaking: the param that holds the words, kept with the
    #: audio for the workflows that need them.
    transcript: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Output:
        if self.transcript is not None and self.type != "audio":
            raise ValueError("'transcript' is for an output of type audio")
        return self


class ReferenceLoader(BaseModel):
    """The node that loads one picture, and its input that takes the file's name."""
    model_config = ConfigDict(extra="forbid")
    class_type: str
    input: str
    output: int = Field(ge=0, default=0)


class ReferenceInput(BaseModel):
    """The node that reads the pictures, and the name of its input for each one: `{i}` is
    the picture's place, from 0."""
    model_config = ConfigDict(extra="forbid")
    class_type: str
    input: str

    @field_validator("input")
    @classmethod
    def _counts(cls, value: str) -> str:
        if value.count("{i}") != 1:
            raise ValueError("input holds {i} once, for the picture's place")
        return value


class ReferenceText(BaseModel):
    """Words arthouse puts in the prompt, beside a mark the caller writes: before it, or
    right after it (in place of the space there). `{define}` and `{keep}` are the lines of
    every picture (see `References`)."""
    model_config = ConfigDict(extra="forbid")
    before: str | None = Field(default=None, min_length=1)
    after: str | None = Field(default=None, min_length=1)
    put: str = Field(min_length=1)

    @model_validator(mode="after")
    def _one_place(self) -> ReferenceText:
        if (self.before is None) == (self.after is None):
            raise ValueError("a text goes `before` or `after` one mark")
        return self

    @property
    def mark(self) -> str:
        return self.before or self.after or ""


class References(BaseModel):
    """For a workflow that makes a clip from the pictures of the elements its prompt names
    (@Name). The workflow file holds no picture: for each one of a run, a `loader` node is
    added and linked to `into`. In the prompt sent, a mention becomes `name`, and `text`
    says who is in which picture. In `name`, `define` and `keep`, `{n}` is the picture's
    number, from 1."""
    model_config = ConfigDict(extra="forbid")
    loader: ReferenceLoader
    into: ReferenceInput
    #: The most pictures one run takes, one for each element.
    max: int = Field(ge=1)
    name: str
    #: One line for each picture. `{look}` is the element in words.
    define: str
    #: What is kept of the picture, by the element's kind. A kind that is not here never
    #: goes in by its picture.
    keep: dict[Literal["character", "place", "object"], str] = Field(min_length=1)
    text: list[ReferenceText] = Field(min_length=1)
    #: Marks the prompt must have, beside `prompt_fields` and the ones of `text`.
    needs: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)
    #: What the caller must not write (any case): what arthouse puts in itself, and what
    #: the form does not cover.
    reserved: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)
    #: How a kind is defined when its words are a list ("amber eyes, silver hair") and not
    #: a noun with its article ("a woman with..."), so that the line reads as a sentence.
    listed: dict[Literal["character", "place", "object"], str] = Field(default_factory=dict)
    #: Where the words of an element without a picture go in: before this field.
    words_before: str | None = Field(default=None, min_length=1)

    @field_validator("name", "define")
    @classmethod
    def _numbered(cls, value: str) -> str:
        if "{n}" not in value:
            raise ValueError("it holds {n}, the picture's number")
        return value


class Operation(BaseModel):
    """One workflow and the slots that drive it. `generate` is the image workflow the
    image tools are built on. Any other is run by name through `run_workflow` and says
    what it produces in `output`."""
    model_config = ConfigDict(extra="forbid")
    workflow: str
    #: Optional UI-format workflow, re-supplied as EXTRA_PNGINFO for nodes that read
    #: widgets from it at render time (e.g. WidgetToString) and crash without it.
    ui_workflow: str | None = None
    #: One sentence on what the workflow does, for the agent choosing one.
    description: str | None = None
    slots: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    #: Named allowed sizes -> [width, height]. The first entry is the default.
    sizes: dict[str, tuple[int, int]] = Field(default_factory=dict)
    anchors: Anchors = Field(default_factory=Anchors)
    output: Output | None = None
    #: The same workflow for a single-file checkpoint (model, text encoder and VAE in
    #: one file, loaded whole), used while one is chosen with `use_file`. Its node ids
    #: match the main workflow's where they do the same thing, so the package's params
    #: land in it; a param whose nodes it lacks does not apply to it.
    single: str | None = None
    #: For a workflow that follows the pictures of the elements its prompt names.
    references: References | None = None


class Upscaler(BaseModel):
    """The upscale model `upscale` enlarges an image with (run by ComfyUI's own
    `ImageUpscaleWithModel`), in place of a plain resize. With one, `upscale` keeps the
    picture as it is unless the caller passes a strength, which also redraws the detail."""
    model_config = ConfigDict(extra="forbid")
    #: The ComfyUI model folder that holds `file`.
    folder: str = "upscale_models"
    file: str

    @model_validator(mode="after")
    def _names_a_file(self) -> Upscaler:
        _check_file(self.folder, self.file)
        return self

    def files(self) -> list[tuple[str, str]]:
        return [(self.folder, self.file)]


class Edit(BaseModel):
    """An operation on an earlier image, built on the `generate` workflow: the same
    model, prompt slots and params, with the image put in at `anchors`. Its key under
    `operations` says which one it is (`EDIT_KINDS`)."""
    model_config = ConfigDict(extra="forbid")
    #: How much of the image the sampler redoes when the caller does not say: 1
    #: replaces it, a low value stays close to it.
    strength: float | None = Field(gt=0, le=1, default=None)
    #: `upscale` only: how many times larger, and the longest side it may reach.
    scale: float | None = Field(gt=1, le=4, default=None)
    max_side: int | None = Field(ge=64, default=None)
    #: `upscale` only: the model that enlarges the image (see `Upscaler`). Without one
    #: the image is resized and `strength` of it redrawn.
    upscaler: Upscaler | None = None


class Expand(BaseModel):
    """Making an earlier image wider or taller, built on the `generate` workflow like
    an `Edit`: the old picture is kept and the new area is painted to go with it."""
    model_config = ConfigDict(extra="forbid")
    #: The largest image it makes, in pixels (width times height).
    max_pixels: int = Field(gt=0)
    #: How much of the new area is painted anew. Below 1, the stretched edge it is
    #: filled with still guides the model: for one that draws a second subject there.
    strength: float = Field(gt=0, le=1, default=1.0)


class Cutout(BaseModel):
    """Cutting the subject of an earlier image out of its background: the file that
    finds the subject. arthouse builds the graph from ComfyUI's own nodes (see
    `render.edit.cutout_graph`); the image model takes no part."""
    model_config = ConfigDict(extra="forbid")
    #: The ComfyUI model folder that holds `file`.
    folder: str
    file: str

    @model_validator(mode="after")
    def _names_a_file(self) -> Cutout:
        _check_file(self.folder, self.file)
        return self

    def files(self) -> list[tuple[str, str]]:
        return [(self.folder, self.file)]


class LoaderInsert(BaseModel):
    """One loader node per list item. Input names are the node's, not arthouse's."""
    model_config = ConfigDict(extra="forbid")
    class_type: str
    name_input: str
    strength_input: str
    model_input: str
    output: int = Field(ge=0, default=0)
    #: One wire, or two for a model that comes as a high-noise and a low-noise file:
    #: the first is the high-noise chain, the second the low-noise one.
    into: WireTarget | list[WireTarget]
    #: Every other input that reads the same wire as `into` reads the stack too: one
    #: model that two samplers share (LTX's two stages), say.
    shared: bool = False

    @model_validator(mode="after")
    def _one_or_two_wires(self) -> LoaderInsert:
        if isinstance(self.into, list) and len(self.into) != 2:
            raise ValueError("'into' as a list names two wires: high noise, then low noise")
        return self

    @property
    def wires(self) -> list[WireTarget]:
        return self.into if isinstance(self.into, list) else [self.into]


class NodeSource(BaseModel):
    """A custom node repository, as `install_node` takes it."""
    model_config = ConfigDict(extra="forbid")
    url: str
    ref: str | None = None
    subdir: str | None = None


class ModelFolder(BaseModel):
    """A model that comes as a folder of files, which a node takes by the folder's name.

    Its files are entries of the comfyforge config with `folder` as their category, each
    with its sha256. A node may offer the name whether or not the files are there (it
    downloads them itself, unpinned), so arthouse looks for them (server._object_info)."""
    model_config = ConfigDict(extra="forbid")
    #: The node type and its input that takes the name.
    node: str
    input: str
    name: str
    #: From ComfyUI's models folder on, starting with a folder ComfyUI lists
    #: (`GET /models/<kind>`): `tts/VoxCPM/VoxCPM2`.
    folder: str = Field(pattern=r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)+$")
    #: Its files, by name. Filled by `load_package` from the config.
    files: list[str] = Field(default_factory=list, exclude=True)

    @property
    def kind(self) -> str:
        return self.folder.partition("/")[0]

    @property
    def inside(self) -> str:
        """The folder from the one ComfyUI lists on."""
        return self.folder.partition("/")[2]

    @property
    def weights(self) -> list[str]:
        """The weight files, as ComfyUI lists them. It does not list the others."""
        return [f"{self.inside}/{name}" for name in self.files if name.endswith(WEIGHTS)]


class Loader(BaseModel):
    """The node that loads the files of one extension of a library kind, in place of
    the workflow's own loader: a GGUF file in place of a safetensors one, say."""
    model_config = ConfigDict(extra="forbid")
    class_type: str
    #: The input that takes the file. Absent: the same name as in the workflow's node.
    input: str | None = None
    #: The ComfyUI folder name these files are listed under (`GET /models/<list>`),
    #: when ComfyUI lists them apart from the kind's own folder.
    list: str | None = None
    #: The custom node that brings `class_type`, for a ComfyUI that lacks it.
    node: NodeSource | None = None


class BlockMap(BaseModel):
    """Where the blocks of a smaller model went in a larger one made from it, for a
    LoRA of the smaller one to be renumbered for the larger: block `i` of the `from`
    model is block `map[i]` of the `to` model. Anima-2.9B, say, put 12 new blocks
    between the 28 of Anima."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    source: int = Field(alias="from", gt=0)
    target: int = Field(alias="to", gt=0)
    map: list[int]
    #: The controls that still work on the larger model (None: all of them). A
    #: control trained on the smaller one can change nothing there, with no error:
    #: an element it would follow goes by its words instead. The `pose` of `instruct`
    #: is one of them, as `INSTRUCT_POSE`.
    controls: list[str] | None = None

    @model_validator(mode="after")
    def _a_map_of_the_blocks(self) -> BlockMap:
        if self.target <= self.source:
            raise ValueError("block_maps: 'to' must be more blocks than 'from'")
        if len(self.map) != self.source:
            raise ValueError(f"block_maps: the map must name {self.source} blocks")
        if any(b <= a for a, b in zip(self.map, self.map[1:])) or self.map[0] < 0 \
                or self.map[-1] >= self.target:
            raise ValueError("block_maps: the map must go up, from 0 to below 'to'")
        return self


class Forms(BaseModel):
    """The words that tell apart, in a file's name, two forms of one model whose weights
    look the same (an image-to-video build and a reference one, say)."""
    model_config = ConfigDict(extra="forbid")
    own: list[str] = Field(min_length=1)
    other: list[str] = Field(min_length=1)
    #: The words of a file that is both forms at once (a "hybrid"), and the package that
    #: runs the other one.
    both: list[str] = Field(default_factory=list)
    both_in: str | None = None
    #: Why the other form does not work here, in one sentence.
    help: str

    @staticmethod
    def _said(words: list[str], text: str) -> str | None:
        low = text.lower().replace("_", " ")
        return next((w for w in words
                     if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", low)), None)

    def both_forms(self, name: str, page: str = "") -> bool:
        """Whether a file's name, or its page's title, says it is both forms at once."""
        return self._said(self.both, f"{name} {page}") is not None

    def other_in(self, name: str, page: str = "") -> str | None:
        """The word that says a file is only of the other form, or None."""
        if self._said(self.own, name) or self.both_forms(name, page):
            return None
        return self._said(self.other, name)


class LibraryEntry(BaseModel):
    """A ComfyUI model folder the agent may pick from.

    `param` is the render param that receives a chosen file. Without `insert`, that
    param is an existing workflow slot (a single filename). With `insert`, the param
    is a list of `{name, strength}` and the nodes exist only for that one render.
    """
    model_config = ConfigDict(extra="forbid")
    folder: str
    param: str
    strength_default: float = 1.0
    insert: LoaderInsert | None = None
    #: For a model that comes as two files: the param of the second, low-noise one.
    pair: str | None = None
    #: The largest file `install_file` downloads for this kind, in MB. Absent means
    #: the server's own limit (ARTHOUSE_INSTALL_MAX_MB).
    max_mb: int | None = Field(default=None, gt=0)
    #: Other formats of this kind and the node that loads each, by extension (".gguf").
    loaders: dict[str, Loader] = Field(default_factory=dict)
    #: The kind is a single-file checkpoint: choosing one runs each workflow's
    #: `single` form (see `Operation.single`).
    single: bool = False
    #: File name -> Civitai model version id, for files the package's own config
    #: installs (its default model). Files installed by `install_file` are recorded
    #: by arthouse itself. Used to link a generated image to its resources on Civitai.
    civitai_versions: dict[str, int] = Field(default_factory=dict)
    #: For a LoRA kind: how to renumber a LoRA made for a model with fewer blocks
    #: than the one a render uses (see `BlockMap`).
    block_maps: list[BlockMap] = Field(default_factory=list)
    #: For a model that comes in two forms only a file's name tells apart.
    forms: Forms | None = None
    #: The part of the guide (`references/<guide>.md`) about files of this kind. It goes
    #: out with the result of `install_file` and `use_file`, and of `list_library` for a
    #: LoRA kind, so the chat has it without asking.
    guide: str | None = None

    @model_validator(mode="after")
    def _folder_is_one_segment(self) -> LibraryEntry:
        if not self.folder.isascii() or not all(c.isalnum() or c in "_-" for c in self.folder):
            raise ValueError(f"folder '{self.folder}' must be a single ComfyUI model-folder name")
        if not self.param:
            raise ValueError("param is required")
        if self.block_maps and self.insert is None:
            raise ValueError("block_maps is for a LoRA kind (one with `insert`)")
        for ext in self.loaders:
            if not re.fullmatch(r"\.[a-z0-9]+", ext) or ext == ".safetensors":
                raise ValueError(f"loaders: '{ext}' is not another file extension, such as .gguf")
        return self

    def extensions(self) -> tuple[str, ...]:
        """The file extensions this kind takes."""
        return (".safetensors", *self.loaders)


def _check_file(folder: str, file: str) -> None:
    if not folder.isascii() or not all(c.isalnum() or c in "_-" for c in folder):
        raise ValueError(f"folder '{folder}' must be a single ComfyUI model-folder name")
    if not file or any(part in ("", ".", "..") for part in file.replace("\\", "/").split("/")):
        raise ValueError("file must be a name ComfyUI lists, not a path")


class ModelFile(BaseModel):
    """A file in one of ComfyUI's model folders."""
    model_config = ConfigDict(extra="forbid")
    folder: str
    file: str

    @model_validator(mode="after")
    def _is_a_listed_file(self) -> ModelFile:
        _check_file(self.folder, self.file)
        return self


class AlsoWire(BaseModel):
    """Another wire of the workflow a control replaces, and the node of its piece
    whose output goes there."""
    model_config = ConfigDict(extra="forbid")
    node: str
    output: int = Field(ge=0, default=0)
    #: One wire, or two for a model that comes as a high-noise and a low-noise file:
    #: the first is the high-noise chain, the second the low-noise one.
    into: WireTarget | list[WireTarget]
    #: Every other input that reads the same wire as `into` reads the stack too: one
    #: model that two samplers share (LTX's two stages), say.
    shared: bool = False

    @model_validator(mode="after")
    def _one_or_two_wires(self) -> LoaderInsert:
        if isinstance(self.into, list) and len(self.into) != 2:
            raise ValueError("'into' as a list names two wires: high noise, then low noise")
        return self

    @property
    def wires(self) -> list[WireTarget]:
        return self.into if isinstance(self.into, list) else [self.into]


class Control(BaseModel):
    """A way to make a new image follow an earlier one (see `render.control`): the
    file that does it and the nodes put on the model wire for a render that asks."""
    model_config = ConfigDict(extra="forbid")
    #: The ComfyUI model folder that holds `file`.
    folder: str
    file: str
    #: What the new image takes from the one followed: its shapes (lines, depth, a
    #: pose) or its look (who is in it, how it is drawn). See `render.technique`.
    copies: Literal["shape", "look"] = "shape"
    #: How strongly the image is followed when the caller does not say.
    strength: float = Field(gt=0, le=2, default=1.0)
    #: The same for a drawing the user made (see the `sketch` tool), which has no
    #: detail to follow too closely. Omit for a control that cannot follow a drawing.
    drawing_strength: float | None = Field(gt=0, le=2, default=None)
    #: Whether the lines of a drawing are made thin before it goes in, for a file
    #: that paints a thick line into the image instead of following it.
    thin_drawing: bool = False
    #: The picture of a mannequin's pose (see the `edit_pose` tool) that `file` follows:
    #: its outline and creases, its shaded body or its skeleton. It needs nothing taken
    #: out of it, so `extract` is left out. Omit for a control that follows no such pose.
    guide: Literal["line", "mesh", "openpose"] | None = None
    #: The most people a pose followed by `guide` may have.
    people: int = Field(ge=1, le=2, default=1)
    #: Other files `nodes` name outright: the model that reads the picture, say.
    needs: list[ModelFile] = Field(default_factory=list)
    nodes: dict[str, dict[str, Any]]
    #: The node of `nodes` that turns a picture into what the file expects. It is left
    #: out, with the nodes only it reads, when the image followed is a drawing or a pose
    #: of the user's. Omit when there is none.
    extract: str | None = None
    into: WireTarget = WireTarget(class_type="KSampler", input="model")
    #: Other wires replaced along with the model one: the prompt, for a control that
    #: goes in through the text encoder.
    also: list[AlsoWire] = Field(default_factory=list)

    @model_validator(mode="after")
    def _nodes_can_be_placed(self) -> Control:
        _check_file(self.folder, self.file)
        control_mod.check_nodes(self.nodes, self.extract)
        if control_mod.second(self) and (self.extract or self.drawing_strength is not None
                                         or self.guide is not None):
            raise ValueError("a control that reads '$second_image' follows no drawing or pose: "
                             "no 'extract', 'drawing_strength' or 'guide'")
        for extra in self.also:
            if extra.node not in self.nodes or extra.node == self.extract:
                raise ValueError(f"'also' names a node of 'nodes' that is always placed, "
                                 f"not '{extra.node}'")
        return self

    def files(self, *, ready: bool = False) -> list[tuple[str, str]]:
        """Every (folder, file) a render with this control loads; with `ready` (see
        `control.placed`), without the ones only the nodes left out read."""
        keys = control_mod.placed(self, ready=ready)
        out = control_mod.used({k: n for k, n in self.nodes.items() if k not in keys})
        needed = control_mod.used({key: self.nodes[key] for key in keys})
        return [(self.folder, self.file), *((n.folder, n.file) for n in self.needs
                                            if n.file not in out or n.file in needed)]


class Instruct(BaseModel):
    """Changing an earlier image by a written instruction ("make the car blue"), with
    no area marked: the file that does it and the nodes put on the `generate` workflow
    for that one run. `nodes`, `into` and `also` are as for a `Control`; `$image` is
    the earlier image and `$prompt` the instruction. A model that reads the
    instruction where it reads any prompt uses no `$prompt`: it goes there anyway."""
    model_config = ConfigDict(extra="forbid")
    folder: str
    file: str
    needs: list[ModelFile] = Field(default_factory=list)
    nodes: dict[str, dict[str, Any]]
    into: WireTarget = WireTarget(class_type="KSampler", input="model")
    also: list[AlsoWire] = Field(default_factory=list)
    #: The largest image it takes, in pixels (width times height).
    max_pixels: int = Field(gt=0)
    #: Params of `generate` the run takes in place of the earlier image's own, such as
    #: a cfg the edit file was made for. A value the caller passes still wins. No file
    #: params: the run keeps the model the image was made with.
    params: dict[str, Any] = Field(default_factory=dict)
    #: What gives the person in the image the pose of a mannequin (`edit_pose`): a second
    #: piece on the model wire, over the nodes above, for a run that names a pose. Its
    #: `guide` is required, and its files are asked for only by such a run.
    pose: Control | None = None
    #: There is no node to leave out, as a control has for a drawing.
    extract: None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _nodes_can_be_placed(self) -> Instruct:
        _check_file(self.folder, self.file)
        control_mod.check_nodes(self.nodes)
        if control_mod.SECOND in control_mod.used(self.nodes):
            raise ValueError("an instruct reads one image: no '$second_image'")
        for extra in self.also:
            if extra.node not in self.nodes:
                raise ValueError(f"'also' names a node of 'nodes', not '{extra.node}'")
        if self.pose is not None and (self.pose.guide is None or self.pose.also):
            raise ValueError("the 'pose' of an instruct names the 'guide' it follows, and "
                             "replaces no wire but the model's (no 'also')")
        return self

    def files(self) -> list[tuple[str, str]]:
        """Every (folder, file) a run of it loads."""
        return [(self.folder, self.file), *((n.folder, n.file) for n in self.needs)]


class RanOn(BaseModel):
    """The card and the system RAM the model ran with, without failing: a real machine, or
    a larger one with the rest of its memory held."""
    model_config = ConfigDict(extra="forbid")
    vram_gb: int = Field(gt=0)
    ram_gb: int = Field(gt=0)


class Requirements(BaseModel):
    """What a machine needs to run this model. Read by whoever provisions one (the
    comfyforge plugin, through models/index.json), so it never has to guess sizes."""
    model_config = ConfigDict(extra="forbid")
    min_vram_gb: int = Field(gt=0)
    #: ComfyUI keeps in RAM what the card has no room for, so a larger card needs less
    #: RAM: the machines it was measured on, smallest card first. Leave it out when RAM
    #: is not what limits it.
    ran_on: list[RanOn] | None = Field(default=None, min_length=1)
    #: About how much VRAM the whole model takes on a card with room for it. An estimate,
    #: to show how much of it a smaller card leaves in RAM; `min_vram_gb` and `ran_on`
    #: are what a machine is chosen by.
    full_vram_gb: int | None = Field(gt=0, default=None)
    container_disk_gb: int = Field(gt=0)
    volume_gb: int = Field(gt=0)
    #: A comfyforge config, next to model.yaml, listing the custom nodes and model
    #: files this package's workflows need.
    comfyforge_config: str | None = None

    @model_validator(mode="after")
    def _measures_agree(self) -> "Requirements":
        if self.full_vram_gb and self.full_vram_gb < self.min_vram_gb:
            raise ValueError("full_vram_gb is the whole model, never less than min_vram_gb")
        rows = self.ran_on or []
        if rows and rows[0].vram_gb != self.min_vram_gb:
            raise ValueError("ran_on starts at min_vram_gb, the smallest card it ran on")
        for small, large in zip(rows, rows[1:]):
            if large.vram_gb <= small.vram_gb or large.ram_gb >= small.ram_gb:
                raise ValueError("each row of ran_on has a larger card and less RAM than the one before")
        return self


class RequirementsOverride(BaseModel):
    """The requirements a variant changes. What it leaves out is the package's."""
    model_config = ConfigDict(extra="forbid")
    min_vram_gb: int | None = Field(gt=0, default=None)
    ran_on: list[RanOn] | None = Field(default=None, min_length=1)
    full_vram_gb: int | None = Field(gt=0, default=None)
    container_disk_gb: int | None = Field(gt=0, default=None)
    volume_gb: int | None = Field(gt=0, default=None)
    comfyforge_config: str | None = None


class Variant(BaseModel):
    """Another file of the same model the package knows: the param defaults that go
    with it (the file name itself, and whatever else must change with it, such as
    steps) and what a machine needs to run it. The workflow, the guide and the sizes
    stay the package's. Name a variant after its file, not with a label of its own."""
    model_config = ConfigDict(extra="forbid")
    params: dict[str, int | float | str] = Field(default_factory=dict)
    requirements: RequirementsOverride | None = None


class BaseModels(BaseModel):
    """What the pages of this model's files say they are for: the base model names
    Civitai gives (`baseModel`) and the Hugging Face repositories a model card names
    as its `base_model`. A file whose page names another base model was made for
    another model; one whose page names none of these, nothing is known of."""
    model_config = ConfigDict(extra="forbid")
    civitai: list[str] = Field(default_factory=list)
    huggingface: list[str] = Field(default_factory=list)


class TimelineOps(BaseModel):
    """Which operation of the package makes each kind of block of a scene."""
    model_config = ConfigDict(extra="forbid")
    #: Starts at an image and ends free; starts at one image and ends at another; the
    #: same image at both ends; continues the block before; starts from the prompt.
    image: str
    image_end: str | None = None
    loop: str | None = None
    continue_: str | None = Field(default=None, alias="continue")
    text: str | None = None
    #: What continues the block before when `continue` cannot run here (its files or
    #: nodes are missing): a plainer continuation, from the last frame.
    continue_fallback: str | None = None


class Timeline(BaseModel):
    """What the scene editor (`plan_scene`) may do with this model. The page reads it,
    so nothing about a model is fixed in the page."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    #: The longest block one generation makes, and the frame rate of what it makes.
    max_seconds: float = Field(gt=0)
    fps: float = Field(gt=0)
    ops: TimelineOps
    #: How a block that continues the one before carries it on: `svi` (its last
    #: frames and its first, for faces and colours), `last_frames` (its last frames)
    #: or `last_frame` (its last frame only, like a start image).
    carries: Literal["svi", "last_frames", "last_frame"] = "last_frame"
    #: Frames of the new clip blended over the end of the video it continues
    #: (extend_svi: 5). The video before loses that many frames in the scene.
    blend_frames: int = Field(default=0, ge=0)
    #: The param that sets the size, its default and the values it takes.
    size_param: str | None = None
    size_default: int | float | None = None
    size_allowed: list[int | float] = Field(default_factory=list)
    #: Whether the clips have sound.
    audio: bool = False
    #: Where a structured prompt goes on from the description to its other fields (h3:
    #: "overall_soundscape:"). The scene's style and an element's look go in before it
    #: when a block's prompt has it, else at the end.
    words_before: str | None = Field(default=None, min_length=1)
    #: How the prompt of a block says that a character says a line (h3): `{who}` and
    #: `{text}` are put in, after what happens and before the scene's style. The operations
    #: that take the line as an audio (`quoted_in`) are the ones whose blocks may have it.
    speech: str | None = None
    #: The workflow that shows an image at a moment inside the clip, not at its start.
    #: Run with `run_workflow`: no block of a scene uses it.
    image_at: str | None = None
    #: The pace (the operations' `motion` value) a new scene gets when none is given.
    motion_default: str | None = None
    #: The longest block an operation makes in a scene, where it is less than what
    #: the operation takes (lengths not yet measured in a scene's use of it).
    op_max_seconds: dict[str, float] = Field(default_factory=dict)
    #: Minutes one draft clip of `max_seconds` from an image (the `image` operation, at
    #: the draft's size and pace) took on a 48 GB card (A40), the model's loading included: what `get_guide` tells the chat when it chooses among video
    #: models. Absent: not measured.
    draft_minutes: float | None = Field(default=None, gt=0)

    @field_validator("speech")
    @classmethod
    def _speech_has_its_parts(cls, value: str | None) -> str | None:
        if value is not None and not ("{who}" in value and value.count("{text}") == 1):
            raise ValueError("speech says where {who} and {text} (once) go")
        return value

    @property
    def end_frame(self) -> bool:
        return self.ops.image_end is not None


class Draft(BaseModel):
    """What a draft is with this package: what a call that leaves the size and pace out
    is made with."""
    model_config = ConfigDict(extra="forbid")
    #: The input that sets the size: its default is the draft's (480 against 720).
    size_param: str | None = None
    #: The larger size to offer once a draft is shown, and about how many times as long
    #: as the draft it takes. Absent: none is offered.
    larger: int | float | None = Field(default=None, gt=0)
    larger_times: float | None = Field(default=None, ge=1)
    #: The value a call that leaves an input out gets, when it can run (the pace
    #: `natural`); else the input's default. Not for a call that continues a video,
    #: which keeps the video's own.
    prefer: dict[str, str] = Field(default_factory=dict)


class Suggestion(BaseModel):
    """One starter prompt a chat can offer on an empty conversation."""
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    detail: str = ""
    prompt: str = Field(min_length=1)


class Follow(BaseModel):
    """How an element of the scene (see `elements`) keeps its picture on this model: the
    control that follows it and, when it is not the control's own, how strongly."""
    model_config = ConfigDict(extra="forbid")
    control: str
    strength: float | None = Field(gt=0, le=2, default=None)


#: What an element follows when the package does not say: its own control, by name.
DEFAULT_FOLLOWS = {"character": "character", "style": "style"}


class Choose(BaseModel):
    """What the chat reads to choose among image models, or among video models that
    make scenes, when the user names none. Short phrases, not categories, so a new
    model needs no code. Shown by `get_guide`."""
    model_config = ConfigDict(extra="forbid")
    #: What the model does best ("anime illustration, known anime characters").
    good_at: str = Field(min_length=1)
    #: What it does poorly; the chat avoids it there and says so when it has no other.
    weak_at: str | None = None
    #: Who it draws from their name alone ("anime, manga and game characters"). Absent:
    #: nobody; a character is described in words or follows a picture.
    knows_by_name: str | None = None


class ModelPackage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    #: Shown to a person choosing a package (comfyforge's editor, the README table).
    #: `title` is the model's display name; `description` is one sentence on what the
    #: chat can make with it. What the package can do is read from `operations`.
    title: str | None = None
    description: str | None = None
    #: `tested`: rendered end to end on a real ComfyUI. `experimental`: not yet.
    status: Literal["tested", "experimental"] = "experimental"
    #: For a package of tools that works on what the models make, or on a file the
    #: person brings, instead of making pictures or clips itself: `image` or `video`.
    #: It is shown as an extra of the models of that kind, never as a model to choose.
    #: Absent for a model.
    works_on: Literal["image", "video"] | None = None
    #: Whether the model takes a negative prompt (requires a `negative` slot).
    negative: bool = False
    #: Name of the tag vocabulary this model was trained on (`danbooru`). Its tag
    #: tools are served by the mcp-danbooru server, not by arthouse. Omit it for a model
    #: prompted in plain language only.
    vocabulary: str | None = None
    #: `anime` for a model that draws anime: a video made from its pictures is
    #: improved with the anime upscaler (arthouse.finishing). Omit it otherwise.
    look: Literal["anime"] | None = None
    #: For an image model, or a video model with a `timeline`: how the chat chooses it
    #: among several (see `Choose`). A video model has it only for what a comparison
    #: with the others showed.
    choose: Choose | None = None
    #: `generate` is a workflow; the other keys are operations on an earlier image.
    operations: dict[str, Operation | Edit | Expand | Instruct | Cutout]
    #: Values shared by the workflows `run_workflow` runs (the model files, the steps).
    #: Each applies to the workflows where its slot is found. The params of `generate`
    #: stay under that operation.
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    #: For a model that reads a prompt in named fields (h3): the fields its `prompt` must
    #: have. `run_workflow` refuses one without them, before it costs a render, and sends
    #: the chat back to the guide. What a person writes in the scene editor is not checked.
    prompt_fields: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)
    requirements: Requirements | None = None
    #: The base models this package's files are made for, as their pages name them.
    base_models: BaseModels = Field(default_factory=BaseModels)
    #: ComfyUI folders this package can list and pass into a render. Keys are the
    #: kinds `list_library` accepts. Absent means the package lists nothing.
    library: dict[str, LibraryEntry] = Field(default_factory=dict)
    #: Ways `render` can follow an earlier image. Keys are the kinds its `control`
    #: accepts; the first is the one used when the caller names none.
    controls: dict[str, Control] = Field(default_factory=dict)
    #: The pairs of `controls` one render can follow at once, each measured to work
    #: together on this model. Any other two are refused. Absent means one at a time.
    control_pairs: list[tuple[str, str]] = Field(default_factory=list)
    #: Which control keeps each kind of element of a scene alike from its picture, by
    #: kind ("character", "place", "style"). Absent: a character follows `character`
    #: and a style `style`, where the package has them; a place goes by its words. A
    #: place's control that reads a second image (`$second_image`) takes the chosen
    #: character's picture as that image, in place of the character's own control.
    follows: dict[Literal["character", "place", "style"], Follow] | None = None
    #: Starter prompts that suit this model, for a chat's empty screen. A chat front
    #: end reads them from model.yaml; arthouse itself does not use them.
    suggestions: list[Suggestion] = Field(default_factory=list)
    #: What the scene editor may do with this model. Absent: no scenes.
    timeline: Timeline | None = None
    #: What a video is made with when the call does not say (see `Draft`).
    draft: Draft | None = None
    #: Other files of this model the package knows, by name. The first is the one
    #: used when nothing else decides (see `with_variant`). Absent means the params'
    #: own defaults are the only set.
    variants: dict[str, Variant] = Field(default_factory=dict)
    #: The node types this package uses that do not come with ComfyUI itself, by the
    #: custom node that provides them: a `url` of the comfyforge config's `nodes`.
    #: It lets `check_environment` say what to do about a node that is missing.
    #: Optional: a type named nowhere here is taken to come with ComfyUI.
    custom_nodes: dict[str, list[str]] = Field(default_factory=dict)
    #: The package's model, when it comes as a folder of files (see `ModelFolder`).
    model_folder: ModelFolder | None = None
    #: Hugging Face repositories (`owner/name`) of this package's files that ask each
    #: account to accept their terms before anything downloads (gated). The account of
    #: HF_TOKEN must have accepted them, or the files never arrive: arthouse and
    #: comfyforge say so, with the repository's page, where the files are missing.
    gated: list[Annotated[str, Field(pattern=r"^[\w.-]+/[\w.-]+$")]] = Field(default_factory=list)

    # Filled by `load_package`, not by the YAML.
    root: Path = Field(default=Path("."), exclude=True)
    #: variant name -> {param: file} for the params a single-file library kind fills.
    #: This is what identifies a variant: a render using those files is that variant.
    variant_files: dict[str, dict[str, str]] = Field(default_factory=dict, exclude=True)
    #: The variant this copy was made for (`with_variant`). None on the loaded package.
    variant: str | None = Field(default=None, exclude=True)
    #: "single" on a copy whose workflows are their single-file forms (`single_form`).
    form: str = Field(default="pair", exclude=True)
    guide: guide_parts.Guide = Field(default_factory=guide_parts.Guide, exclude=True)
    graphs: dict[str, dict] = Field(default_factory=dict, exclude=True)
    ui_workflows: dict[str, dict] = Field(default_factory=dict, exclude=True)

    def operation(self, name: str) -> Operation:
        op = self.operations.get(name)
        if not isinstance(op, Operation) and name == "generate" and self.workflows():
            raise PackageError(f"'{self.name}' makes no images: it has workflows for "
                               f"run_workflow ({', '.join(self.workflows())})")
        if not isinstance(op, Operation):
            raise PackageError(f"model '{self.name}' has no workflow for '{name}' "
                               f"(it declares: {', '.join(sorted(self.operations))})")
        return op

    def workflows(self) -> dict[str, Operation]:
        """The workflows `run_workflow` runs, by name."""
        return {name: op for name, op in self.operations.items()
                if isinstance(op, Operation) and op.output is not None}

    def workflow_params(self, name: str) -> dict[str, ParamSpec]:
        """Every input of one such workflow: the package's params that apply to it,
        then its own."""
        op, graph = self.workflows()[name], self.graphs[name]
        partial = self.form == "single"
        shared = {key: spec for key, spec in self.params.items()
                  if _applies(graph, key, spec.slot, partial=partial)}
        return {**shared, **op.params}

    def single_kind(self) -> LibraryEntry | None:
        """The library kind of single-file checkpoints, if the package takes them."""
        return next((e for e in self.library.values() if e.single), None)

    def single_form(self) -> ModelPackage:
        """A copy whose workflows are their single-file forms, for a chosen checkpoint
        that holds the model, text encoder and VAE in one file."""
        pkg = self.model_copy(deep=True)
        for name, op in pkg.workflows().items():
            if op.single:
                pkg.graphs[name] = pkg.graphs[name + SINGLE]
                op.workflow = op.single
        pkg.form = "single"
        return pkg

    def edits(self) -> dict[str, Edit]:
        """The operations on an earlier image this package declares, with every value
        filled in."""
        found = {}
        for name, op in self.operations.items():
            if not isinstance(op, Edit):
                continue
            values = {"strength": op.strength if op.strength is not None else EDIT_KINDS[name]}
            if name == "upscale":
                values["scale"] = op.scale or UPSCALE_SCALE
                values["max_side"] = op.max_side or UPSCALE_MAX_SIDE
                values["upscaler"] = op.upscaler
            found[name] = Edit(**values)
        return found

    def edit(self, name: str) -> Edit:
        found = self.edits()
        if name not in found:
            can = [*found, *([EXPAND] if self.expand() else []),
                   *([INSTRUCT] if self.instruct() else []),
                   *([CUTOUT] if self.cutout() else [])]
            raise PackageError(f"model '{self.name}' cannot '{name}' an image "
                               f"(it can: {', '.join(can) or 'only generate'})")
        return found[name]

    def expand(self) -> Expand | None:
        """How far this package makes an image wider or taller, if it does."""
        op = self.operations.get(EXPAND)
        return op if isinstance(op, Expand) else None

    def cutout(self) -> Cutout | None:
        """The file this package cuts a subject out of its background with, if any."""
        op = self.operations.get(CUTOUT)
        return op if isinstance(op, Cutout) else None

    def instruct(self) -> Instruct | None:
        """How this package changes an image by a written instruction, if it can."""
        op = self.operations.get(INSTRUCT)
        return op if isinstance(op, Instruct) else None

    def file_folders(self) -> dict[str, str]:
        """{param: ComfyUI folder} for the library kinds that fill one generate param."""
        op = self.operations.get("generate")
        if op is None:
            return {}
        return {entry.param: entry.folder for entry in self.library.values()
                if entry.insert is None and entry.param in op.params}

    def known_files(self) -> list[dict[str, str]]:
        """The {param: file} sets the package names: one per variant, or the params'
        own defaults when it declares none. Empty for a package that names no file."""
        if self.variant_files:
            return [dict(files) for files in self.variant_files.values()]
        folders = self.file_folders()
        if not folders:
            return []
        op = self.operations["generate"]
        return [{param: str(op.params[param].default) for param in folders}]

    def variant_for(self, selection: dict[str, Any]) -> str | None:
        """The variant whose files are exactly the ones `selection` ({param: value})
        names, or None. A file no variant declares (a fine-tune) matches none."""
        for name, files in self.variant_files.items():
            if all(selection.get(param) == file for param, file in files.items()):
                return name
        return None

    def with_variant(self, name: str) -> ModelPackage:
        """A copy of the loaded package whose param defaults and requirements are the
        variant's, so everything that reads a default reads the variant's."""
        if self.variant is not None:
            raise PackageError(f"{self.name}: with_variant needs the package as loaded")
        variant = self.variants.get(name)
        if variant is None:
            raise PackageError(f"model '{self.name}' has no variant '{name}' "
                               f"(it declares: {', '.join(self.variants) or 'none'})")
        pkg = self.model_copy(deep=True)
        op = pkg.operations["generate"]
        for param, value in variant.params.items():
            op.params[param].default = value
        if variant.requirements is not None:
            base = pkg.requirements.model_dump() if pkg.requirements else {}
            pkg.requirements = Requirements.model_validate(
                {**base, **variant.requirements.model_dump(exclude_none=True)})
        pkg.variant = name
        return pkg

    def graph(self, operation: str) -> dict:
        """A fresh, mutable copy of an operation's workflow graph."""
        self.operation(operation)
        return copy.deepcopy(self.graphs[operation])


def _check_custom_nodes(pkg: ModelPackage, config: dict, what: str) -> None:
    """Every repository `custom_nodes` names is one the config installs."""
    listed = {n.get("url") for n in config.get("nodes", []) if isinstance(n, dict)}
    for url in pkg.custom_nodes:
        if url not in listed:
            raise PackageError(f"{pkg.name}: custom_nodes names {url}, which is not among "
                               f"the nodes of the {what}")


def _fill_model_folder(pkg: ModelPackage, config: dict, what: str) -> None:
    """The files of the package's `model_folder`, from the config: pinned, with a weight
    last (the package puts there the one the node looks for, so that an install that stops
    halfway does not leave the node a folder that seems whole)."""
    model = pkg.model_folder
    files = [m for m in config.get("models", [])
             if isinstance(m, dict) and m.get("category") == model.folder]
    where = f"{pkg.name}: model_folder {model.folder}"
    try:
        names = [install.sanitize_name(install.listed_name(m), install.PINNED_EXTENSIONS)
                 for m in files]
    except install.InstallError as exc:
        raise PackageError(f"{where}: {exc}") from None
    if not names or not names[-1].endswith(WEIGHTS):
        raise PackageError(f"{where}: the {what} lists no files there, or its last is not a "
                           "weight file")
    if any("sha256" not in m or m.get("optional") for m in files):
        raise PackageError(f"{where}: each file needs its sha256, and none is optional")
    model.files = names


def _read_json(path: Path, what: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PackageError(f"{what} not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise PackageError(f"{what} is not valid JSON ({path}): {exc}") from None
    if not isinstance(data, dict):
        raise PackageError(f"{what} must be a JSON object: {path}")
    return data


def _applies(graph: dict, name: str, spec: Any, *, partial: bool = False) -> bool:
    """Whether a param of the package is one of this workflow's: every target of its
    slot is a literal input of the workflow. None of them being there means the param
    is another workflow's; only some of them is an error (SlotError). In a workflow's
    `partial` form (a single-file checkpoint's), some of them is enough."""
    found, first = 0, None
    specs = spec if isinstance(spec, list) else [spec]
    for one in specs:
        try:
            slots.resolve(graph, f"params.{name}", one)
            found += 1
        except slots.SlotError as exc:
            first = first or exc
    if partial:
        return found > 0
    if first is not None and found:
        raise first
    return bool(specs) and first is None


def targets(graph: dict, label: str, spec: Any, *, partial: bool = False) -> list[slots.Target]:
    """The targets of a slot, or in a `partial` form the ones the graph has."""
    if not partial:
        return slots.resolve(graph, label, spec)
    found: list[slots.Target] = []
    for one in spec if isinstance(spec, list) else [spec]:
        try:
            found += slots.resolve(graph, label, one)
        except slots.SlotError:
            continue
    return found


def _validate_operation(pkg: ModelPackage, op_name: str, op: Operation, graph: dict) -> None:
    """Every declared slot and param must resolve against the workflow."""
    where = f"{pkg.name}.{op_name}"
    if "nodes" in graph and "links" in graph:
        raise PackageError(
            f"{pkg.name}/{op.workflow} is a UI-format workflow; export it with "
            "'Export (API)' in ComfyUI and reference the UI file as 'ui_workflow' instead")
    if op_name == "generate":
        if op.output is not None:
            raise PackageError(f"{where}: 'output' is for a workflow other than 'generate'")
        if not op.sizes:
            raise PackageError(f"{where}: at least one entry in 'sizes' is required")
        required = list(REQUIRED_SLOTS) + (["negative"] if pkg.negative else [])
        missing = [s for s in required if s not in op.slots]
        if missing:
            raise PackageError(f"{where}: missing required slot(s): {', '.join(missing)}")
        for name, param in op.params.items():
            if param.slot is None or param.default is None or param.type not in (
                    "text", "int", "float"):
                raise PackageError(f"{where}: param '{name}' needs a 'slot' and a text or "
                                   "number 'default'")
    else:
        if op.output is None:
            raise PackageError(f"{where}: a workflow other than 'generate' needs an 'output'")
        node = graph.get(op.output.node)
        if not isinstance(node, dict):
            raise PackageError(f"{where}: output node '{op.output.node}' is not in the workflow")
        if op.sizes and not {"width", "height"} <= set(op.slots):
            raise PackageError(f"{where}: 'sizes' needs the slots 'width' and 'height'")
        if op.output.transcript is not None and op.output.transcript not in op.params:
            raise PackageError(f"{where}: output 'transcript' names no param of this workflow")
        if op.references is not None:
            _check_references(where, op, op.references, graph)
        for name in op.params:
            if name in RESERVED_INPUTS:
                raise PackageError(f"{where}: '{name}' is an input of run_workflow itself; "
                                   "name the param something else")
            if name in pkg.params:
                raise PackageError(f"{where}: param '{name}' is also a param of the package")
    try:
        for name, spec in op.slots.items():
            slots.resolve(graph, name, spec)
        for name, param in op.params.items():
            if param.slot is not None:
                slots.resolve(graph, f"params.{name}", param.slot)
            if param.transcript_slot is not None:
                slots.resolve(graph, f"params.{name}", param.transcript_slot)
            if param.within is not None:
                length = op.params.get(param.within.param)
                if length is None or length.type not in ("int", "float") or length.default is None:
                    raise slots.SlotError(f"param '{name}': 'within' needs a number param of "
                                          "this workflow with a default")
            if param.wires is not None:
                if op.single or op_name == "generate":
                    raise slots.SlotError(f"param '{name}': 'wires' is for a workflow of "
                                          "run_workflow with no 'single' form")
                if param.slot is None or not {node for node, _ in slots.resolve(
                        graph, f"params.{name}", param.slot)} <= slots.reached(
                        slots.wired(graph, param.wires), op.output.node):
                    raise slots.SlotError(f"param '{name}': its node does not reach the output "
                                          "with its 'wires' in place")
            for value, preset in (param.sets or {}).items():
                if preset.unless is not None and preset.unless.param not in {
                        *pkg.params, *op.params}:
                    raise slots.SlotError(f"param '{name}' at {value}: 'unless' names no "
                                          "param of this workflow")
                for one in preset.slots:
                    slots.resolve(graph, f"params.{name}", one)
        if op.output is not None:
            for name, param in pkg.params.items():
                if param.slot is not None:
                    _applies(graph, name, param.slot)
    except slots.SlotError as exc:
        raise PackageError(f"{where}: {exc}") from None


def _check_references(where: str, op: Operation, refs: References, graph: dict) -> None:
    if "positive" not in op.slots or op.single:
        raise PackageError(f"{where}: 'references' is for a workflow that takes a `prompt` and "
                           "has no 'single' form")
    if len(slots.find_nodes(graph, refs.into.class_type)) != 1:
        raise PackageError(f"{where}: 'references' needs one node of type "
                           f"{refs.into.class_type} in the workflow")


def _validate_package_params(pkg: ModelPackage) -> None:
    """Each param of the package has a slot, and a workflow it applies to."""
    graphs = [pkg.graphs[name] for name in pkg.workflows()]
    singles = [pkg.graphs[name + SINGLE] for name in pkg.workflows()
               if name + SINGLE in pkg.graphs]
    for name, param in pkg.params.items():
        if name in RESERVED_INPUTS:
            raise PackageError(f"{pkg.name}: '{name}' is an input of run_workflow itself; "
                               "name the param something else")
        if param.slot is None:
            raise PackageError(f"{pkg.name}: param '{name}' needs a 'slot'")
        if param.sets is not None:
            raise PackageError(f"{pkg.name}: param '{name}': 'sets' is for a param of a "
                               "workflow, not of the package")
        if param.cap is not None and (param.cap.param not in pkg.params
                                      or param.type not in ("int", "float")):
            raise PackageError(f"{pkg.name}: param '{name}': 'cap' is for a number, and "
                               "names another param of the package")
        if param.bypass is not None:
            if param.default is None:
                raise PackageError(f"{pkg.name}: param '{name}': 'bypass' needs a 'default'")
            for graph in graphs + singles:
                for node_id, _ in targets(graph, name, param.slot, partial=True):
                    link = graph[node_id]["inputs"].get(param.bypass.input)
                    if not slots.is_link(link):
                        raise PackageError(
                            f"{pkg.name}: param '{name}': 'bypass' needs node "
                            f"{node_id} to take '{param.bypass.input}' from another node")
        if not any(_applies(graph, name, param.slot) for graph in graphs) and not any(
                _applies(graph, name, param.slot, partial=True) for graph in singles):
            raise PackageError(f"{pkg.name}: param '{name}': its slot is in no workflow "
                               "that has an 'output'")


def _validate_workflow_library(pkg: ModelPackage) -> None:
    """In a package of workflows, a library entry is a stack every workflow takes."""
    for kind, entry in pkg.library.items():
        if entry.insert is None:
            for param in (entry.param, entry.pair):
                if param is not None and param not in pkg.params:
                    raise PackageError(
                        f"{pkg.name} library '{kind}': '{param}' is not a param of the package")
            continue
        if entry.param in RESERVED_INPUTS or entry.param in pkg.params:
            raise PackageError(f"{pkg.name} library '{kind}': '{entry.param}' is already an input")
        for name in pkg.workflows():
            if entry.param in pkg.operations[name].params:
                raise PackageError(
                    f"{pkg.name} library '{kind}': '{entry.param}' is already an input of {name}")
            try:
                for wire in entry.insert.wires:
                    library_mod.require_wire(pkg.graphs[name], wire)
            except slots.SlotError as exc:
                raise PackageError(f"{pkg.name} library '{kind}', workflow {name}: {exc}") from None
            single = pkg.graphs.get(name + SINGLE)
            if single is not None and not library_mod.wires_found(single, entry.insert.wires):
                raise PackageError(f"{pkg.name} library '{kind}', the single form of {name}: "
                                   "none of its wires is there")
        if entry.single and (entry.param not in pkg.params or not any(
                name + SINGLE in pkg.graphs for name in pkg.workflows())):
            raise PackageError(f"{pkg.name} library '{kind}': a single-file kind needs its "
                               "param among the package's and a workflow with a 'single' form")


def _validate_library(pkg: ModelPackage, graph: dict) -> None:
    """A catalog param either fills a real slot or names a stack spliced onto one wire."""
    op = pkg.operations["generate"]
    seen: set[str] = set()
    for kind, entry in pkg.library.items():
        if not kind:
            raise PackageError(f"{pkg.name}: a library kind needs a name")
        if entry.param in seen:
            raise PackageError(f"{pkg.name}: library entries share the param '{entry.param}'")
        seen.add(entry.param)
        if entry.insert is None:
            if entry.param not in op.params:
                raise PackageError(
                    f"{pkg.name} library '{kind}': param '{entry.param}' is not a generate param")
            continue
        if entry.param in op.params:
            raise PackageError(
                f"{pkg.name} library '{kind}': param '{entry.param}' is already a workflow slot")
        try:
            if isinstance(entry.insert.into, list):
                raise slots.SlotError("two wires are for a package of workflows")
            library_mod.require_wire(graph, entry.insert.into)
        except slots.SlotError as exc:
            raise PackageError(f"{pkg.name} library '{kind}': {exc}") from None


def follows(pkg: ModelPackage) -> dict[str, Follow]:
    """How each kind of element keeps its picture on this package (see `follows`)."""
    if pkg.follows is not None:
        return {str(kind): follow for kind, follow in pkg.follows.items()}
    return {kind: Follow(control=name) for kind, name in DEFAULT_FOLLOWS.items()
            if name in pkg.controls}


def place_needs_character(pkg: ModelPackage) -> bool:
    """Whether a place follows its picture on this package only in a picture where a
    character follows theirs: its control reads the character's as a second image."""
    place = follows(pkg).get("place")
    return place is not None and control_mod.second(pkg.controls[place.control])


def _validate_controls(pkg: ModelPackage) -> None:
    """Each control finds in the `generate` workflow the wires it replaces and reads."""
    for entry in pkg.library.values():
        for bm in entry.block_maps:
            unknown = [kind for kind in bm.controls or [] if kind not in pkg.controls
                       and kind != INSTRUCT_POSE]
            if unknown:
                raise PackageError(f"{pkg.name}: block_maps 'controls' names "
                                   f"{', '.join(unknown)}, not among its controls")
    if not pkg.controls and not pkg.follows:
        return
    op = pkg.operations.get("generate")
    if not isinstance(op, Operation):
        raise PackageError(f"{pkg.name}: controls need a 'generate' operation")
    for kind, control in pkg.controls.items():
        try:
            control_mod.check_wires(pkg.graphs["generate"], control, op)
        except slots.SlotError as exc:
            raise PackageError(f"{pkg.name} control '{kind}': {exc}") from None
    for kind, follow in (pkg.follows or {}).items():
        followed = pkg.controls.get(follow.control)
        if followed is None:
            raise PackageError(f"{pkg.name}: 'follows' {kind} names '{follow.control}', "
                               "which is not one of its controls")
        if follow.strength is not None and not control_mod.dialed(followed):
            raise PackageError(f"{pkg.name}: 'follows' {kind} gives a strength, but control "
                               f"'{follow.control}' takes none")
        if control_mod.second(followed) and (kind != "place" or "character" not in follows(pkg)):
            raise PackageError(f"{pkg.name}: 'follows' {kind} names '{follow.control}', which "
                               "reads a second image: only a place follows such a control, "
                               "with the character's picture as that image, where a "
                               "character follows one too")
    for pair in pkg.control_pairs:
        unknown = [kind for kind in pair if kind not in pkg.controls]
        if unknown or pair[0] == pair[1]:
            raise PackageError(f"{pkg.name}: 'control_pairs' names two different controls "
                               f"of this package, not {' + '.join(pair)}")
        wires = [{(w.into.class_type, w.into.input) for w in pkg.controls[kind].also}
                 for kind in pair]
        if wires[0] & wires[1]:
            raise PackageError(f"{pkg.name}: {' + '.join(pair)} cannot go together: both "
                               "replace the same wire besides the model's")


def _validate_edits(pkg: ModelPackage) -> None:
    """Each operation on an earlier image is a known one, and the `generate` workflow
    has the nodes it is built on."""
    for name, spec in pkg.operations.items():
        if isinstance(spec, Instruct) != (name == INSTRUCT):
            raise PackageError(f"{pkg.name}: '{INSTRUCT}' is the operation that names a file "
                               f"and 'nodes', and the only one ('{name}')")
        if isinstance(spec, Cutout) != (name == CUTOUT):
            raise PackageError(f"{pkg.name}: '{CUTOUT}' is the operation that names only "
                               f"a 'folder' and a 'file' ('{name}')")
        if isinstance(spec, Expand) != (name == EXPAND):
            raise PackageError(f"{pkg.name}: '{EXPAND}' is the operation that takes "
                               f"'max_pixels' ('{name}')")
    names = [name for name, op in pkg.operations.items() if isinstance(op, Edit | Expand)]
    if not names:
        return
    op = pkg.operations.get("generate")
    if not isinstance(op, Operation):
        raise PackageError(f"{pkg.name}: {', '.join(names)} need a 'generate' operation")
    for name in names:
        if name == EXPAND:
            continue
        if name not in EDIT_KINDS:
            raise PackageError(f"{pkg.name}: operation '{name}' needs a workflow, or is "
                               f"one of: {', '.join([*EDIT_KINDS, EXPAND])}")
        spec = pkg.operations[name]
        if name != "upscale" and (spec.scale is not None or spec.max_side is not None
                                  or spec.upscaler is not None):
            raise PackageError(f"{pkg.name}.{name}: 'scale', 'max_side' and 'upscaler' "
                               "are for upscale")
    graph, anchors = pkg.graphs["generate"], op.anchors
    try:
        for field in ("latent", "model", "vae", "image"):
            library_mod.require_wire(graph, getattr(anchors, field))
        slots.resolve(graph, "anchors.denoise", anchors.denoise)
    except slots.SlotError as exc:
        raise PackageError(f"{pkg.name}: {', '.join(names)} cannot be built on the generate "
                           f"workflow: {exc}. Name the nodes under generate 'anchors'.") from None


def _validate_instruct(pkg: ModelPackage) -> None:
    """The nodes that change an image by an instruction fit the `generate` workflow."""
    if pkg.instruct():
        generate = pkg.operations.get("generate")
        if not isinstance(generate, Operation):
            raise PackageError(f"{pkg.name}: {INSTRUCT} needs a 'generate' operation")
        try:
            control_mod.check_wires(pkg.graphs["generate"], pkg.instruct(), generate)
            if pkg.instruct().pose is not None:
                control_mod.check_wires(pkg.graphs["generate"], pkg.instruct().pose, generate)
        except slots.SlotError as exc:
            raise PackageError(f"{pkg.name} {INSTRUCT}: {exc}") from None
        files = set(pkg.file_folders())
        for param, value in pkg.instruct().params.items():
            spec = generate.params.get(param)
            if spec is None or param in files:
                raise PackageError(f"{pkg.name} {INSTRUCT}: 'params' sets params of "
                                   f"generate that name no file, not '{param}'")
            try:
                spec.coerce(value)
            except ValueError as exc:
                raise PackageError(f"{pkg.name} {INSTRUCT} param '{param}': {exc}") from None


def _validate_variants(pkg: ModelPackage) -> None:
    """Each variant overrides real generate params, names a file of its own, and has
    complete requirements once merged with the package's."""
    if not pkg.variants:
        return
    op = pkg.operations.get("generate")
    if op is None:
        raise PackageError(f"{pkg.name}: variants need a 'generate' operation")
    folders = pkg.file_folders()
    if not folders:
        raise PackageError(f"{pkg.name}: variants need a library kind that fills one "
                           "param (the model file), to tell them apart")
    for name, variant in pkg.variants.items():
        where = f"{pkg.name} variant '{name}'"
        if not VARIANT_NAME.fullmatch(name):
            raise PackageError(f"{where}: the name may hold a-z, 0-9, '_', '.' and '-'")
        for param, value in variant.params.items():
            spec = op.params.get(param)
            if spec is None:
                raise PackageError(f"{where}: '{param}' is not a generate param")
            try:
                variant.params[param] = spec.coerce(value)
            except ValueError as exc:
                raise PackageError(f"{where}: param '{param}': {exc}") from None
        files = {param: str(variant.params.get(param, op.params[param].default))
                 for param in folders}
        same = next((other for other, theirs in pkg.variant_files.items() if theirs == files),
                    None)
        if same is not None:
            raise PackageError(f"{where}: names the same file(s) as variant '{same}'")
        pkg.variant_files[name] = files
        try:
            req = pkg.with_variant(name).requirements
        except ValueError as exc:
            raise PackageError(f"{where}: requirements: {exc}") from None
        if req and req.comfyforge_config:
            what = f"comfyforge config for {where}"
            _check_custom_nodes(pkg, _read_json(pkg.root / req.comfyforge_config, what), what)


def _check_model_folder_used(pkg: ModelPackage) -> None:
    """The node, input and name of `model_folder` are those of a workflow: a mistake there
    would leave its absence unseen."""
    model = pkg.model_folder
    if not any(node.get("class_type") == model.node
               and node.get("inputs", {}).get(model.input) == model.name
               for graph in pkg.graphs.values() for node in graph.values()
               if isinstance(node, dict)):
        raise PackageError(f"{pkg.name}: no workflow has a {model.node} node whose "
                           f"{model.input} is {model.name!r}, as model_folder says")


def load_package(root: Path) -> ModelPackage:
    """Load and validate the model package in `root` (a folder holding `model.yaml`)."""
    manifest = root / "model.yaml"
    try:
        raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PackageError(f"no model.yaml in {root}") from None
    except yaml.YAMLError as exc:
        raise PackageError(f"{manifest} is not valid YAML: {exc}") from None
    try:
        pkg = ModelPackage.model_validate(raw)
    except ValueError as exc:
        raise PackageError(f"{manifest}: {exc}") from None
    pkg.root = root
    try:
        pkg.guide = guide_parts.load(root, sent=[e.guide for e in pkg.library.values() if e.guide])
    except guide_parts.GuideError as exc:
        raise PackageError(f"{pkg.name}: {exc}") from None
    if "generate" not in pkg.operations and pkg.works_on is None and not any(
            op.output is not None and op.output.type == "video" for op in pkg.workflows().values()):
        # It would be listed as a video model, and say it can make what it cannot.
        raise PackageError(f"{pkg.name}: a package that makes neither images (`generate`) nor "
                           "videos (a workflow with an `output` of type video) is an extra: "
                           "say in `works_on` what it goes with")
    if pkg.prompt_fields and not any("positive" in op.slots for op in pkg.workflows().values()):
        raise PackageError(f"{pkg.name}: prompt_fields is for a package with a workflow that "
                           "takes a `prompt`")
    if pkg.requirements and pkg.requirements.comfyforge_config:
        what = f"comfyforge config for {pkg.name}"
        config = _read_json(root / pkg.requirements.comfyforge_config, what)
        _check_custom_nodes(pkg, config, what)
        if pkg.model_folder is not None:
            _fill_model_folder(pkg, config, what)
    elif pkg.custom_nodes or pkg.model_folder is not None:
        raise PackageError(f"{pkg.name}: custom_nodes and model_folder need "
                           "requirements.comfyforge_config, which says where each one is "
                           "installed from")
    for op_name, op in pkg.operations.items():
        if not isinstance(op, Operation):
            continue
        graph = _read_json(root / op.workflow, f"workflow for {pkg.name}.{op_name}")
        _validate_operation(pkg, op_name, op, graph)
        if op.single:
            if op.output is None:
                raise PackageError(f"{pkg.name}.{op_name}: 'single' is for a workflow of "
                                   "run_workflow")
            single = _read_json(root / op.single,
                                f"single-file workflow for {pkg.name}.{op_name}")
            try:
                for name, spec in op.slots.items():
                    slots.resolve(single, name, spec)
                for name, param in op.params.items():
                    if param.slot is not None:
                        slots.resolve(single, f"params.{name}", param.slot)
                if op.output.node not in single:
                    raise slots.SlotError(f"output node '{op.output.node}' is not there")
            except slots.SlotError as exc:
                raise PackageError(f"{pkg.name}.{op_name} single form: {exc}") from None
            pkg.graphs[op_name + SINGLE] = single
        if op_name == "generate":
            _validate_library(pkg, graph)
        pkg.graphs[op_name] = graph
        if op.ui_workflow:
            pkg.ui_workflows[op_name] = _read_json(
                root / op.ui_workflow, f"UI workflow for {pkg.name}.{op_name}")
    if pkg.library and "generate" not in pkg.graphs:
        _validate_workflow_library(pkg)
    _validate_package_params(pkg)
    _validate_edits(pkg)
    _validate_instruct(pkg)
    _validate_controls(pkg)
    _validate_variants(pkg)
    if pkg.model_folder is not None:
        _check_model_folder_used(pkg)
    return pkg


def list_packages(models_dir: Path) -> list[str]:
    """Names of the folders under `models_dir` that hold a model.yaml."""
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir() if (p / "model.yaml").is_file())
