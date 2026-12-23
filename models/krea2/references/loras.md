# Krea 2: style LoRAs

Krea publishes style LoRAs for this model. A LoRA changes the image only when its
trigger words are in the prompt: put them at the start, followed by a comma. Use
strength 1.0.

| File | Trigger words |
|---|---|
| `krea2_darkbrush.safetensors` | `monochrome ink wash style` |
| `krea2_dotmatrix.safetensors` | `monochrome stippling style` |
| `krea2_kidsdrawing.safetensors` | `naive expressive sketch style` |
| `krea2_neondrip.safetensors` | `textured abstract style` |
| `krea2_rainywindow.safetensors` | `rainy window style` |
| `krea2_retroanime.safetensors` | `purple retro anime style` |
| `krea2_softwatercolor.safetensors` | `art deco watercolor style` |
| `krea2_sunsetblur.safetensors` | `ethereal motion blur style` |
| `krea2_vintagetarot.safetensors` | `vintage tarot style` |

Only a file `list_library` returned can be used. For any other LoRA, take its trigger
words from its page. Do not pass `krea2_style_reference.safetensors`: it belongs to a
different workflow that takes reference images.
