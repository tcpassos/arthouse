# Anima: periods and art that is not anime

Do not pass these words to `check_tags`.

- **A period:** `newest`, `recent`, `mid`, `early` or `old`, or a year, `year 2010`, in
  block 1 after the quality tags, before the rating.
- **The look of a source:** `anime screenshot` or `official art`, in the same place.
- **Art that is not anime** (oil painting, abstract, digital painting): the first line is
  only `ye-pop` or `deviantart`, two collections the model also learned from. After it come
  plain sentences, at least two, that open with the medium. No blocks, no count tag and no
  `anime coloring`:

```
ye-pop
Oil painting of three faceless figures in blue robes standing on a grey shore. The figure on the left holds a lantern. Bold textured brushstrokes, muted blues with a single warm light.
```

The base model shows an artist or a period best: its own style is plain.
