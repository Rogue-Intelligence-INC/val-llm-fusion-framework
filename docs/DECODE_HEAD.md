# Decode-head notes (superseded)

The official product surface is the adaptivity-and-binding interface in
`valhalla_server.model_binding`. See `docs/MODEL_BINDING.md`.

Older `VALHALLA_DECODE_HEAD_*` environment knobs and `decode_head.py` are
deprecated compatibility only. Official evidence stages bind and call the
model through `model_binding`, not through a llama.cpp-specific client.
